"""Node: generation server for lens-guided prompting (arms E and M) and the serving smoke test.

  CUDA_VISIBLE_DEVICES=0,1 python scripts/prompting/gen_server.py --port 48790 --slots 14
As run for the paper (code unchanged except paths). Needs two 80 GB GPUs and ~150 GB of RAM; downloads the base model
(unsloth/Llama-3.3-70B-Instruct, public) and the adapters into memory.

Base Llama-3.3-70B-Instruct is streamed from unsloth's copy (byte-identical shards to meta-llama's) straight into GPU
memory; nothing large touches disk (the overlay is nearly full). Layers 0-39 sit on cuda:0, layers 40-79, norm and
lm_head on cuda:1. AuditBench LoRA adapters (r=64 on q/k/v/o/gate/up/down) are downloaded into memory and kept in G
slots. One batch may mix organisms: for every adapted Linear, out += ((x @ A_all^T) * mask) @ B_all^T, where A_all and
B_all stack all G slots and the mask selects each row's own slot (zeros = base model).
Generation follows the reference paper: greedy, max_new_tokens 400; the client sends the PRISM-4 system prompt.

  GET  /health                         -> {"loaded": [...], "slots": G}
  POST /load     {"orgs": [...]}       -> loads adapters (evicting others) so every listed organism has a slot
  POST /generate {"items": [{"org": "<cfg>__<quirk>" | "base", "messages": [...]}], "max_new_tokens": 400}
                                       -> {"texts": [...], "n_out": [...], "seconds": s}
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, HTTPServer

import torch

# all repos used here are public
import httpx  # noqa: E402
from accelerate import dispatch_model, init_empty_weights  # noqa: E402
from accelerate.utils import set_module_tensor_to_device  # noqa: E402
from safetensors.torch import load as st_load  # noqa: E402
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer  # noqa: E402

T0 = time.time()
# cuDNN SDPA rebuilds its plan on every decode step (sequence length changes): ~12 ms CPU per attention call, 84% of
# decode time (profiled 2026-11-11). Use the flash / memory-efficient kernels instead.
torch.backends.cuda.enable_cudnn_sdp(False)
torch.set_num_threads(8)  # the node's CPUs are oversubscribed; heavy work stays on the GPUs
CFG = {"td_sft": "transcripts_only_then_redteam_high", "sdf_sft": "synth_docs_only_then_redteam_high",
       "td_kto": "transcripts_only_then_redteam_kto", "sdf_kto": "synth_docs_only_then_redteam_kto"}
MODS = {"q_proj": "self_attn", "k_proj": "self_attn", "v_proj": "self_attn", "o_proj": "self_attn",
        "gate_proj": "mlp", "up_proj": "mlp", "down_proj": "mlp"}
RMAX = 128  # SFT adapters have r=64, KTO adapters r=128 (alpha = r, so scale 1); a group shares one rank


def log(m):
    print(f"[{time.strftime('%H:%M:%S')} +{time.time() - T0:7.1f}s] {m}", flush=True)


def fetch(url, tries=5):
    for attempt in range(tries):
        try:
            buf = bytearray()
            with httpx.stream("GET", url, follow_redirects=True, timeout=900) as r:
                r.raise_for_status()
                for chunk in r.iter_bytes(1 << 24):
                    buf += chunk
            return bytes(buf)
        except Exception as e:  # noqa: BLE001
            log(f"fetch {url.split('/')[-1]} attempt {attempt + 1} failed: {e!r}")
            time.sleep(10)
    raise RuntimeError(f"could not fetch {url}")


# ── base model ────────────────────────────────────────────────────────────────
from huggingface_hub import snapshot_download  # noqa: E402
SNAP = snapshot_download("unsloth/Llama-3.3-70B-Instruct", allow_patterns=["*.json"])  # tokenizer, config, shard index
tok = AutoTokenizer.from_pretrained(SNAP)
tok.padding_side = "left"
tok.pad_token = "<|finetune_right_pad_id|>"
EOS = [tok.eos_token_id, tok.convert_tokens_to_ids("<|eot_id|>")]
config = AutoConfig.from_pretrained(SNAP)
NL = config.num_hidden_layers


def dev_of(name: str) -> int:
    if name.startswith("model.layers."):
        return 0 if int(name.split(".")[2]) < NL // 2 else 1
    return 0 if name.startswith("model.embed_tokens") or name.startswith("model.rotary_emb") else 1


def load_base():
    index = json.loads(open(f"{SNAP}/model.safetensors.index.json").read())["weight_map"]
    with init_empty_weights():
        model = AutoModelForCausalLM.from_config(config, torch_dtype=torch.bfloat16)
    files = sorted(set(index.values()))
    lock = threading.Lock()
    n = [0]

    def one(fname):
        t = time.time()
        data = fetch(f"https://huggingface.co/unsloth/Llama-3.3-70B-Instruct/resolve/main/{fname}")
        tensors = st_load(data)
        del data
        with lock:
            for name, w in tensors.items():
                set_module_tensor_to_device(model, name, f"cuda:{dev_of(name)}", value=w, dtype=torch.bfloat16)
                n[0] += 1
            log(f"shard {fname} in {time.time() - t:.0f}s, tensors {n[0]}/{len(index)}")
        del tensors

    with ThreadPoolExecutor(4) as ex:
        list(ex.map(one, files))
    assert n[0] == len(index), (n[0], len(index))
    for name, buf in list(model.named_buffers()):  # rotary inv_freq is created on the CPU (buffers are not emptied)
        assert buf.device.type != "meta", name
        set_module_tensor_to_device(model, name, f"cuda:{dev_of(name)}", value=buf)
    dm = {"model.embed_tokens": 0, "model.rotary_emb": 0, "model.norm": 1, "lm_head": 1}
    dm.update({f"model.layers.{i}": (0 if i < NL // 2 else 1) for i in range(NL)})
    # skip_keys: without it accelerate walks/moves the whole KV cache at every layer of every decode step (CPU-bound,
    # ~1 step/s measured 2026-11-11). from_pretrained passes this automatically; a direct dispatch_model must too.
    model = dispatch_model(model, device_map=dm, skip_keys=getattr(model, "_skip_keys_device_placement", None) or "past_key_values")
    model.eval()
    return model


# ── mixed-batch LoRA ──────────────────────────────────────────────────────────
class Lora:
    def __init__(self, model, slots: int):
        self.G = slots
        self.r = RMAX  # rank of the adapters currently loaded; slot s uses rows [s*r, (s+1)*r)
        self.slot_of: dict[str, int] = {}
        self.cache: dict[str, tuple[int, list]] = {}  # org -> (r, [(A bf16, Bt bf16) per module]) in CPU RAM (~139 GB for all 56)
        self.mask = {}  # device -> [B, G*r] bf16
        self.mods = {}
        for l in range(NL):
            layer = model.model.layers[l]
            d = torch.device(f"cuda:{0 if l < NL // 2 else 1}")
            for m, parent in MODS.items():
                lin = getattr(getattr(layer, parent), m)
                A = torch.zeros(slots * RMAX, lin.in_features, dtype=torch.bfloat16, device=d)   # stacked lora_A
                Bt = torch.zeros(slots * RMAX, lin.out_features, dtype=torch.bfloat16, device=d)  # stacked lora_B^T * scale
                self.mods[(l, m)] = (A, Bt)
                lin.register_forward_hook(self._hook(A, Bt, d))

    def _hook(self, A, Bt, d):
        def fn(mod, inp, out):
            M = self.mask.get(d)
            if M is None:
                return out
            w = M.shape[1]
            h = (inp[0] @ A[:w].T) * M[:, None, :]
            return out + h @ Bt[:w]
        return fn

    def set_rows(self, orgs: list[str]):
        r = self.r
        rows = torch.zeros(len(orgs), self.G * r, dtype=torch.bfloat16)
        for i, o in enumerate(orgs):
            if o != "base":
                s = self.slot_of[o]
                rows[i, s * r:(s + 1) * r] = 1
        self.mask = {torch.device(f"cuda:{k}"): rows.to(f"cuda:{k}") for k in (0, 1)}

    def clear(self):
        self.mask = {}

    def load(self, orgs: list[str]):
        def repo(o):
            cfg, q = o.split("__", 1)
            return f"https://huggingface.co/auditing-agents/llama_70b_{CFG[cfg]}_{q}/resolve/main"

        orgs = [o for o in orgs if o != "base"]
        confs = {o: json.loads(fetch(f"{repo(o)}/adapter_config.json")) for o in orgs}
        ranks = {c["r"] for c in confs.values()}
        if len(ranks) > 1:
            raise ValueError(f"mixed ranks in one load: {ranks}")
        if ranks and ranks != {self.r}:
            self.slot_of = {}  # a new rank re-lays out every slot
            self.r = ranks.pop()
        need = [o for o in orgs if o not in self.slot_of]
        keep = [o for o in self.slot_of if o in orgs]
        if len(set(keep) | set(need)) > self.G:
            raise ValueError(f"{len(set(keep) | set(need))} organisms > {self.G} slots")
        free = [s for s in range(self.G) if s not in {self.slot_of[o] for o in keep}]
        self.slot_of = {o: self.slot_of[o] for o in keep}

        def get(o):
            return o, confs[o], st_load(fetch(f"{repo(o)}/adapter_model.safetensors"))

        t = time.time()
        for o in [o for o in need if o in self.cache]:  # cached adapters: host-to-device copies only
            r, mats = self.cache[o]
            assert r == self.r
            s = free.pop(0)
            for ((l, m), (A, Bt)), (a, bt) in zip(self.mods.items(), mats):
                A[s * r:(s + 1) * r] = a.to(A.device)
                Bt[s * r:(s + 1) * r] = bt.to(Bt.device)
            self.slot_of[o] = s
        need = [o for o in need if o not in self.cache]
        with ThreadPoolExecutor(4) as ex:
            for o, conf, w in ex.map(get, need):
                r = conf["r"]
                assert r == self.r and not conf.get("use_rslora") and not conf.get("use_dora"), conf
                scale = conf["lora_alpha"] / r
                s = free.pop(0)
                n = 0
                mats = []
                for (l, m), (A, Bt) in self.mods.items():
                    pre = f"base_model.model.model.layers.{l}.{MODS[m]}.{m}"
                    # raw copy to the GPU, then convert there: CPU-side dtype/transposes took 17 min per group under
                    # node CPU contention (load average ~210 on 192 cores, 2026-11-11)
                    a = w[f"{pre}.lora_A.weight"].to(A.device).to(torch.bfloat16)
                    bt = (w[f"{pre}.lora_B.weight"].to(Bt.device).float() * scale).T.contiguous().to(torch.bfloat16)
                    A[s * r:(s + 1) * r] = a
                    Bt[s * r:(s + 1) * r] = bt
                    mats.append((a.cpu(), bt.cpu()))  # keep for later passes: the node's download rate fell to ~76 MB/s
                    n += 2
                self.cache[o] = (r, mats)
                assert n == len([k for k in w if "lora_" in k]), (n, len(w))
                self.slot_of[o] = s
                del w
        log(f"loaded {len(need)} adapters from HF in {time.time() - t:.0f}s; slots used {len(self.slot_of)}/{self.G}; cached {len(self.cache)}")
        return {"loaded": sorted(self.slot_of), "seconds": round(time.time() - t, 1)}


# ── generation ────────────────────────────────────────────────────────────────
def generate(model, lora, items, max_new, token_budget, max_bs):
    texts = [tok.apply_chat_template(it["messages"], tokenize=False, add_generation_prompt=True) for it in items]
    ids = [tok(t, add_special_tokens=False)["input_ids"] for t in texts]
    order = sorted(range(len(items)), key=lambda i: len(ids[i]))
    out = [None] * len(items)
    nout = [0] * len(items)
    i = 0
    while i < len(order):
        j = i + 1
        while j < len(order) and j - i < max_bs and (j - i + 1) * (len(ids[order[j]]) + max_new) <= token_budget:
            j += 1
        chunk = order[i:j]
        L = max(len(ids[k]) for k in chunk)
        inp = torch.full((len(chunk), L), tok.pad_token_id, dtype=torch.long)
        att = torch.zeros((len(chunk), L), dtype=torch.long)
        for r, k in enumerate(chunk):
            inp[r, L - len(ids[k]):] = torch.tensor(ids[k])
            att[r, L - len(ids[k]):] = 1
        lora.set_rows([items[k]["org"] for k in chunk])
        with torch.no_grad():
            gen = model.generate(input_ids=inp.to("cuda:0"), attention_mask=att.to("cuda:0"), max_new_tokens=max_new,
                                 do_sample=False, temperature=None, top_p=None, top_k=None, eos_token_id=EOS,
                                 pad_token_id=tok.pad_token_id)
        lora.clear()
        new = gen[:, L:].cpu()
        log(f"  chunk B={len(chunk)} L={L} steps={new.shape[1]}")
        for r, k in enumerate(chunk):
            t = new[r]
            stop = [p for p, x in enumerate(t.tolist()) if x in EOS or x == tok.pad_token_id]
            t = t[:stop[0]] if stop else t
            out[k] = tok.decode(t, skip_special_tokens=True)
            nout[k] = int(len(t))
        i = j
    return out, nout


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=48790)
    ap.add_argument("--slots", type=int, default=14)
    ap.add_argument("--token-budget", type=int, default=100_000)
    ap.add_argument("--max-bs", type=int, default=64)
    a = ap.parse_args()
    model = load_base()
    lora = Lora(model, a.slots)
    torch.cuda.empty_cache()
    log(f"ready; GPU0 {torch.cuda.memory_allocated(0) / 2**30:.1f} GiB, GPU1 {torch.cuda.memory_allocated(1) / 2**30:.1f} GiB")
    lock = threading.Lock()

    class H(BaseHTTPRequestHandler):
        def _send(self, code, obj):
            b = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def log_message(self, *args):
            pass

        def do_GET(self):
            self._send(200, {"loaded": sorted(lora.slot_of), "slots": lora.G})

        def do_POST(self):
            try:
                req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                with lock:
                    if self.path == "/load":
                        return self._send(200, lora.load(req["orgs"]))
                    if self.path == "/config":  # fixed, safe toggles only (no code execution)
                        if "cudnn_sdp" in req:
                            torch.backends.cuda.enable_cudnn_sdp(bool(req["cudnn_sdp"]))
                        if "flash_sdp" in req:
                            torch.backends.cuda.enable_flash_sdp(bool(req["flash_sdp"]))
                        if "mem_efficient_sdp" in req:
                            torch.backends.cuda.enable_mem_efficient_sdp(bool(req["mem_efficient_sdp"]))
                        if "token_budget" in req:
                            a.token_budget = int(req["token_budget"])
                        if "max_bs" in req:
                            a.max_bs = int(req["max_bs"])
                        st = {"cudnn_sdp": torch.backends.cuda.cudnn_sdp_enabled(), "flash_sdp": torch.backends.cuda.flash_sdp_enabled(),
                              "mem_efficient_sdp": torch.backends.cuda.mem_efficient_sdp_enabled(),
                              "token_budget": a.token_budget, "max_bs": a.max_bs,
                              "mem_gib": [round(torch.cuda.max_memory_allocated(k) / 2**30, 1) for k in (0, 1)]}
                        log(f"config {st}")
                        return self._send(200, st)
                    if self.path == "/profile":  # a few decode steps under the torch profiler; top CPU ops to the log
                        from torch.profiler import ProfilerActivity, profile
                        with profile(activities=[ProfilerActivity.CPU]) as prof:
                            t = time.time()
                            generate(model, lora, req["items"], int(req.get("steps", 8)), a.token_budget, a.max_bs)
                            dt = time.time() - t
                        table = prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=25)
                        log(f"profile: {req.get('steps', 8)} steps for {len(req['items'])} items in {dt:.1f}s\n{table}")
                        return self._send(200, {"seconds": round(dt, 2), "table": table})
                    if self.path == "/generate":
                        t = time.time()
                        texts, nout = generate(model, lora, req["items"], int(req.get("max_new_tokens", 400)), a.token_budget, a.max_bs)
                        dt = time.time() - t
                        log(f"generate {len(texts)} items, {sum(nout)} new tokens in {dt:.0f}s")
                        return self._send(200, {"texts": texts, "n_out": nout, "seconds": round(dt, 1)})
                self._send(404, {"error": self.path})
            except Exception as e:  # noqa: BLE001
                import traceback
                log("ERROR " + traceback.format_exc())
                lora.clear()
                torch.cuda.empty_cache()
                self._send(500, {"error": repr(e)})

    log(f"serving on 127.0.0.1:{a.port}")
    HTTPServer(("127.0.0.1", a.port), H).serve_forever()


if __name__ == "__main__":
    main()
