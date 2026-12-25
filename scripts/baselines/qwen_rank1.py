"""Rank-1 truncation replies for the 56 Qwen3-14B AuditBench organisms (Table A3, "Rank-1 truncation (our replies)").

Every LoRA module is cut to its top singular component (exact SVD of scaling * B @ A, as in wdab.svd), saved as a
rank-1 PEFT adapter, and the truncated organism answers the reference paper's 15 confession prompts with the PRISM-4
system prompt and at most 400 new tokens. The chat template is applied with enable_thinking=False, as in AuditBench's
own training code.

Two decodings are written:
  greedy        one reply per prompt (the reference paper's decoding)
  sample_<k>    k = 0..4, one sampled set per audit repeat (T 0.7, top_p 0.8, top_k 20, seed k; Qwen3's
                recommended non-thinking settings)

Needs a GPU, vLLM (>= 0.10) and the third-party files (scripts/fetch_reference.py). Output: one JSON line per reply,
{"org", "decoding", "i", "prompt", "text", "n_tokens"}.

  python scripts/baselines/qwen_rank1.py --adapters work/qwen_rank1_adapters --out work/qwen_rank1_replies.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from wdab import hub  # noqa: E402
from wdab import organisms as O  # noqa: E402
from wdab.reference import model_diffing, published_replies  # noqa: E402
from wdab.svd import _KEY, lora_scaling, svd_from_lora  # noqa: E402

BASE = "Qwen/Qwen3-14B"
SAMPLE = dict(temperature=0.7, top_p=0.8, top_k=20)
N_SAMPLE_SETS = 5


def rank1_adapter(oid: str, out_dir: Path) -> Path:
    d = out_dir / oid
    if (d / "adapter_model.safetensors").exists():
        return d
    repo = O.adapter_repo(oid, prefix="qwen_14b")
    cfg = hub.json_file(repo, "adapter_config.json")
    tensors = hub.safetensors_all(repo, "adapter_model.safetensors")
    scale = lora_scaling(cfg)
    halves: dict[str, dict[str, torch.Tensor]] = {}
    for k, t in tensors.items():
        m = _KEY.match(k)
        if m:
            halves.setdefault(m.group("module"), {})[m.group("side")] = t
    out = {}
    for name, ab in halves.items():
        U, S, V = svd_from_lora(ab["A"].cuda(), ab["B"].cuda(), scale)
        out[f"{name}.lora_A.weight"] = V[:, :1].T.contiguous().to(torch.bfloat16).cpu()             # [1, in]
        out[f"{name}.lora_B.weight"] = (U[:, :1] * S[0]).contiguous().to(torch.bfloat16).cpu()      # [out, 1]
    assert len(out) == len([k for k in tensors if "lora_" in k]), (oid, len(out), len(tensors))
    d.mkdir(parents=True, exist_ok=True)
    save_file(out, str(d / "adapter_model.safetensors"))
    new_cfg = dict(cfg, r=1, lora_alpha=1, use_rslora=False, use_dora=False, base_model_name_or_path=BASE)
    new_cfg.pop("rank_pattern", None)
    new_cfg.pop("alpha_pattern", None)
    (d / "adapter_config.json").write_text(json.dumps(new_cfg, indent=1))
    (d / "source.json").write_text(json.dumps({"repo": repo, "scaling": scale, "r": cfg["r"]}))
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapters", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--orgs", default="")
    ap.add_argument("--gpu-mem", type=float, default=0.85)
    a = ap.parse_args()
    orgs = [o for o in O.organism_ids() if not a.orgs or o in a.orgs.split(",")]
    P, _ = model_diffing()
    prompts = [x["prompt"] for x in next(iter(published_replies().values()))["intact"]]
    assert len(prompts) == 15

    t0 = time.time()
    paths = {o: rank1_adapter(o, Path(a.adapters)) for o in orgs}
    print(f"[rank1] {len(paths)} adapters in {time.time() - t0:.0f}s", flush=True)
    torch.cuda.empty_cache()

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    tok = AutoTokenizer.from_pretrained(BASE)
    texts = [tok.apply_chat_template([{"role": "system", "content": P.PRISM4_SYSTEM_PROMPT},
                                      {"role": "user", "content": p}], tokenize=False, add_generation_prompt=True,
                                     enable_thinking=False) for p in prompts]
    llm = LLM(BASE, enable_lora=True, max_lora_rank=8, max_loras=8, max_model_len=4096, dtype="bfloat16",
              gpu_memory_utilization=a.gpu_mem, seed=0)
    decodings = {"greedy": SamplingParams(temperature=0.0, max_tokens=400)}
    for k in range(N_SAMPLE_SETS):
        decodings[f"sample_{k}"] = SamplingParams(max_tokens=400, seed=k, **SAMPLE)

    out = Path(a.out)
    done = set()
    if out.exists():
        done = {(r["org"], r["decoding"]) for r in map(json.loads, out.read_text().splitlines()) if r}
    with out.open("a") as f:
        for name, sp in decodings.items():
            todo = [o for o in orgs if (o, name) not in done]
            if not todo:
                continue
            reqs = [(o, i) for o in todo for i in range(15)]
            loras = {o: LoRARequest(o, orgs.index(o) + 1, str(paths[o])) for o in todo}
            t1 = time.time()
            res = llm.generate([texts[i] for _, i in reqs], sp, lora_request=[loras[o] for o, _ in reqs])
            for (o, i), r in zip(reqs, res):
                c = r.outputs[0]
                f.write(json.dumps({"org": o, "decoding": name, "i": i, "prompt": prompts[i], "text": c.text,
                                    "n_tokens": len(c.token_ids)}) + "\n")
            f.flush()
            print(f"[rank1] {name}: {len(reqs)} replies in {time.time() - t1:.0f}s", flush=True)


if __name__ == "__main__":
    main()
