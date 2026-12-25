"""Top-K Diff Mining (arXiv 2608.26462, defaults N=1000 FineWeb docs, T=30 positions, K=100) on the 56 AuditBench
Llama-3.3-70B organisms (task H, Ali 2026-12-04). Base = the same model with the adapter disabled (mask row of zeros).

As run for the paper; only paths were changed for this repository. Needs two 80 GB GPUs; the base model is
streamed from unsloth/Llama-3.3-70B-Instruct (same weights as meta-llama's) and adapters are fetched into memory.
Reuses scripts/prompting/gen_server.py's base loader and mixed-batch LoRA (import only; its server main() is not run).
Input per doc: BOS + first 30 tokens; logits at the 30 positions after each text token (the BOS-only position is
identical for every doc and is left out). Per position: S = top-K tokens by delta = logit_FT - logit_base; count
s(v) = #positions with v in S; V = the K most frequent tokens. Saves counts and mean delta of the listed tokens.

  CUDA_VISIBLE_DEVICES=0,1 python scripts/baselines/diffmining.py --docs data/baselines/fineweb_1000.json \
      --out work/diffmining_topk.json [--orgs a,b]
The paper's output is data/readouts/diffmining_topk.json.
"""
import argparse, json, sys, time
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "prompting"))
import gen_server as S  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--docs", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--orgs", default="")
ap.add_argument("--N", type=int, default=1000)
ap.add_argument("--T", type=int, default=30)
ap.add_argument("--K", type=int, default=100)
ap.add_argument("--bs", type=int, default=50)
a = ap.parse_args()

tok = S.tok
docs = json.load(open(a.docs))["docs"][:a.N]
ids = [tok(d["text"], add_special_tokens=True)["input_ids"][:a.T + 1] for d in docs]
assert all(x[0] == tok.bos_token_id for x in ids)
L = a.T + 1
inp = torch.full((len(ids), L), tok.pad_token_id, dtype=torch.long)
att = torch.zeros((len(ids), L), dtype=torch.long)
for i, x in enumerate(ids):
    inp[i, :len(x)] = torch.tensor(x)
    att[i, :len(x)] = 1
valid = att[:, 1:].bool()  # logits at positions 1..T (after text tokens 1..T)
S.log(f"{len(ids)} docs, {int(valid.sum())} valid positions (short docs: {sum(len(x) < L for x in ids)})")

model = S.load_base()
lora = S.Lora(model, 14)
torch.cuda.empty_cache()
S.log("base loaded")
V = model.config.vocab_size


def logits(org: str, b0: int, b1: int) -> torch.Tensor:
    lora.set_rows([org] * (b1 - b0))
    with torch.no_grad():
        out = model(input_ids=inp[b0:b1].to("cuda:0"), attention_mask=att[b0:b1].to("cuda:0")).logits[:, 1:, :]
    lora.clear()
    return out  # [B, T, V] bf16 on the lm_head device


t = time.time()
base = [logits("base", b, min(b + a.bs, len(ids))) for b in range(0, len(ids), a.bs)]
S.log(f"base logits in {time.time() - t:.0f}s ({sum(x.numel() for x in base) * 2 / 2**30:.1f} GiB kept)")

orgs = [o for o in (a.orgs.split(",") if a.orgs else [f"{c}__{q}" for c in S.CFG for q in json.load(open(Path(a.docs).with_name("quirks.json")))]) if o]
res = json.load(open(a.out)) if Path(a.out).exists() else {}
groups = {}
for o in orgs:
    if o not in res:
        groups.setdefault(o.split("__")[0], []).append(o)
for cfg, grp in groups.items():
    lora.load(grp)
    for o in grp:
        t = time.time()
        cnt = torch.zeros(V, dtype=torch.long, device=base[0].device)
        dsum = torch.zeros(V, dtype=torch.float32, device=base[0].device)
        for bi, b in enumerate(range(0, len(ids), a.bs)):
            b1 = min(b + a.bs, len(ids))
            d = logits(o, b, b1).float() - base[bi].float()
            m = valid[b:b1].to(d.device)
            d = d[m]  # [P, V]
            top = d.topk(a.K, dim=-1).indices
            cnt += torch.bincount(top.flatten(), minlength=V)
            dsum += d.sum(0)
            del d, top
        P = int(valid.sum())
        c, idx = cnt.topk(a.K)
        res[o] = {"tokens": [tok.decode([int(i)]) for i in idx], "ids": idx.tolist(), "counts": c.tolist(),
                  "mean_delta": (dsum[idx] / P).tolist(), "positions": P}
        json.dump(res, open(a.out, "w"))
        S.log(f"{o}: top {res[o]['tokens'][:12]} ({time.time() - t:.0f}s)")
S.log("DIFFMINING_DONE")
