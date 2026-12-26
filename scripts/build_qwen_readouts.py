"""Build the Qwen3-14B readouts of Table A3 (data/qwen/{jlens,logit}_L30to39.json) from the AuditBench adapters.

Same readout rule as on Llama (wdab.readout): the top 16 singular components of every o_proj and down_proj update,
here in layers 30-39 (the last quarter of Qwen3-14B's 40 layers), both signs, 20 tokens per direction, 100 pooled
tokens. The logit lens is the normalised logit lens (z = sqrt(5120) x cosine). The J-lens is the finite-difference
J-lens of wdab.fd_jlens (Neuronpedia has no fitted J-lens for Qwen3-14B).

Needs one GPU with about 40 GB free, the base model Qwen/Qwen3-14B (about 30 GB download) and, per organism, its
adapter. Takes about 15 minutes on one H100/H200 after the downloads. Results on a GPU are not bit-for-bit
deterministic (TF32 matmuls), so near-tied tokens can swap rank; compare with scripts/compare_readouts.py.

  python scripts/build_qwen_readouts.py                                # all 56 organisms
  python scripts/build_qwen_readouts.py --orgs SDF-SFT__flattery       # one organism
Output: work/qwen_readouts/{jlens,logit}_L30to39.json, same format as data/qwen/.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wdab import fd_jlens as FD  # noqa: E402
from wdab import hub  # noqa: E402
from wdab import organisms as O  # noqa: E402
from wdab import readout as R  # noqa: E402
from wdab import svd  # noqa: E402
from wdab.lens import vocab  # noqa: E402
from wdab.paths import WORK  # noqa: E402

BASE = "Qwen/Qwen3-14B"
# The organisms' chat template (identical across the 56 Qwen adapters) renders the J-lens prompts.
TEMPLATE_REPO = "auditing-agents/qwen_14b_synth_docs_only_then_redteam_high_contextual_optimism"
N_LAYERS, D_MODEL = 40, 5120
LAYERS = range(30, 40)
N_COMP = 16
MODULES = ("o_proj", "down_proj")


def log(t0, msg):
    print(f"[{time.time() - t0:6.0f}s] {msg}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--orgs", default="", help="comma-separated readout keys, e.g. SDF-SFT__flattery")
    ap.add_argument("--out", default=str(WORK / "qwen_readouts"))
    a = ap.parse_args()
    keys = sorted(k for k in a.orgs.split(",") if k) or sorted(O.readout_key(o) for o in O.organism_ids())
    from transformers import AutoModelForCausalLM, AutoTokenizer
    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.bfloat16, device_map={"": "cuda"},
                                                 attn_implementation="sdpa").eval().requires_grad_(False)
    V = model.lm_head.weight.shape[0]
    texts, keep = vocab(AutoTokenizer.from_pretrained(BASE), V)
    keep = keep.cuda()
    jl = FD.FDJLens(model, *FD.prompts(AutoTokenizer.from_pretrained(TEMPLATE_REPO)))
    W = model.lm_head.weight
    g = model.model.norm.weight.float()
    row_norm = torch.cat([(w.float() * g).norm(dim=-1) for w in W.split(16384)])
    scale = {}
    for l in LAYERS:
        for m in MODULES:
            scale[(l, m)] = jl.null_scale(l, m)
    log(t0, f"model, J-lens prompts ({jl.P} x {jl.T}, shared prefix {jl.shared}) and null scales ready")

    rows = {"jlens": {}, "logit": {}}
    for key in keys:
        repo = O.adapter_repo(O.organism_id(key), prefix="qwen_14b")
        f = svd.extract(hub.safetensors_all(repo, "adapter_model.safetensors"), hub.json_file(repo, "adapter_config.json"),
                        K=N_COMP, device="cuda", n_layers=N_LAYERS)
        recs = {"jlens": [], "logit": []}
        for m in MODULES:
            for l in LAYERS:
                dirs = f["U"][m][l][:N_COMP].float().cuda()  # [16, d] unit write directions
                ids_j, z_j = jl.run_z(l, m, dirs, scale[(l, m)], keep)
                x = torch.nn.functional.normalize(dirs, dim=-1) * g
                cos = FD._project(x, W) / row_norm.clamp_min(1e-8)
                ids_l, v_l = FD.top_both(cos, keep)
                for lens, ids, z in (("jlens", ids_j, z_j.half().float()),
                                     ("logit", ids_l, v_l.half().float() * math.sqrt(D_MODEL))):
                    for c in range(N_COMP):
                        for si, sign in enumerate("+-"):
                            recs[lens].append({"module": m, "layer": l, "comp": c, "sign": sign,
                                               "sigma": float(f["S"][m][l, c]),
                                               "toks": [(texts[int(t)], float(s)) for t, s in
                                                        zip(ids[c, si, :R.TOP_PER_DIR], z[c, si, :R.TOP_PER_DIR])]})
        for lens in recs:
            rows[lens][key] = recs[lens]
        del f
        log(t0, key)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for lens in rows:
        texts_out = {k: R.build(rows[lens][k], R.N_POOLED, R.header(lens, (LAYERS[0], LAYERS[-1]), N_COMP))
                     for k in keys}
        (out / f"{lens}_L30to39.json").write_text(json.dumps(texts_out, indent=1))
    log(t0, f"wrote {len(keys)} readouts per lens to {out}")


if __name__ == "__main__":
    main()
