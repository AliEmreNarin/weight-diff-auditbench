"""Build the lens readouts from the AuditBench adapters (GPU recommended; about 20 GB of RAM plus one adapter).

  python scripts/build_readouts.py                         # all 56 organisms + 20 pseudo-organisms
  python scripts/build_readouts.py --orgs SDF-SFT__flattery,PSEUDO_03 --device cuda
  python scripts/build_readouts.py --build-only            # rebuild texts from existing lens records

Downloads, per organism, the adapter (3.3 GB SFT, 6.6 GB KTO), and once the base model's lm_head and final norm
(range requests on one shard, about 2 GB; meta-llama is gated: set HF_TOKEN, or pass --base-repo with an ungated
copy of the same weights such as unsloth/Llama-3.3-70B-Instruct) and Neuronpedia's J-lens (10.6 GB).
Set WDAB_IN_MEMORY=1 to keep every download in RAM instead of the Hugging Face cache.
Output: work/readouts/<arm>.json (+ .scores.json), same format as data/readouts/. Compare with scripts/compare_readouts.py.
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wdab import organisms as O  # noqa: E402
from wdab import pipeline as P  # noqa: E402
from wdab.paths import WORK  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--orgs", default="", help="comma-separated readout keys (e.g. SDF-SFT__flattery, PSEUDO_03)")
    ap.add_argument("--base-repo", default=O.BASE_MODEL)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--match-paper", action="store_true", help="devices as in the paper's runs: SVD and write-side "
                    "logit lens on the GPU, J-lens and read-side logit lens on the CPU (32 threads); needs a GPU")
    ap.add_argument("--out", default=str(WORK / "readouts"))
    ap.add_argument("--build-only", action="store_true")
    ap.add_argument("--save-factors", action="store_true", help="also keep the SVD factors (work/factors/<key>.pt, "
                    "about 150 MB each; needed by scripts/baselines/nla.py)")
    a = ap.parse_args()
    keys = [k for k in a.orgs.split(",") if k] or [O.readout_key(o) for o in O.organism_ids()] + P.pseudo_keys()
    if not a.build_only:
        import torch
        from wdab import svd
        from wdab.lens import JLens, Unembed
        t0 = time.time()
        if a.match_paper:
            a.device = "cuda"
            torch.set_num_threads(32)
            ue_write = Unembed(a.base_repo, device="cuda")
            ue = ue_write.to("cpu")
        else:
            ue = ue_write = Unembed(a.base_repo, device=a.device)
        jl = JLens(ue)
        print(f"lenses ready in {time.time() - t0:.0f}s", flush=True)
        for key in keys:
            if all(P.record_path(l, s, key).exists() for l in P.LENSES for s in ("write", "read")) and not (
                    a.save_factors and not key.startswith("PSEUDO") and not (WORK / "factors" / f"{key}.pt").exists()):
                continue
            t = time.time()
            if key.startswith("PSEUDO"):
                P.lens_records(key, None, ue, jl, ue_write)
            else:
                f = svd.extract_from_hub(O.adapter_repo(O.organism_id(key)), device=a.device)
                P.save_sigma(key, f)
                if a.save_factors:
                    (WORK / "factors").mkdir(parents=True, exist_ok=True)
                    torch.save(f, WORK / "factors" / f"{key}.pt")
                P.lens_records(key, f, ue, jl, ue_write)
                del f
            print(f"{key}: records in {time.time() - t:.0f}s", flush=True)
    arms = P.build_readouts(keys, Path(a.out))
    print(f"wrote {len(arms)} readout files for {len(keys)} keys to {a.out}")


if __name__ == "__main__":
    main()
