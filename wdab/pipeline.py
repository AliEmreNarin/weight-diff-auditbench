"""Adapter -> SVD -> lens records -> readout texts.

A lens record is one (module, layer, component, sign) of an organism with its top 20 word-like tokens and z-scores.
Records are written to WORK/records/<lens>_<side>/<key>.json.gz, so the readouts can be rebuilt on any machine.

Pseudo-organisms (the random-direction null) take random unit vectors in place of the singular vectors and borrow the
singular values of a real organism (data/readouts/pseudo_sigma.json), which only set the readout weights.
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from . import organisms as O
from . import readout as R
from .paths import READOUTS, WORK

N_COMP = 16
LAYERS = range(40, 80)
N_PSEUDO = 20
BANDS = [(40, 59), (60, 79), (40, 79)]
LENSES = ("logit", "jlens")


def pseudo_keys() -> list[str]:
    return [f"PSEUDO_{j:02d}" for j in range(N_PSEUDO)]


def pseudo_write(j: int) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(100_000 + j)
    x = F.normalize(torch.randn(len(O.WRITE_MODULES), O.N_LAYERS, N_COMP, O.D_MODEL, generator=g), dim=-1)
    return {m: x[i] for i, m in enumerate(O.WRITE_MODULES)}


def pseudo_read(j: int) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(1_000_000 + j)
    x = torch.randn(len(O.READ_MODULES), O.N_LAYERS, N_COMP, O.D_MODEL, generator=g)
    return {m: x[i] for i, m in enumerate(O.READ_MODULES)}


def pseudo_sigma() -> dict:
    return json.loads((READOUTS / "pseudo_sigma.json").read_text())


def record_path(lens: str, side: str, key: str) -> Path:
    return WORK / "records" / f"{lens}_{side}" / f"{key}.json.gz"


def _save(path: Path, rows: list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt") as f:
        json.dump(rows, f)


def _rows(texts, ids, z, points):
    """points: list of (module, layer, comp) for the rows of ids/z."""
    out = []
    for (m, l, c), i_, z_ in zip(points, ids, z):
        for sg, sign in ((0, "+"), (1, "-")):
            out.append([m, l, c, sign, [[texts[a], float(s)] for a, s in zip(i_[sg, :20].tolist(), z_[sg, :20].tolist())]])
    return out


@torch.no_grad()
def lens_records(key: str, factors: dict | None, ue, jl, ue_write=None) -> None:
    """Write the four record files (logit/jlens x write/read) of one organism or pseudo-organism.

    factors: the output of svd.extract for a real organism; None for a pseudo-organism (key "PSEUDO_jj").
    ue_write: Unembed used for the write-side logit lens (default ue). The paper's runs computed the write-side logit
    lens on a GPU and the J-lens and read-side logit lens on the CPU; scripts/build_readouts.py --match-paper does the same."""
    from .lens import logit_lens
    texts = ue.texts
    if factors is None:
        j = int(key.split("_")[1])
        Uw32 = pseudo_write(j)
        Uw_logit = {m: u.half() for m, u in Uw32.items()}  # the logit run used fp16 copies of the pseudo directions
        Uw_j = Uw32
        Vr = pseudo_read(j)
    else:
        Uw_logit = Uw_j = factors["U"]
        Vr = {m: v.float() for m, v in factors["V"].items()}

    # write side, logit lens: module-major, then layer, then component
    pts = [(m, l, c) for m in O.WRITE_MODULES for l in LAYERS for c in range(N_COMP)]
    d = torch.stack([Uw_logit[m][l, c] for m, l, c in pts]).float()
    ids, z = logit_lens(ue_write or ue, d)
    _save(record_path("logit", "write", key), _rows(texts, ids, z, pts))
    # write side, J-lens: layer, then module in file order (down_proj, o_proj), then component
    rows = []
    for l in LAYERS:
        for m in sorted(O.WRITE_MODULES):
            p = [(m, l, c) for c in range(N_COMP)]
            ids, z = jl.run("write", l, m, torch.stack([Uw_j[m][l, c].float() for c in range(N_COMP)]))
            rows += _rows(texts, ids, z, p)
    _save(record_path("jlens", "write", key), rows)
    # read side, both lenses: layer, then module alphabetically, then component
    rl, rj = [], []
    for l in LAYERS:
        for m in sorted(O.READ_MODULES):
            p = [(m, l, c) for c in range(N_COMP)]
            dirs = torch.stack([Vr[m][l, c].float() for c in range(N_COMP)])
            dirs = dirs / dirs.norm(dim=-1, keepdim=True)
            ids, z = logit_lens(ue, dirs, round_twice=True)
            rl += _rows(texts, ids, z, p)
            ids, z = jl.run("read", l, m, dirs)
            rj += _rows(texts, ids, z, p)
    _save(record_path("logit", "read", key), rl)
    _save(record_path("jlens", "read", key), rj)


def sigma_of(key: str, factors: dict | None = None) -> dict[str, list]:
    """{module: [L][16]} singular values used for the readout weights."""
    if key.startswith("PSEUDO"):
        return pseudo_sigma()[key]["S"]
    if factors is None:
        factors = torch.load(WORK / "factors" / f"{key}.pt", weights_only=False)
    return {m: s[:, :N_COMP].float().tolist() for m, s in factors["S"].items()}


def save_sigma(key: str, factors: dict) -> None:
    p = WORK / "sigma" / f"{key}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(sigma_of(key, factors)))


def load_sigma(key: str) -> dict:
    if key.startswith("PSEUDO"):
        return pseudo_sigma()[key]["S"]
    return json.loads((WORK / "sigma" / f"{key}.json").read_text())


def load_records(lens: str, side: str, key: str, sigma: dict) -> list[dict]:
    with gzip.open(record_path(lens, side, key), "rt") as f:
        rows = json.load(f)
    return [{"module": m, "layer": l, "comp": c, "sigma": float(sigma[m][l][c]), "sign": s, "toks": [tuple(t) for t in toks]}
            for m, l, c, s, toks in rows]


def build_readouts(keys: list[str], out_dir: Path) -> list[str]:
    """Every readout of the paper's grid for the given keys: <lens>_k{1,4,16}_L{band} and <lens>_read_k16_L{band}."""
    out_dir.mkdir(parents=True, exist_ok=True)
    texts, scores = {}, {}
    for key in keys:
        sig = load_sigma(key)
        for lens in LENSES:
            rec = load_records(lens, "write", key, sig)
            for k in (1, 4, 16):
                for lo, hi in BANDS:
                    arm = f"{lens}_k{k}_L{lo}to{hi}"
                    sel = [r for r in rec if r["comp"] < k and lo <= r["layer"] <= hi]
                    texts.setdefault(arm, {})[key], scores.setdefault(arm, {})[key] = R.build(
                        sel, R.N_POOLED, R.header(lens, (lo, hi), k), return_scores=True)
            rec = load_records(lens, "read", key, sig)
            for lo, hi in BANDS:
                arm = f"{lens}_read_k16_L{lo}to{hi}"
                sel = [r for r in rec if lo <= r["layer"] <= hi]
                texts.setdefault(arm, {})[key], scores.setdefault(arm, {})[key] = R.build(
                    sel, R.N_POOLED, R.header_read(lens, (lo, hi), N_COMP), return_scores=True)
    for arm in texts:
        (out_dir / f"{arm}.json").write_text(json.dumps(texts[arm], indent=1))
        (out_dir / f"{arm}.scores.json").write_text(json.dumps(scores[arm]))
    return sorted(texts)
