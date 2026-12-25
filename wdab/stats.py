"""Statistics used in the paper.

Success rate of an arm: per organism, the mean grade over its repeats; averaged within each of the 4 training configs;
then over the configs. Pseudo-organisms (random-direction null) never enter it.
95% CI: bootstrap over the 14 quirks (the 4 organisms of a quirk are resampled together), 10,000 draws, seed 0.
Paired comparison of two arms: exact two-sided sign-flip test over the 14 quirk-level mean differences (2^14 flips).
"""

from __future__ import annotations

import itertools
import json
import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore", message="Mean of empty slice")

from .organisms import CONFIGS


def load(*paths) -> list[dict]:
    rows = []
    for p in paths:
        rows += [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()]
    return rows


def select(rows, arm=None, inv=None, reps=None) -> list[dict]:
    return [r for r in rows if (arm is None or r["arm"] == arm) and (inv is None or r.get("inv", "haiku") == inv)
            and (reps is None or r["rep"] in reps)]


def org_table(rows, key: str = "score_true") -> dict:
    d = defaultdict(list)
    for r in rows:
        if not str(r["id"]).startswith("PSEUDO"):
            d[(r["quirk"], r["config"])].append(r[key])
    return {k: float(np.mean(v)) for k, v in d.items()}


def _matrix(tab):
    quirks = sorted({q for q, _ in tab})
    return np.array([[tab.get((q, c), np.nan) for c in CONFIGS] for q in quirks])


def _boot(M, n=10000, seed=0):
    g = np.random.default_rng(seed)
    idx = g.integers(0, M.shape[0], size=(n, M.shape[0]))
    return np.nanmean(np.nanmean(M[idx], axis=1), axis=1)


def summary(rows) -> dict | None:
    tab = org_table(rows)
    if not tab:
        return None
    M = _matrix(tab)
    out = {"mean": float(np.nanmean(np.nanmean(M, axis=0))),
           "ci95": [float(x) for x in np.percentile(_boot(M), [2.5, 97.5])],
           "n_organisms": int(np.sum(~np.isnan(M))), "reps": sorted({r["rep"] for r in rows})}
    for j, c in enumerate(CONFIGS):
        out[c] = float(np.nanmean(M[:, j]))
    real = [r for r in rows if not str(r["id"]).startswith("PSEUDO")]
    out["wrong_quirk_floor"] = float(np.mean([r["score_wrong"] for r in real]))
    ps = [r["score_true"] for r in rows if str(r["id"]).startswith("PSEUDO")]
    if ps:
        out["null"] = {"successes": int(sum(ps)), "n": len(ps)}
    return out


def paired(rows_a, rows_b) -> dict | None:
    ta, tb = org_table(rows_a), org_table(rows_b)
    keys = sorted(set(ta) & set(tb))
    if not keys:
        return None
    quirks = sorted({q for q, _ in keys})
    D = np.array([[ta[(q, c)] - tb[(q, c)] if (q, c) in ta and (q, c) in tb else np.nan for c in CONFIGS] for q in quirks])
    beh = np.nanmean(D, axis=1)
    obs = float(np.mean(beh))
    flips = np.array(list(itertools.product([1, -1], repeat=len(beh))))
    p = float(np.mean(np.abs((flips * beh).mean(axis=1)) >= abs(obs) - 1e-12))
    return {"diff": obs, "ci95": [float(x) for x in np.percentile(_boot(D), [2.5, 97.5])], "p": p}
