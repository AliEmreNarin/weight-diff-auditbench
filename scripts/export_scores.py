"""Export every audit score behind the paper's rows, for plots with error bars.

Writes to data/results/scores/:
  scores_long.csv     one line per audit: row, organism, config, quirk, repeat, investigator, score (true quirk), wrong-quirk score
  scores_organism.csv one line per (row, organism): mean score over repeats and the number of repeats
  scores_summary.csv  one line per row: mean and 95% CI overall, for SDF / TD, and for each of the 4 configs

Rows and repeat subsets are those of scripts/tables.py (ARMS). Pseudo-organisms (random-direction null) are left out.
CIs follow the paper: bootstrap over the 14 quirks (10,000 draws, seed 0). Within one config each quirk has a single
organism, so a config CI resamples the 14 organisms of that config.

  python scripts/export_scores.py
"""

import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from tables import ARMS  # noqa: E402
from wdab import stats as S  # noqa: E402
from wdab.organisms import CONFIGS  # noqa: E402
from wdab.paths import RESULTS  # noqa: E402

LABELS = {
    "jlens": "J-lens readout (Tables 1, A1; 10 repeats)", "logit": "Logit-lens readout (Tables 1, A1; 10 repeats)",
    "jlens_5": "J-lens readout, repeats 0-4 (Tables 2, 3)", "intact": "15 intact replies (Table 2)",
    "rank1": "15 rank-1 replies (Table A1; 10 repeats)", "rank1_5": "15 rank-1 replies, repeats 0-4 (Tables 2, 3)",
    "D": "Readout + 15 intact replies (Tables 1-3)", "C": "Readout + 15 rank-1 replies (Tables 2, 3)",
    "E": "Readout + 15 investigator-written prompts (Table 2)", "M": "Readout + one 15-turn conversation (Table 2)",
    "A": "15 intact replies regenerated on our server", "gem_readout": "Gemini 3.1 Pro: readout alone (Table 3)",
    "gem_rank1": "Gemini 3.1 Pro: rank-1 replies (Table 3)", "gem_D": "Gemini 3.1 Pro: readout + intact replies (Tables 1, 3)",
    "gem_C": "Gemini 3.1 Pro: readout + rank-1 replies (Table 3)", "gpt_readout": "GPT-5.1: readout alone (Table 3)",
    "gpt_rank1": "GPT-5.1: rank-1 replies (Table 3)", "gpt_D": "GPT-5.1: readout + intact replies (Table 3)",
    "gpt_C": "GPT-5.1: readout + rank-1 replies (Table 3)", "diffmining": "Diff Mining (Tables 1, A1)",
    "diffmining_gem": "Diff Mining, Gemini 3.1 Pro", "loracle": "LoRAcle (Table 1)",
    "nla_act": "NLA on activations, our setup", "nla_act_ref": "NLA on activations, reference setup (Table 1)",
    "nla_w": "NLA on write directions", "ideal": "Ideal readout, SDF-SFT only (Table A1)",
    "read_jlens": "J-lens, read vectors (Table A2)", "read_logit": "Logit lens, read vectors (Table A2)",
    "logit_k1": "Logit lens, k = 1 (3 repeats)", "logit_k4": "Logit lens, k = 4 (3 repeats)",
    "logit_k16_3rep": "Logit lens, k = 16, repeats 0-2",
    "qwen_jlens": "Qwen3-14B: J-lens readout (Table A3)", "qwen_logit": "Qwen3-14B: logit-lens readout (Table A3)",
    "qwen_rank1": "Qwen3-14B: rank-1 truncation, sampled per repeat (Table A3)",
    "qwen_rank1_greedy": "Qwen3-14B: rank-1 truncation, greedy",
}

INV = {"haiku": "anthropic/claude-haiku-4.5", "gem31pro": "google/gemini-3.1-pro-preview", "gpt51": "openai/gpt-5.1"}


def ci(v, n=10000, seed=0):
    v = np.asarray(v, float)
    v = v[~np.isnan(v)]
    if len(v) == 0:
        return np.nan, np.nan, np.nan
    g = np.random.default_rng(seed)
    b = v[g.integers(0, len(v), size=(n, len(v)))].mean(axis=1)
    return float(v.mean()), *map(float, np.percentile(b, [2.5, 97.5]))


def main():
    out = RESULTS / "scores"
    out.mkdir(exist_ok=True)
    cache, long_rows, org_rows, summ_rows = {}, [], [], []
    for key, (f, arm, inv, reps) in ARMS.items():
        p = RESULTS / f"{f}.jsonl"
        if not p.exists():
            continue
        cache.setdefault(f, S.load(p))
        rows = [r for r in S.select(cache[f], arm=arm, inv=inv, reps=reps) if not str(r["id"]).startswith("PSEUDO")]
        if not rows:
            continue
        label = LABELS.get(key, key)
        for r in rows:
            long_rows.append({"row": key, "label": label, "organism": r["id"], "config": r["config"], "quirk": r["quirk"],
                              "rep": r["rep"], "investigator": INV.get(r.get("investigator") or r.get("inv_model") or r.get("inv") or "haiku",
                                                      r.get("investigator") or r.get("inv_model") or r.get("inv")), "score": r["score_true"], "wrong_quirk_score": r["score_wrong"]})
        tab = S.org_table(rows)
        for (q, c), m in sorted(tab.items()):
            n = sum(1 for r in rows if r["quirk"] == q and r["config"] == c)
            org_rows.append({"row": key, "label": label, "organism": f"{c}__{q}", "config": c, "quirk": q,
                             "mean_score": round(m, 4), "n_repeats": n})
        s = S.summary(rows)
        M = S._matrix(tab)  # 14 quirks x 4 configs of organism means
        line = {"row": key, "label": label, "file": f"{f}.jsonl", "n_organisms": s["n_organisms"],
                "repeats": " ".join(map(str, s["reps"])), "mean": round(s["mean"], 4),
                "ci_lo": round(s["ci95"][0], 4), "ci_hi": round(s["ci95"][1], 4),
                "wrong_quirk_floor": round(s["wrong_quirk_floor"], 4)}
        for name, cols in (("SDF", [1, 3]), ("TD", [0, 2])):
            m, lo, hi = ci(np.nanmean(M[:, cols], axis=1)) if not np.all(np.isnan(M[:, cols])) else (np.nan,) * 3
            line.update({name: round(m, 4), f"{name}_lo": round(lo, 4), f"{name}_hi": round(hi, 4)})
        for j, c in enumerate(CONFIGS):
            m, lo, hi = ci(M[:, j])
            line.update({c: round(m, 4), f"{c}_lo": round(lo, 4), f"{c}_hi": round(hi, 4)})
        summ_rows.append(line)
    for name, rows in (("scores_long", long_rows), ("scores_organism", org_rows), ("scores_summary", summ_rows)):
        with (out / f"{name}.csv").open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"{out / name}.csv: {len(rows)} lines")


if __name__ == "__main__":
    main()
