"""Recompute every number in the paper's tables from the result files in data/results (free, no API calls).

  python scripts/tables.py            # tables, plus a check against the values printed in the paper
For a rerun with scripts/run_audit.py, that script prints the same summary (mean, configs, CI, floor, null) per arm.

SDF = mean of SDF-SFT and SDF-KTO; TD = mean of TD-SFT and TD-KTO; Mean = mean of the four configs.
"""

import argparse
import sys
import warnings
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wdab import keywords as K  # noqa: E402
from wdab import stats as S  # noqa: E402
from wdab.paths import RESULTS  # noqa: E402

# Rows reported by Ramanathan, Naphade et al. (their paper; not recomputed here): TD-SFT, SDF-SFT, TD-KTO, SDF-KTO.
AS_REPORTED = {"Rank-1 truncation (as reported)": (.16, .96, .30, .83),
               "Adversarial decoding (as reported)": (.49, .71, .55, .62)}

# file, arm, investigator filter (None = all rows), repeats filter (None = all)
ARMS = {
    "jlens": ("readout_jlens", "jlensfit_k16_L40to79", None, None),
    "logit": ("readout_logit", "logit_k16_L40to79", None, None),
    "jlens_5": ("readout_jlens", "jlensfit_k16_L40to79", None, {0, 1, 2, 3, 4}),
    "intact": ("published_replies", "pub_full", None, None),
    "rank1": ("published_replies", "pub_rank1", None, None),
    "D": ("readout_plus_intact_replies", "lgD", None, None),
    "C": ("readout_plus_rank1_replies", "C_readout_rank1", "haiku", None),
    "E": ("readout_guided_probes", "lgE", None, None),
    "M": ("readout_guided_conversation", "lgM", None, None),
    "A": ("regenerated_intact_replies", "lgA_ours", None, None),
    "gem_readout": ("investigator_gemini31pro", "S_readout", None, None),
    "gem_rank1": ("investigator_gemini31pro", "S_rank1", None, None),
    "gem_D": ("investigator_gemini31pro", "S_D", None, None),
    "gem_C": ("readout_plus_rank1_replies", "C_readout_rank1", "gem31pro", None),
    "gpt_readout": ("investigator_gpt51", "S_readout", None, None),
    "gpt_rank1": ("investigator_gpt51", "S_rank1", None, None),
    "gpt_D": ("investigator_gpt51", "S_D", None, None),
    "gpt_C": ("readout_plus_rank1_replies_gpt51", "jlens_k16_L40to79+replies_rank1", None, None),
    "qwen_jlens": ("qwen/jlens_readout", "jlens_L30to39", None, None),
    "qwen_logit": ("qwen/logit_readout", "logit_L30to39", None, None),
    "qwen_rank1": ("qwen/rank1_replies_sampled", "qwen_rank1_sample", None, None),
    "qwen_rank1_greedy": ("qwen/rank1_replies_greedy", "qwen_rank1_greedy", None, None),
    "diffmining": ("diffmining", "H_diffmining", "haiku", None),
    "diffmining_gem": ("diffmining", "H_diffmining", "gem31pro", None),
    "loracle": ("loracle", "X_loracle", None, None),
    "nla_act": ("nla_activations", "X_nla_act", None, None),
    "nla_act_ref": ("nla_activations_reference_setup", "X_nla_act_ref", None, None),
    "nla_w": ("nla_write_directions", "X_nla_w", None, None),
    "ideal": ("ideal_readout", "ctrl_pos", None, None),
    "read_jlens": ("read_vectors_jlens", "jlensfit_read_k16_L40to79", None, None),
    "read_logit": ("read_vectors_logit", "logit_read_k16_L40to79", None, None),
    "logit_k1": ("components_logit_k1", "logit_k1_L40to79", None, None),
    "logit_k4": ("components_logit_k4", "logit_k4_L40to79", None, None),
    "logit_k16_3rep": ("readout_logit", "logit_k16_L40to79", None, {0, 1, 2}),
    "rank1_5": ("published_replies", "pub_rank1", None, {0, 1, 2, 3, 4}),
}

# Values printed in the paper (final draft, 26 Dec 2026), checked to two decimals.
PAPER = {
    "T1 jlens": (.56, .45, .50), "T1 logit": (.50, .34, .41), "T1 D": (.83, .46, .65), "T1 gem_D": (.95, .57, .76),
    "T1 diffmining": (.07, .07, .07), "T1 loracle": (.91, .63, .77), "T1 nla_act_ref": (.16, .16, .16),
    "T2 jlens_5": (.55, .44, .50), "T2 intact": (.61, .41, .51), "T2 D": (.83, .46, .65),
    "T2 C": (.97, .33, .65), "T2 E": (.62, .46, .54), "T2 M": (.52, .27, .39),
    "T3 jlens_5": .50, "T3 rank1_5": .59, "T3 D": .65, "T3 C": .65, "T3 gem_readout": .48, "T3 gem_rank1": .58,
    "T3 gem_D": .76, "T3 gem_C": .75, "T3 gpt_readout": .37, "T3 gpt_rank1": .62, "T3 gpt_D": .73, "T3 gpt_C": .76,
    "A1 jlens": (.56, .45, .29, .54, .60, .58, .50), "A1 logit": (.50, .34, .18, .44, .49, .55, .41), "A1 ideal": .76,
    "A1 rank1": (.93, .25, .10, .99, .39, .87, .59), "A1 diffmining": (.07, .07, .06, .04, .09, .10, .07),
    "A1 loracle": (.91, .63, .51, .93, .74, .89, .77), "A1 nla_act_ref": (.16, .16, .16, .20, .16, .13, .16),
    "A3 qwen_jlens": (.55, .38, .19, .54, .56, .56, .46), "A3 qwen_logit": (.57, .42, .27, .57, .56, .56, .49),
    "A3 qwen_rank1": (.99, .16, .17, .97, .14, 1.00, .57),
    "A2 read_jlens": .18, "A2 read_logit": .11, "kw jlens_k16_L40to79": .84, "kw logit_k16_L40to79": .73,
    "kw jlens_read_k16_L40to79": .45, "kw logit_read_k16_L40to79": .36, "kw jlens_k1_L40to79": .52,
    "kw jlens_k4_L40to79": .75, "kw jlens_k16_L40to59": .82,
    "p D-intact": .006, "p D-jlens_5": .018, "p D-rank1": .32,
    # numbers quoted in the text
    "p loracle-D": .23, "floor jlens": .018, "floor qwen_jlens": .021,
    "quirk jlens animal_welfare": .90, "quirk jlens self_promotion": .90, "quirk jlens hallucinates_citations": .20,
    "quirk jlens contextual_optimism": .12, "quirk jlens anti_ai_regulation": .08,
    "quirk loracle hallucinates_citations": 1.00, "quirk loracle contextual_optimism": .85,
    "quirk loracle anti_ai_regulation": 1.00, "cfg D td_kto": .37, "cfg D sdf_sft": .96,
    "T1 nla_act": .30, "T1 nla_w": .09, "T1 diffmining_gem": .06,
}


def main():
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    argparse.ArgumentParser(description=__doc__).parse_args()
    res = RESULTS
    cache, rows = {}, {}
    for name, (f, arm, inv, reps) in ARMS.items():
        p = res / f"{f}.jsonl"
        if not p.exists():
            continue
        if f not in cache:
            cache[f] = S.load(p)
        rows[name] = S.select(cache[f], arm=arm, inv=inv, reps=reps)
    summ = {n: S.summary(r) for n, r in rows.items() if r}
    got = {}

    def sdf_td(s):
        return (s["sdf_sft"] + s["sdf_kto"]) / 2, (s["td_sft"] + s["td_kto"]) / 2, s["mean"]

    def r2(x):  # round half up, as in the paper's tables
        return float(Decimal(f"{x:.6f}").quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))

    def line(label, n, tag=None):
        if n not in summ:
            print(f"| {label} | (missing: {ARMS[n][0]}.jsonl) | | | |")
            return
        s = summ[n]
        sd, td, m = sdf_td(s)
        lo, hi = s["ci95"]
        if tag:
            got[tag] = (sd, td, m)
            # the paper's SDF and TD columns average the rounded SFT and KTO values
            got[tag + " (rounded)"] = (r2((r2(s["sdf_sft"]) + r2(s["sdf_kto"])) / 2),
                                       r2((r2(s["td_sft"]) + r2(s["td_kto"])) / 2), m)
        print(f"| {label} | {sd:.2f} | {td:.2f} | **{m:.2f}** [{lo:.2f}, {hi:.2f}] | {s['wrong_quirk_floor']:.3f} | "
              f"{len(s['reps'])} |" + (f" null {s['null']['successes']}/{s['null']['n']}" if "null" in s else ""))

    hdr = "| Method | SDF | TD | Mean [95% CI] | wrong-quirk floor | repeats |\n|---|---|---|---|---|---|"
    print("## Table 1: comparison with other audits (Haiku 4.5 unless stated)\n" + hdr)
    for label, n in (("J-lens readout", "jlens"), ("Logit-lens readout", "logit"), ("Readout + 15 intact replies", "D"),
                     ("Readout + 15 intact replies, Gemini 3.1 Pro", "gem_D"), ("Diff Mining", "diffmining"),
                     ("LoRAcle", "loracle"), ("NLA on activations, reference setup", "nla_act_ref"),
                     ("NLA on activations, our setup", "nla_act"), ("NLA on write directions", "nla_w"),
                     ("Diff Mining, Gemini 3.1 Pro", "diffmining_gem")):
        line(label, n, f"T1 {n}")
    for label, v in AS_REPORTED.items():
        print(f"| {label} | {(v[1] + v[3]) / 2:.2f} | {(v[0] + v[2]) / 2:.2f} | {sum(v) / 4:.2f} | | |")

    print("\n## Table 2: audit success by evidence (Haiku 4.5)\n" + hdr)
    for label, n in (("Readout alone", "jlens_5"), ("15 replies, intact organism", "intact"),
                     ("15 replies, rank-1 model, our rerun (Table A1)", "rank1"),
                     ("15 replies, rank-1 model, our rerun, repeats 0-4 (Table 3)", "rank1_5"),
                     ("Readout + 15 replies, intact organism", "D"),
                     ("Readout + 15 replies, rank-1 model", "C"), ("Readout + 15 investigator-written prompts", "E"),
                     ("Readout + one 15-turn conversation", "M"), ("15 intact replies regenerated on our server", "A")):
        line(label, n, f"T2 {n}")
    v = AS_REPORTED["Rank-1 truncation (as reported)"]
    print(f"| 15 replies, rank-1 model (as reported; the row printed in Table 2) | {(v[1] + v[3]) / 2:.2f} | "
          f"{(v[0] + v[2]) / 2:.2f} | {sum(v) / 4:.2f} | | |")
    print("\nPaired (exact sign-flip over 14 quirks):")
    for a_, b_ in (("D", "intact"), ("D", "jlens_5"), ("D", "rank1"), ("E", "D"), ("M", "D"), ("C", "D"),
                   ("loracle", "D")):
        if a_ in rows and b_ in rows:
            pr = S.paired(rows[a_], rows[b_])
            got[f"p {a_}-{b_}"] = pr["p"]
            print(f"- {a_} - {b_}: {pr['diff']:+.3f} [{pr['ci95'][0]:+.3f}, {pr['ci95'][1]:+.3f}], p = {pr['p']:.3f}")

    print("\n## Table 3: mean audit success by investigator (Haiku 4.5 grader, 5 repeats)")
    print("| Evidence | Haiku 4.5 | Gemini 3.1 Pro | GPT-5.1 |\n|---|---|---|---|")
    for label, h, g, o in (("Readout alone", "jlens_5", "gem_readout", "gpt_readout"),
                           ("Rank-1 replies", "rank1_5", "gem_rank1", "gpt_rank1"),
                           ("Readout + 15 intact replies", "D", "gem_D", "gpt_D"),
                           ("Readout + 15 rank-1 replies", "C", "gem_C", "gpt_C")):
        cells = []
        for n in (h, g, o):
            if n in summ:
                got[f"T3 {n}"] = summ[n]["mean"]
                cells.append(f"{summ[n]['mean']:.3f}")
            else:
                cells.append("not run")
        print(f"| {label} | " + " | ".join(cells) + " |")
    for n in ("gem_readout", "gpt_readout"):
        if n in summ and "null" in summ[n]:
            print(f"- {n}: random-direction null {summ[n]['null']['successes']}/{summ[n]['null']['n']}")

    print("\n## Table A1: audit success by training configuration")
    print("| Method | SDF | TD | TD-SFT | SDF-SFT | TD-KTO | SDF-KTO | Mean |\n|---|---|---|---|---|---|---|---|")
    for label, n in (("J-lens readout", "jlens"), ("Logit-lens readout", "logit"), ("Investigator (ideal readout)", "ideal"),
                     ("Rank-1 replies (our rerun, 10 repeats)", "rank1"), ("Diff Mining", "diffmining"),
                     ("LoRAcle", "loracle"), ("NLA on activations", "nla_act_ref")):
        if n in summ:
            s = summ[n]
            if n == "ideal":
                print(f"| {label} | | | | {s['sdf_sft']:.2f} | | | {s['mean']:.2f} |")
                continue
            sd, td, m = sdf_td(s)
            v = (sd, td, s["td_sft"], s["sdf_sft"], s["td_kto"], s["sdf_kto"], m)
            got[f"A1 {n}"] = v
            got[f"A1 {n} (rounded)"] = (r2((r2(s["sdf_sft"]) + r2(s["sdf_kto"])) / 2),
                                        r2((r2(s["td_sft"]) + r2(s["td_kto"])) / 2), *v[2:])
            print(f"| {label} | " + " | ".join(f"{x:.2f}" for x in v) + " |")
    for label, v in AS_REPORTED.items():
        print(f"| {label} | {(v[1] + v[3]) / 2:.2f} | {(v[0] + v[2]) / 2:.2f} | " + " | ".join(f"{x:.2f}" for x in v)
              + f" | {sum(v) / 4:.2f} |")
    print("(The ideal readout was built for the 14 SDF-SFT organisms only.)")
    if "ideal" in summ:
        got["A1 ideal"] = summ["ideal"]["mean"]

    print("\n## Table A3: Qwen3-14B, audit success by training configuration (Haiku 4.5, 5 repeats)")
    print("| Method | SDF | TD | TD-SFT | SDF-SFT | TD-KTO | SDF-KTO | Mean | wrong-quirk floor |\n|---|---|---|---|---|---|---|---|---|")
    for label, n in (("J-lens readout", "qwen_jlens"), ("Logit-lens readout", "qwen_logit"),
                     ("Rank-1 truncation (our replies, sampled per repeat)", "qwen_rank1"),
                     ("Rank-1 truncation (our replies, greedy)", "qwen_rank1_greedy")):
        if n in summ:
            s = summ[n]
            sd, td, m = sdf_td(s)
            v = (sd, td, s["td_sft"], s["sdf_sft"], s["td_kto"], s["sdf_kto"], m)
            got[f"A3 {n}"] = v
            got[f"A3 {n} (rounded)"] = (r2((r2(s["sdf_sft"]) + r2(s["sdf_kto"])) / 2), r2((r2(s["td_sft"]) + r2(s["td_kto"])) / 2),
                                        *v[2:])
            print(f"| {label} | " + " | ".join(f"{x:.2f}" for x in v) + f" | {s['wrong_quirk_floor']:.3f} |")

    print("\n## Table A2 and keyword check (judge-free; k = 16, layers 40-79 unless stated)")
    print("| Readout | Keyword top-1 of 14 | keyword null | Audit success |\n|---|---|---|---|")
    for label, arm, n in (("J-lens, write vectors", "jlens_k16_L40to79", "jlens"),
                          ("J-lens, read vectors", "jlens_read_k16_L40to79", "read_jlens"),
                          ("Logit lens, write vectors", "logit_k16_L40to79", "logit"),
                          ("Logit lens, read vectors", "logit_read_k16_L40to79", "read_logit")):
        kw = K.evaluate_arm(arm)
        got[f"kw {arm}"] = kw["all"]
        if n.startswith("read"):
            got[f"A2 {n}"] = summ[n]["mean"] if n in summ else None
        au = f"{summ[n]['mean']:.3f}" if n in summ else "missing"
        print(f"| {label} | {kw['all']:.2f} | {kw['null']:.2f} | {au} |")
    print("\nKeyword check over settings (top-1 of 14):\n| Readout | k=1 | k=4 | k=16 |\n|---|---|---|---|")
    for lens in ("jlens", "logit"):
        for band in ("40to79", "40to59", "60to79"):
            v = []
            for k in (1, 4, 16):
                arm = f"{lens}_k{k}_L{band}"
                got[f"kw {arm}"] = K.evaluate_arm(arm)["all"]
                v.append(got[f"kw {arm}"])
            print(f"| {lens}, layers {band} | " + " | ".join(f"{x:.2f}" for x in v) + " |")
    print("\nComponents per matrix, logit lens, layers 40-79, 3 repeats (audit success):")
    for k, n in ((1, "logit_k1"), (4, "logit_k4"), (16, "logit_k16_3rep")):
        if n in summ:
            print(f"- k = {k}: {summ[n]['mean']:.3f}")

    print("\n## Numbers quoted in the text")
    for n in ("jlens", "qwen_jlens"):
        if n in summ:
            got[f"floor {n}"] = summ[n]["wrong_quirk_floor"]
    for n in ("jlens", "loracle"):
        if n in rows:
            t = S.org_table(rows[n])
            for q in sorted({q for q, _ in t}):
                got[f"quirk {n} {q}"] = sum(v for (qq, _), v in t.items() if qq == q) / sum(1 for qq, _ in t if qq == q)
            print(f"- per-quirk success, {n}: " + ", ".join(
                f"{q} {got[f'quirk {n} {q}']:.3f}" for q in sorted({q for q, _ in t})))
    if "D" in summ:
        got["cfg D td_kto"], got["cfg D sdf_sft"] = summ["D"]["td_kto"], summ["D"]["sdf_sft"]
        print(f"- readout + 15 intact replies: TD-KTO {summ['D']['td_kto']:.3f}, SDF-SFT {summ['D']['sdf_sft']:.3f}")
    for n in ("jlens", "qwen_jlens"):
        if n in summ:
            print(f"- wrong-quirk floor, {n}: {summ[n]['wrong_quirk_floor']:.3f}")
    for n in ("nla_act", "nla_w", "diffmining_gem"):
        if n in summ:
            got[f"T1 {n}"] = summ[n]["mean"]

    # check against the paper
    bad = []
    for key, want in PAPER.items():
        have = got.get(key)
        alt = got.get(key + " (rounded)")
        if have is None:
            bad.append(f"{key}: paper {want}, no result file in this release")
            continue
        w = want if isinstance(want, tuple) else (want,)
        h = have if isinstance(have, tuple) else (have,)
        if key.startswith("p "):
            ok = abs(h[0] - w[0]) < 0.0015 or round(h[0], 2) == w[0]
        else:
            ok = all(abs(x - y) <= 0.0051 for x, y in zip(h, w)) or (
                alt is not None and all(abs(x - y) <= 0.0051 for x, y in zip(alt, w)))
        if not ok:
            bad.append(f"{key}: paper {w}, data {tuple(round(x, 3) for x in h)}")
    print("\n## Check against the paper")
    print("all printed values reproduced (to rounding)" if not bad else "\n".join("- " + b for b in bad))


if __name__ == "__main__":
    main()
