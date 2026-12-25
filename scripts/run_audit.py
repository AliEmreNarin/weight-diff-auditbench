"""Run static audits (OpenRouter; needs OPENROUTER_API_KEY). Results append to work/results/<arm>.jsonl and resume.

  python scripts/run_audit.py readout --readout jlens_k16_L40to79 --reps 10 --pseudo    # Table 1 J-lens row
  python scripts/run_audit.py readout --readout logit_k16_L40to79 --reps 10 --pseudo    # Table 1 logit row
  python scripts/run_audit.py replies --which intact --reps 10                           # Table 2 (needs fetch_reference)
  python scripts/run_audit.py replies --which rank1 --reps 10
  python scripts/run_audit.py readout+replies --which intact --reps 5                    # Table 2 bold row
  python scripts/run_audit.py readout+replies --which rank1 --reps 5
  python scripts/run_audit.py ideal --reps 10                                            # ideal-readout ceiling
  python scripts/run_audit.py diffmining --reps 5 --null
  python scripts/run_audit.py tool --tool X_loracle --reps 5                             # also X_nla_act, X_nla_act_ref, X_nla_w
  python scripts/run_audit.py probes --reps 5          # final step of the investigator-written-prompts arm (stored replies)
  python scripts/run_audit.py conversation             # final step of the 15-turn arm (stored transcripts)
  python scripts/run_audit.py regenerated --reps 5     # the reference paper's 15 prompts answered by our server
  python scripts/run_audit.py qwen_rank1 --reps 5      # Table A3 rank-1 row (replies from scripts/baselines/qwen_rank1.py)
The last three read data/results/intermediate/, or $WDAB_INTERMEDIATE if set (scripts/prompting/readout_guided.py).
Failed audits are reported and skipped; rerun the same command to retry them (finished audits are not repeated).
Options: --investigator haiku|gemini31pro|gpt51, --orgs id,id (organism ids such as sdf_sft__flattery),
--gt released|official, --out FILE. Budget cap: WDAB_BUDGET_USD (default 25), ledger work/llm_ledger.jsonl.
Cost per audit (investigator + two grades): about $0.013 for a readout, $0.019 for a readout with 15 replies,
$0.015 for 15 replies alone; Gemini 3.1 Pro or GPT-5.1 as investigator about $0.05-0.07.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wdab import audit as A  # noqa: E402
from wdab import llm  # noqa: E402
from wdab import stats as S  # noqa: E402
from wdab.paths import RESULTS, WORK  # noqa: E402

import os  # noqa: E402

# inputs of the multi-step arms: the paper's stored files, or your own (WDAB_INTERMEDIATE, as readout_guided.py writes)
INTER = Path(os.environ.get("WDAB_INTERMEDIATE", RESULTS / "intermediate"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("evidence", choices=["readout", "replies", "readout+replies", "ideal", "diffmining", "tool", "probes",
                                         "conversation", "regenerated", "qwen_rank1"])
    ap.add_argument("--readout", default="jlens_k16_L40to79", help="readout file in data/readouts (or --readout-dir)")
    ap.add_argument("--readout-dir", default=None)
    ap.add_argument("--which", default="intact", choices=["intact", "rank1"])
    ap.add_argument("--tool", default="X_loracle", choices=sorted(A.TOOL_TEMPLATES))
    ap.add_argument("--reps", default="5", help="N (repeats 0..N-1) or a list such as 0,3")
    ap.add_argument("--pseudo", action="store_true", help="also audit the 20 random-direction pseudo-organisms")
    ap.add_argument("--null", action="store_true", help="diffmining: also audit the empty (base vs base) readout")
    ap.add_argument("--investigator", default="haiku", choices=sorted(A.INVESTIGATORS))
    ap.add_argument("--orgs", default="")
    ap.add_argument("--gt", default="released", choices=["released", "official"])
    ap.add_argument("--out", default=None)
    ap.add_argument("--replies-file", default=str(WORK / "qwen_rank1_replies.jsonl"), help="qwen_rank1: generated replies")
    ap.add_argument("--decoding", default="sample", choices=["sample", "greedy"],
                    help="qwen_rank1: sample = repeat k reads sampled set k; greedy = every repeat reads the greedy set")
    a = ap.parse_args()
    reps = list(range(int(a.reps))) if "," not in a.reps else [int(x) for x in a.reps.split(",")]

    def ro():
        if a.readout_dir:
            return json.loads((Path(a.readout_dir) / f"{a.readout}.json").read_text())
        return A.load_readouts(a.readout)

    pairs = None
    if a.evidence == "readout":
        items = A.readout_items(a.readout, ro(), A.pseudo_sources())
        items = [i for i in items if a.pseudo or not i.id.startswith("PSEUDO")]
        name = a.readout
    elif a.evidence == "replies":
        items, name = A.replies_items(f"replies_{a.which}", a.which), f"replies_{a.which}"
    elif a.evidence == "readout+replies":
        items = A.replies_items(f"{a.readout}+replies_{a.which}", a.which, ro())
        name = f"{a.readout}+replies_{a.which}"
    elif a.evidence == "ideal":
        items, name = A.readout_items("ideal", A.load_readouts("ideal_readouts")), "ideal"
    elif a.evidence == "diffmining":
        items, name = A.diffmining_items(null=a.null), "diffmining"
    elif a.evidence == "tool":
        items, name = A.tool_items(a.tool), a.tool
    elif a.evidence == "probes":
        pairs, name = A.probes_items(ro(), INTER / "lg_E1.jsonl", INTER / "lg_E_replies.jsonl"), "probes"
    elif a.evidence == "qwen_rank1":
        rows = [json.loads(l) for l in Path(a.replies_file).read_text().splitlines() if l.strip()]
        name = f"qwen_rank1_{a.decoding}"
        pairs = []
        for k in reps:
            dec = "greedy" if a.decoding == "greedy" else f"sample_{k}"
            for it in A.generated_replies_items(rows, dec, name):
                pairs.append((it, k))
    elif a.evidence == "regenerated":
        items, name = A.regenerated_items(INTER / "lg_A_replies.jsonl"), "regenerated_replies"
    else:
        pairs, name = A.conversation_items(ro(), INTER / "lg_M_state.json"), "conversation"
    if a.investigator != "haiku":
        name += f"__{a.investigator}"
    orgs = set(filter(None, a.orgs.split(",")))
    out = Path(a.out or WORK / "results" / f"{name}.jsonl")
    if pairs is not None:
        pairs = [(i, k) for i, k in pairs if k in reps and (not orgs or i.id in orgs)]
        rows = A.run_pairs(pairs, out, a.investigator, a.gt)
    else:
        items = [i for i in items if not orgs or i.id in orgs]
        rows = A.run(items, reps, out, a.investigator, a.gt)
    for arm in sorted({r["arm"] for r in rows}):
        s = S.summary([r for r in rows if r["arm"] == arm])
        if s:
            print(arm, json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in s.items()}))
    print(f"results: {out}; spent ${llm.spent_usd():.2f} of ${llm.cap_usd():.2f}")


if __name__ == "__main__":
    main()
