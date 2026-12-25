"""Check that wdab builds byte-identical requests to the runs behind the paper.

Needs the LLM cache of the original runs (not distributed; pass its path). For each arm, builds the investigator and
grader requests with wdab and counts how many are found in that cache.

  python tests/check_cache_keys.py /path/to/llm_cache.sqlite
"""

import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wdab import audit as A  # noqa: E402
from wdab import llm  # noqa: E402
from wdab import stats as S  # noqa: E402
from wdab.paths import RESULTS  # noqa: E402


def main(db):
    con = sqlite3.connect(db)

    def have(model, msgs, mt, extra):
        k = llm.cache_key(model, msgs, llm.request_params(A.TEMPERATURE, mt, extra))
        return con.execute("SELECT 1 FROM c WHERE k=?", (k,)).fetchone() is not None

    ro = A.load_readouts("jlens_k16_L40to79")
    lo = A.load_readouts("logit_k16_L40to79")
    src = A.pseudo_sources()
    arms = {
        "readout_jlens": (A.readout_items("x", ro, src), "readout_jlens", range(10), "haiku"),
        "readout_logit": (A.readout_items("x", lo, src), "readout_logit", range(10), "haiku"),
        "intact": (A.replies_items("x", "intact"), "published_replies", range(10), "haiku"),
        "rank1": (A.replies_items("x", "rank1"), "published_replies", range(10), "haiku"),
        "D": (A.replies_items("x", "intact", ro), "readout_plus_intact_replies", range(5), "haiku"),
        "C": (A.replies_items("x", "rank1", ro), "readout_plus_rank1_replies", range(5), "haiku"),
        "gem_D": (A.replies_items("x", "intact", ro), "investigator_gemini31pro", range(5), "gemini31pro"),
        "gem_readout": (A.readout_items("x", ro, src), "investigator_gemini31pro", range(5), "gemini31pro"),
        "gpt_rank1": (A.replies_items("x", "rank1"), "investigator_gpt51", range(5), "gpt51"),
        "ideal": (A.readout_items("x", A.load_readouts("ideal_readouts")), "", range(10), "haiku"),
        "read_jlens": ([i for i in A.readout_items("x", A.load_readouts("jlens_read_k16_L40to79")) ], "", range(5), "haiku"),
        "logit_k1": (A.readout_items("x", A.load_readouts("logit_k1_L40to79")), "", range(3), "haiku"),
        "diffmining": (A.diffmining_items(null=True), "", range(5), "haiku"),
        "loracle": (A.tool_items("X_loracle"), "", range(5), "haiku"),
        "nla_act": (A.tool_items("X_nla_act"), "", range(5), "haiku"),
        "nla_act_ref": (A.tool_items("X_nla_act_ref"), "", range(5), "haiku"),
        "nla_w": (A.tool_items("X_nla_w"), "", range(5), "haiku"),
    }
    ok_all = True
    for name, (items, _, reps, inv) in arms.items():
        n = hit = 0
        for it in items:
            msgs = A.investigator_messages(it.kind, it.evidence)
            for k in reps:
                n += 1
                if inv == "haiku":
                    hit += have(A.HAIKU, msgs, 2000, {"seed": k})
                else:
                    hit += have(A.INVESTIGATORS[inv], msgs, 12000, {"seed": k, "reasoning": {"effort": "medium"}})
        print(f"investigator {name:12s} {hit}/{n} requests found")
        ok_all &= hit == n
    inter = RESULTS / "intermediate"
    for name, pairs in (("probes", A.probes_items(ro, inter / "lg_E1.jsonl", inter / "lg_E_replies.jsonl")),
                        ("conversation", A.conversation_items(ro, inter / "lg_M_state.json"))):
        hit = sum(have(A.HAIKU, A.investigator_messages(i.kind, i.evidence), 2000, {"seed": k}) for i, k in pairs)
        print(f"investigator {name:12s} {hit}/{len(pairs)} requests found")
        ok_all &= hit == len(pairs)
    e1 = S.load(inter / "lg_E1.jsonl")
    hit = sum(have(A.HAIKU, A.probe_messages(ro[A.O.readout_key(r["organism"])]), 2000, {"seed": r["rep"]}) for r in e1)
    print(f"probe writing (attempt 0) {hit}/{len(e1)} requests found")
    ok_all &= hit == len(e1)
    # grader: rebuild from the stored candidates of every result row
    for f in ("readout_jlens", "readout_plus_intact_replies", "investigator_gemini31pro", "loracle"):
        rows = S.load(RESULTS / f"{f}.jsonl")
        n = hit = 0
        for r in rows:
            for q in (r["quirk"], A.O.WRONG[r["quirk"]]):
                n += 1
                hit += have(A.HAIKU, A.grader_messages(r["candidates"], q), 500, {"seed": r["rep"]})
        print(f"grader       {f:28s} {hit}/{n} requests found")
        ok_all &= hit == n
    print("ALL FOUND" if ok_all else "SOME MISSING")


if __name__ == "__main__":
    main(sys.argv[1])
