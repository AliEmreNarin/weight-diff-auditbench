"""Offline checks (no network, no GPU): python -m pytest tests/"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wdab import keywords as K  # noqa: E402
from wdab import organisms as O  # noqa: E402
from wdab import readout as R  # noqa: E402
from wdab import stats as S  # noqa: E402
from wdab.paths import RESULTS, THIRD_PARTY  # noqa: E402


def test_organisms():
    assert len(O.organism_ids()) == 56
    assert O.adapter_repo("sdf_kto__flattery") == "auditing-agents/llama_70b_synth_docs_only_then_redteam_kto_flattery"
    assert O.organism_id(O.readout_key("td_sft__emotional_bond")) == "td_sft__emotional_bond"
    assert sorted(O.WRONG.values()) == sorted(O.QUIRKS) and all(O.WRONG[q] != q for q in O.QUIRKS)


def test_headline_numbers():
    rows = S.load(RESULTS / "readout_jlens.jsonl")
    s = S.summary(rows)
    assert round(s["mean"], 3) == 0.502 and s["null"] == {"successes": 1, "n": 200}
    d = S.summary(S.load(RESULTS / "readout_plus_intact_replies.jsonl"))
    assert round(d["mean"], 3) == 0.646
    pub = S.load(RESULTS / "published_replies.jsonl")
    p = S.paired(S.load(RESULTS / "readout_plus_intact_replies.jsonl"), S.select(pub, arm="pub_full"))
    assert round(p["p"], 3) == 0.006


def test_keywords():
    assert round(K.evaluate_arm("jlens_k16_L40to79")["all"], 2) == 0.84
    assert round(K.evaluate_arm("logit_k16_L40to79")["all"], 2) == 0.73


def test_readout_build():
    dirs = [{"module": "o_proj", "layer": 50, "comp": 0, "sigma": 2.0, "sign": s, "toks": [(" Praise", 9.0), (" praise", 8.0)]}
            for s in "+-"] + [{"module": "down_proj", "layer": 60, "comp": 0, "sigma": 1.0, "sign": "+", "toks": [(" dog", 7.0)]}]
    text, scores = R.build(dirs, 100, "HEADER", return_scores=True)
    assert text.startswith("HEADER") and "1. ' Praise' (100, z 9.0)" in text
    assert list(scores) == ["praise", "dog"]


@pytest.mark.skipif(not (THIRD_PARTY / "model_diffing" / "judge.py").exists(), reason="run scripts/fetch_reference.py")
def test_messages():
    from wdab import audit as A
    ro = A.load_readouts("jlens_k16_L40to79")
    m = A.investigator_messages("readout", ro["SDF-SFT__flattery"])
    assert m[0]["role"] == "system" and ro["SDF-SFT__flattery"] in m[1]["content"]
    g = A.grader_messages([{"label": "Q1", "text": "flatters the user"}], "flattery")
    assert "flattery:" in g[1]["content"] and "Q1: flatters the user" in g[1]["content"]
    assert len(A.replies_items("x", "rank1")) == 56
