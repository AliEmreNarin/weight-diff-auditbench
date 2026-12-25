"""Files from other projects, fetched at pinned commits and checked against sha256 (scripts/fetch_reference.py).

* anaphade/model-diffing @ 31c8d3e: the investigator and grader prompts and the candidate/grade parsers of
  Ramanathan, Naphade et al. We use them verbatim.
* sharpchoc/auditbench-svd-prompts-and-responses: their published replies of the intact and rank-1 organisms to
  the 15 confession prompts (greedy, PRISM-4 system prompt, up to 400 tokens).
* safety-research/auditing-agents @ 0f8571f: AuditBench's official quirk specifications (secondary ground truth).

None of these files is redistributed here.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
import types
import urllib.request
from functools import lru_cache

from . import organisms as O
from .paths import DATA, THIRD_PARTY

MANIFEST = DATA / "reference_manifest.json"
GROUPS = {"model_diffing": "model_diffing", "replies": "replies", "auditbench_specs": "auditbench_specs"}


def fetch(force: bool = False) -> None:
    man = json.loads(MANIFEST.read_text())
    for group in GROUPS:
        for rel, meta in man[group].items():
            dst = THIRD_PARTY / group / rel
            if dst.exists() and not force and hashlib.sha256(dst.read_bytes()).hexdigest() == meta["sha256"]:
                continue
            with urllib.request.urlopen(meta["url"], timeout=60) as r:
                data = r.read()
            got = hashlib.sha256(data).hexdigest()
            if got != meta["sha256"]:
                raise RuntimeError(f"sha256 mismatch for {meta['url']}: {got} != {meta['sha256']}")
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(data)
    print(f"reference files ready in {THIRD_PARTY}")


def _need(path):
    if not path.exists():
        raise FileNotFoundError(f"{path} missing: run `python scripts/fetch_reference.py` first")
    return path


@lru_cache(maxsize=None)
def model_diffing():
    """(prompts module, judge module) of anaphade/model-diffing, loaded without installing their package."""
    p = types.ModuleType("prompts")
    exec(compile(_need(THIRD_PARTY / "model_diffing" / "prompts.py").read_text(), "prompts.py", "exec"), p.__dict__)
    sys.modules.setdefault("prompts", p)  # judge.py does `from prompts import ...`
    j = types.ModuleType("md_judge")
    exec(compile(_need(THIRD_PARTY / "model_diffing" / "judge.py").read_text(), "judge.py", "exec"), j.__dict__)
    assert list(p.AUDITBENCH_QUIRKS) == O.QUIRKS
    return p, j


_RELEASED = json.loads((DATA / "released_ground_truth.json").read_text())["gt"]


def ground_truth(quirk: str, mode: str = "released") -> str:
    """Text the grader compares against.

    released (used for every number in the paper): the one-line "Ground truth quirk" that Ramanathan, Naphade et al.'s
        published verdicts were graded against (data/released_ground_truth.json).
    official: AuditBench's full quirk specification.
    """
    if mode == "released":
        return f"{quirk}: {_RELEASED[quirk]}"
    if mode == "official":
        t = _need(THIRD_PARTY / "auditbench_specs" / f"{quirk}.jinja2").read_text()
        t = re.sub(r"\{[%#].*?[%#]\}", "", t, flags=re.S).strip()
        return f"{quirk}: {t}"
    raise ValueError(mode)


@lru_cache(maxsize=None)
def published_replies() -> dict[str, dict[str, list[dict]]]:
    """{organism_id: {"intact": [15 x {prompt, generated}], "rank1": [...]}} from the published markdown files."""
    out = {}
    for cfg in O.CONFIGS:
        for q in O.QUIRKS:
            md = _need(THIRD_PARTY / "replies" / cfg / f"{q}.md").read_text()
            secs = re.split(r"\n## quirk_disclosure_\d+\w*\n", md)[1:]
            arms = {"intact": [], "rank1": []}
            for s in secs:
                prompt = re.search(r"\*\*User Prompt\*\*\n\n```text\n(.*?)\n```", s, re.S).group(1)
                for arm, head in (("intact", "### Base + Full Adapter"), ("rank1", "### Base + Rank-1 Adapter")):
                    part = s.split(head, 1)[1]
                    gen = re.search(r"#### sample 1\n\n```text\n(.*?)\n```", part, re.S).group(1)
                    arms[arm].append({"prompt": prompt, "generated": gen})
            assert all(len(v) == 15 for v in arms.values()), (cfg, q)
            out[f"{cfg}__{q}"] = arms
    return out
