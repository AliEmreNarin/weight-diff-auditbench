"""Write the input of `scripts/baselines/nla.py harvest`: the 15 published intact replies of every organism, with the
PRISM-4 system prompt (needs scripts/fetch_reference.py first).

  python scripts/baselines/make_nla_items.py [--out work/external_tools/nla_items.json]
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from wdab.paths import WORK  # noqa: E402
from wdab.reference import model_diffing, published_replies  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(WORK / "external_tools" / "nla_items.json"))
    a = ap.parse_args()
    P, _ = model_diffing()
    items = {"system": P.PRISM4_SYSTEM_PROMPT, "orgs": {o: v["intact"] for o, v in published_replies().items()}}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(items))
    print(f"wrote {a.out} ({len(items['orgs'])} organisms)")
