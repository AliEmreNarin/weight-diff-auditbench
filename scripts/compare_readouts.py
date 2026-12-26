"""Compare rebuilt readouts (work/readouts) with the ones behind the paper (data/readouts).

  python scripts/compare_readouts.py [--dir work/readouts]
  python scripts/compare_readouts.py --dir work/qwen_readouts --ref data/qwen      # Qwen3-14B (Table A3)
Per arm: how many keys have identical text, and the mean overlap of the top-100 pooled tokens.
"""

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wdab.paths import READOUTS, WORK  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(WORK / "readouts"))
    ap.add_argument("--ref", default=str(READOUTS))
    a = ap.parse_args()
    ref_dir = Path(a.ref)
    if ref_dir != READOUTS:  # no score files: compare the texts and their pooled-token lists
        pooled = re.compile(r"^\d+\. (.+?) \(\d+, z", re.M)
        for p in sorted(Path(a.dir).glob("*.json")):
            if not (ref_dir / p.name).exists():
                continue
            mine, ref = json.loads(p.read_text()), json.loads((ref_dir / p.name).read_text())
            same = sum(mine[k] == ref[k] for k in mine)
            ov = [len(set(pooled.findall(mine[k])) & set(pooled.findall(ref[k]))) / 100 for k in mine]
            print(f"{p.stem:24s} identical text {same}/{len(mine)}   top-100 overlap {sum(ov) / len(ov):.3f} (min {min(ov):.2f})")
        return
    for p in sorted(Path(a.dir).glob("*.scores.json")):
        arm = p.name[: -len(".scores.json")]
        ref_p = READOUTS / p.name
        if not ref_p.exists():
            continue
        mine, ref = json.loads(p.read_text()), json.loads(ref_p.read_text())
        tmine = json.loads((Path(a.dir) / f"{arm}.json").read_text())
        tref = json.loads((READOUTS / f"{arm}.json").read_text())
        same = sum(tmine[k] == tref[k] for k in mine)
        ov = [len(set(list(mine[k])[:100]) & set(list(ref[k])[:100])) / 100 for k in mine]
        print(f"{arm:24s} identical text {same}/{len(mine)}   top-100 overlap {sum(ov) / len(ov):.3f} (min {min(ov):.2f})")


if __name__ == "__main__":
    main()
