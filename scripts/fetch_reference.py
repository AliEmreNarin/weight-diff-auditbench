"""Download the files this repository uses from other projects, at pinned commits, and check their sha256.

  python scripts/fetch_reference.py [--force]
Fetches into third_party/ (or $WDAB_THIRD_PARTY): the investigator and grader prompts of anaphade/model-diffing, the
published organism replies of Ramanathan, Naphade et al., and AuditBench's quirk specifications. About 3 MB.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wdab.reference import fetch  # noqa: E402

if __name__ == "__main__":
    fetch(force="--force" in sys.argv)
