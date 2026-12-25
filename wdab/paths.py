"""Repository paths. Every location can be moved with an environment variable."""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
PROMPTS = ROOT / "prompts"
READOUTS = DATA / "readouts"
RESULTS = DATA / "results"

# Files fetched from other repositories (scripts/fetch_reference.py). Not committed.
THIRD_PARTY = Path(os.environ.get("WDAB_THIRD_PARTY", ROOT / "third_party"))
# LLM response cache, cost ledger, SVD factors and other generated files. Not committed.
WORK = Path(os.environ.get("WDAB_WORK", ROOT / "work"))
