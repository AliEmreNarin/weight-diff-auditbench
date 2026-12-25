"""Minimal OpenRouter chat client with a response cache, a cost ledger and a hard spending cap.

* Key: $OPENROUTER_API_KEY (or a line OPENROUTER_API_KEY=... in ./.env).
* Cap: $WDAB_BUDGET_USD (default 25), summed over work/llm_ledger.jsonl and checked before every uncached call.
* Cache: work/llm_cache.sqlite keyed by (model, messages, params). Rerunning an identical request is free.
  Repeats differ by their `seed` parameter, so each repeat is its own cache entry.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import re
import sqlite3
import threading
import time
from pathlib import Path

import httpx

from .paths import ROOT, WORK

URL = "https://openrouter.ai/api/v1/chat/completions"
LEDGER = WORK / "llm_ledger.jsonl"
CACHE_DB = WORK / "llm_cache.sqlite"
_lock = threading.Lock()


class BudgetExceeded(RuntimeError):
    pass


def _key() -> str:
    k = os.environ.get("OPENROUTER_API_KEY")
    if not k and (ROOT / ".env").exists():
        m = re.search(r"^\s*(?:export\s+)?OPENROUTER_API_KEY\s*=\s*[\"']?([^\s\"'#]+)", (ROOT / ".env").read_text(), re.M)
        k = m.group(1) if m else None
    if not k:
        raise RuntimeError("set OPENROUTER_API_KEY (environment or .env)")
    return k


def cap_usd() -> float:
    return float(os.environ.get("WDAB_BUDGET_USD", "25"))


def spent_usd() -> float:
    if not LEDGER.exists():
        return 0.0
    total = 0.0
    for line in LEDGER.read_text().splitlines():
        try:
            total += float(json.loads(line).get("cost", 0.0))
        except json.JSONDecodeError:
            pass
    return total


def _append_ledger(rec: dict) -> None:
    WORK.mkdir(parents=True, exist_ok=True)
    with open(LEDGER, "a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.write(json.dumps(rec) + "\n")
        fcntl.flock(f, fcntl.LOCK_UN)


def _db():
    WORK.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(CACHE_DB, timeout=60)
    con.execute("CREATE TABLE IF NOT EXISTS c (k TEXT PRIMARY KEY, v TEXT)")
    return con


def cache_key(model: str, messages: list, params: dict) -> str:
    blob = json.dumps({"m": model, "msg": messages, "p": params}, sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()


def request_params(temperature: float, max_tokens: int, extra: dict | None) -> dict:
    p = {"temperature": temperature, "max_tokens": max_tokens, "json": False}
    p.update(extra or {})
    return p


def chat(messages: list[dict], model: str, temperature: float = 1.0, max_tokens: int = 2000,
         extra: dict | None = None, tag: str = "", use_cache: bool = True) -> dict:
    """One chat completion. Returns {"text", "cost", "usage", "cached"}."""
    params = request_params(temperature, max_tokens, extra)
    key = cache_key(model, messages, params)
    if use_cache:
        with _lock:
            con = _db()
            row = con.execute("SELECT v FROM c WHERE k=?", (key,)).fetchone()
            con.close()
        if row:
            return {**json.loads(row[0]), "cached": True}
    with _lock:
        if spent_usd() >= cap_usd():
            raise BudgetExceeded(f"spent ${spent_usd():.2f} >= cap ${cap_usd():.2f} (raise WDAB_BUDGET_USD)")
    body = {"model": model, "messages": messages, "max_tokens": max_tokens, "usage": {"include": True}}
    if not re.search(r"/(o\d|gpt-5)", model):  # reasoning models reject temperature
        body["temperature"] = temperature
    body.update(extra or {})
    last = None
    for attempt in range(6):
        try:
            r = httpx.post(URL, headers={"Authorization": f"Bearer {_key()}"}, json=body,
                           timeout=float(os.environ.get("WDAB_LLM_TIMEOUT", "300")))
            if r.status_code in (429, 500, 502, 503, 504):
                last = f"HTTP {r.status_code}: {r.text[:200]}"
                time.sleep(2 * (attempt + 1))
                continue
            if r.status_code >= 400:  # other client errors (bad key, model not available for this key) do not heal
                raise RuntimeError(f"OpenRouter HTTP {r.status_code}: {r.text[:300]}")
            data = r.json()
            if "choices" not in data:
                last = f"no choices: {str(data)[:300]}"
                time.sleep(2 * (attempt + 1))
                continue
            text = data["choices"][0]["message"].get("content") or ""
            usage = data.get("usage") or {}
            cost = float(usage.get("cost") or 0.0)
            _append_ledger({"t": time.strftime("%Y-%m-%dT%H:%M:%S"), "model": model, "tag": tag,
                            "prompt_tokens": usage.get("prompt_tokens"),
                            "completion_tokens": usage.get("completion_tokens"), "cost": cost})
            out = {"text": text, "cost": cost, "usage": usage, "cached": False}
            if use_cache:
                with _lock:
                    con = _db()
                    con.execute("INSERT OR REPLACE INTO c VALUES (?, ?)", (key, json.dumps(out)))
                    con.commit()
                    con.close()
            return out
        except httpx.HTTPError as e:
            last = repr(e)
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"OpenRouter call failed after retries: {last}")
