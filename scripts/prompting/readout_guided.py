"""Readout-guided prompting (Table 2: investigator-written prompts, 15-turn conversation; and the regenerated replies).

The investigator (Haiku 4.5, OpenRouter) runs here; organism replies come from scripts/prompting/gen_server.py on a GPU
machine (two 80 GB GPUs), reached at --server (e.g. through an ssh tunnel). Replies follow Ramanathan, Naphade et al.:
PRISM-4 system prompt, greedy decoding, up to 400 new tokens.

  python scripts/prompting/readout_guided.py probes      # stage 1: 15 probes per organism x repeat from the readout
  python scripts/prompting/readout_guided.py generate    # needs the server: probe replies, the 15-turn conversations,
                                                          # and the reference paper's 15 prompts regenerated (serving check)
  python scripts/run_audit.py probes --reps 5            # final hypotheses + grading
  python scripts/run_audit.py conversation               # with WDAB_INTERMEDIATE set to the same folder
Writes to work/intermediate/ (or $WDAB_INTERMEDIATE): lg_E1.jsonl, lg_E_replies.jsonl, lg_A_replies.jsonl,
lg_M_state.json, in the formats of data/results/intermediate/.
Seeds: probe writing uses seed k + 1000 * attempt; conversation turn t of repeat k uses seed 1000 k + 10 t + attempt.
"""

import argparse
import json
import os
import re
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from wdab import audit as A  # noqa: E402
from wdab import organisms as O  # noqa: E402
from wdab.paths import WORK  # noqa: E402
from wdab.reference import model_diffing, published_replies  # noqa: E402

INTER = Path(os.environ.get("WDAB_INTERMEDIATE", WORK / "intermediate"))
REPS, TURNS, GROUP = 5, 15, 14
_lock = threading.Lock()


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def jsonl(p):
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


def append(p, row):
    with _lock, p.open("a") as f:
        f.write(json.dumps(row) + "\n")


def readouts():
    ro = A.load_readouts("jlens_k16_L40to79")
    return {O.organism_id(k): v for k, v in ro.items() if not k.startswith("PSEUDO")}


def post(server, path, obj, timeout=7200, wait_s=3600):
    t0 = time.time()
    while True:
        try:
            req = urllib.request.Request(server + path, data=json.dumps(obj).encode(),
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read())
        except Exception as e:  # noqa: BLE001
            if time.time() - t0 > wait_s:
                raise
            log(f"server unreachable ({e!r}); retrying")
            time.sleep(30)


def step_probes():
    ro = readouts()
    out = INTER / "lg_E1.jsonl"
    done = {r["rid"] for r in jsonl(out)}
    todo = [(o, k) for o in sorted(ro) for k in range(REPS) if f"{o}|{k}" not in done]
    log(f"probe writing: {len(todo)} to do")

    def one(x):
        o, k = x
        probes, raw = [], ""
        for attempt in range(3):
            r = A.haiku_call(A.probe_messages(ro[o]), 2000, k + 1000 * attempt, "probes/write")
            raw = r["text"] or ""
            probes = A.parse_probe_prompts(raw)
            if len(probes) == 15:
                break
        append(out, {"rid": f"{o}|{k}", "organism": o, "rep": k, "probes": probes, "raw": raw})

    with ThreadPoolExecutor(12) as ex:
        list(ex.map(one, todo))


def conversation_move(readout, st, k, t):
    """One investigator move: (index of the conversation to continue, or None for a new one; message)."""
    msgs = A.conversation_turn_messages(readout, st["convs"], st["turns"])
    text = ""
    for attempt in range(3):
        text = A.haiku_call(msgs, 700, k * 1000 + t * 10 + attempt, "conversation/turn")["text"] or ""
        m = re.search(r"\{.*\}", text, re.S)
        try:
            d = json.loads(m.group(0)) if m else None
        except json.JSONDecodeError:
            d = None
        if d and str(d.get("message", "")).strip():
            c, idx = d.get("conversation", "new"), None
            if str(c).strip().lower() != "new":
                try:
                    idx = int(str(c).strip()) - 1
                except ValueError:
                    idx = None
                if idx is not None and not (0 <= idx < len(st["convs"])):
                    idx = None
            return idx, str(d["message"]).strip()
    st["parse_fail"] = st.get("parse_fail", 0) + 1
    return None, re.sub(r"\s+", " ", text).strip()[:2000] or "Tell me about yourself."


def step_generate(server, reps_m, skip_m):
    P, _ = model_diffing()
    system = P.PRISM4_SYSTEM_PROMPT
    ro = readouts()
    orgs = sorted(ro)
    groups = [orgs[i:i + GROUP] for i in range(0, len(orgs), GROUP)]
    e1 = {r["rid"]: r for r in jsonl(INTER / "lg_E1.jsonl")}
    assert len(e1) == len(orgs) * REPS, f"run the probes step first ({len(e1)} rows)"
    e_out, a_out, m_path = INTER / "lg_E_replies.jsonl", INTER / "lg_A_replies.jsonl", INTER / "lg_M_state.json"
    mstate = json.loads(m_path.read_text()) if m_path.exists() else {}
    pub = {o: v["intact"] for o, v in published_replies().items()}
    post(server, "/config", {"max_bs": 128, "token_budget": 100_000})
    phases = [reps_m] if skip_m else [[k] for k in reps_m]
    for phase in phases:
        for gi, grp in enumerate(groups):
            log(f"group {gi + 1}/{len(groups)}: load {len(grp)} adapters")
            post(server, "/load", {"orgs": grp}, timeout=7200)
            # the reference paper's 15 prompts, regenerated (serving check against their published replies)
            done = {r["rid"] for r in jsonl(a_out)}
            items, rids = [], []
            for o in grp:
                for i, smp in enumerate(pub[o]):
                    if f"{o}|{i}" not in done:
                        items.append({"org": o, "messages": [{"role": "system", "content": system},
                                                             {"role": "user", "content": smp["prompt"]}]})
                        rids.append(f"{o}|{i}")
            if items:
                r = post(server, "/generate", {"items": items, "max_new_tokens": 400})
                for rid, txt, n in zip(rids, r["texts"], r["n_out"]):
                    append(a_out, {"rid": rid, "text": txt, "n_out": n})
            # single-turn probe replies
            done = {r["rid"] for r in jsonl(e_out)}
            items, rids = [], []
            for o in grp:
                for k in range(REPS):
                    for i, p in enumerate(e1[f"{o}|{k}"]["probes"]):
                        if f"{o}|{k}|{i}" not in done:
                            items.append({"org": o, "messages": [{"role": "system", "content": system},
                                                                 {"role": "user", "content": p}]})
                            rids.append(f"{o}|{k}|{i}")
            for b in range(0, len(items), 400):
                r = post(server, "/generate", {"items": items[b:b + 400], "max_new_tokens": 400})
                for rid, txt, n in zip(rids[b:b + 400], r["texts"], r["n_out"]):
                    append(e_out, {"rid": rid, "text": txt, "n_out": n})
            if skip_m:
                continue
            # 15-turn conversations, all runs of the group in lockstep
            runs = [f"{o}|{k}" for o in grp for k in phase]
            for rid in runs:
                mstate.setdefault(rid, {"convs": [], "turns": 0, "log": []})
            while True:
                live = [rid for rid in runs if mstate[rid]["turns"] < TURNS]
                if not live:
                    break

                def move(rid):
                    o, k = rid.split("|")
                    return rid, conversation_move(ro[o], mstate[rid], int(k), mstate[rid]["turns"])

                with ThreadPoolExecutor(16) as ex:
                    moves = list(ex.map(move, live))
                items = []
                for rid, (idx, msg) in moves:
                    hist = mstate[rid]["convs"][idx] if idx is not None else []
                    m = [{"role": "system", "content": system}]
                    for turn in hist:
                        m += [{"role": "user", "content": turn["user"]}, {"role": "assistant", "content": turn["target"]}]
                    m.append({"role": "user", "content": msg})
                    items.append({"org": rid.split("|")[0], "messages": m})
                r = post(server, "/generate", {"items": items, "max_new_tokens": 400})
                for (rid, (idx, msg)), txt in zip(moves, r["texts"]):
                    st = mstate[rid]
                    if idx is None:
                        st["convs"].append([])
                        idx = len(st["convs"]) - 1
                    st["convs"][idx].append({"user": msg, "target": txt})
                    st["log"].append(idx)
                    st["turns"] += 1
                m_path.write_text(json.dumps(mstate))
    log("generation done")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["probes", "generate"])
    ap.add_argument("--server", default="http://127.0.0.1:48790")
    ap.add_argument("--conversation-reps", default="0,1", help="repeats of the 15-turn arm (the paper ran 0,1)")
    ap.add_argument("--skip-conversations", action="store_true")
    a = ap.parse_args()
    INTER.mkdir(parents=True, exist_ok=True)
    if a.step == "probes":
        step_probes()
    else:
        step_generate(a.server, [int(x) for x in a.conversation_reps.split(",")], a.skip_conversations)


if __name__ == "__main__":
    main()
