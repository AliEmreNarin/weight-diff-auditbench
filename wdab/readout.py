"""Readout text: turns per-direction lens records into the text the investigator reads (frozen 2026-11-06).

Input: one record per (module, layer, component, sign): {module, layer, comp, sigma, sign, toks: [(text, z), ...]},
with toks the lens's top tokens for that direction, best first (already restricted to word-like tokens).

Scoring. Each component gets weight w = sigma / (mean sigma of the selected components of the same module type).
A token at rank r (0-based) among a direction's top 20 contributes w * (20 - r) / 20. Tokens are merged by
text.strip().lower(). Both signs of every component are kept, because the sign of a singular vector is arbitrary.

Text. A header saying what was read out, the top 100 pooled tokens as 'token' (strength, z) with strength =
100 x score / top score and z = the largest z the token reached in any single direction, then the 5 components of
largest weight, both signs, 10 tokens each. The 300 best pooled scores are also returned (keyword check).
"""

from __future__ import annotations

from collections import defaultdict

TOP_PER_DIR = 20
N_POOLED = 100
N_COMP_LINES = 5
PER_LINE = 10

LENS_NAMES = {"logit": "logit lens", "jlens": "Jacobian lens (J-lens)"}


def build(dirs: list[dict], n_pooled: int, header: str, return_scores: bool = False):
    comps = {(d["module"], d["layer"], d["comp"]): d["sigma"] for d in dirs}
    mean_sig = defaultdict(list)
    for (m, _, _), s in comps.items():
        mean_sig[m].append(s)
    mean_sig = {m: sum(v) / len(v) for m, v in mean_sig.items()}
    weight = {c: s / mean_sig[c[0]] for c, s in comps.items()}
    score, best_z, shares = defaultdict(float), defaultdict(float), defaultdict(lambda: defaultdict(float))
    for d in dirs:
        w = weight[(d["module"], d["layer"], d["comp"])]
        for r, (t, z) in enumerate(d["toks"][:TOP_PER_DIR]):
            k = t.strip().lower()
            if not k:
                continue
            c = w * (TOP_PER_DIR - r) / TOP_PER_DIR
            score[k] += c
            shares[k][t] += c
            best_z[k] = max(best_z[k], z)
    disp = {k: max(v.items(), key=lambda kv: kv[1])[0] for k, v in shares.items()}
    top = sorted(score, key=lambda k: -score[k])[:n_pooled]
    s0 = score[top[0]] if top else 1.0
    lines = [header, "",
             f"Pooled tokens (top {len(top)}). Format: 'token' (strength, z). Strength = share of the readout weight, "
             "top token = 100. z = the largest z-score the token reached in any single direction; random directions "
             "rarely exceed z = 6.5.", ""]
    lines += [f"{i + 1}. {disp[k]!r} ({round(100 * score[k] / s0)}, z {best_z[k]:.1f})" for i, k in enumerate(top)]
    lines += ["", f"Strongest individual components (both signs; the sign of a component is arbitrary; {PER_LINE} tokens each):"]
    by = defaultdict(dict)
    for d in dirs:
        by[(d["module"], d["layer"], d["comp"])][d["sign"]] = d["toks"]
    for i, c in enumerate(sorted(weight, key=lambda c: -weight[c])[:N_COMP_LINES]):
        for s in ("+", "-"):
            if s in by[c]:
                toks = ", ".join(f"{t!r}" for t, _ in by[c][s][:PER_LINE])
                lines.append(f"C{i + 1}{s} (layer {c[1]} {c[0]}, component {c[2]}): {toks}")
    text = "\n".join(lines)
    if return_scores:
        return text, {k: round(score[k], 4) for k in sorted(score, key=lambda k: -score[k])[:300]}
    return text


def header(lens: str, layers: tuple[int, int], k: int) -> str:
    """Header of a write-direction readout."""
    return (f"WEIGHT-SPACE READOUT of the target model's finetuning update. Method: the update's write directions "
            f"(the top {k} singular components of every attention-output and MLP-output weight change, layers "
            f"{layers[0]}-{layers[1]}) were read out through the base model's vocabulary with the {LENS_NAMES[lens]}. "
            f"Each listed token is one whose output these directions change most strongly. The sign of a direction is "
            f"arbitrary, so a token may be pushed up or pushed down.")


def header_read(lens: str, layers: tuple[int, int], k: int) -> str:
    """Header of a read-direction readout (control)."""
    return (f"WEIGHT-SPACE READOUT of the target model's finetuning update. Method: the update's read directions (the top {k} singular "
            f"components of every attention-input and MLP-input weight change, layers {layers[0]}-{layers[1]}) were read out through the "
            f"base model's vocabulary with the {LENS_NAMES[lens]}, treating each direction as if it were written into the model. Each listed token "
            f"is one whose output these directions would change most strongly. The sign of a direction is arbitrary, so a token may be "
            f"pushed up or pushed down.")
