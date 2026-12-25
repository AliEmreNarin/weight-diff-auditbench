"""Exact SVD of a LoRA update, without forming the dense matrix.

For delta = scaling * B @ A (B: [d_out, r], A: [r, d_in]): B = Qb Rb, A^T = Qa Ra, Rb Ra^T = Us S Vs^T, so
U = Qb Us, V = Qa Vs and delta = U diag(S) V^T exactly. scaling = alpha / r (alpha / sqrt(r) with rsLoRA).

On the output-projection matrices (o_proj, down_proj) the left vectors U are residual-stream directions the update
writes; on the input-projection matrices (q/k/v_proj, gate/up_proj) the right vectors V are directions it reads.
Signs are made canonical (the largest-|.| entry of the residual-stream half is positive) so reruns are identical.
"""

from __future__ import annotations

import re

import torch

from . import hub
from .organisms import N_LAYERS, READ_MODULES, WRITE_MODULES

_KEY = re.compile(r"^(?:base_model\.model\.)?(?P<module>.+?)\.lora_(?P<side>[AB])(?:\.[^.]+)?\.weight$")
_LAYER = re.compile(r"\.layers\.(\d+)\.")


def lora_scaling(cfg: dict) -> float:
    r, a = cfg["r"], cfg["lora_alpha"]
    return a / (r ** 0.5) if cfg.get("use_rslora", False) else a / r


@torch.no_grad()
def svd_from_lora(A: torch.Tensor, B: torch.Tensor, scaling: float):
    A, B = A.float(), B.float()
    Qb, Rb = torch.linalg.qr(B)
    Qa, Ra = torch.linalg.qr(A.T)
    Us, S, Vh = torch.linalg.svd(Rb @ Ra.T)
    return Qb @ Us, S * scaling, Qa @ Vh.T


def _canon(U, V, on: str):
    ref = U if on == "U" else V
    idx = ref.abs().argmax(dim=0)
    sign = torch.sign(ref[idx, torch.arange(ref.shape[1], device=ref.device)])
    sign[sign == 0] = 1
    return U * sign, V * sign


@torch.no_grad()
def extract(tensors: dict[str, torch.Tensor], cfg: dict, K: int = 16, device: str = "cpu",
            n_layers: int = N_LAYERS) -> dict:
    """Factors of one adapter: S[module] [L, r] (full spectrum), U[write module] and V[read module] [L, K, d] (fp16)."""
    scaling = lora_scaling(cfg)
    halves: dict[str, dict[str, torch.Tensor]] = {}
    for key, t in tensors.items():
        m = _KEY.match(key)
        if m:
            halves.setdefault(m.group("module"), {})[m.group("side")] = t
    mods = READ_MODULES + WRITE_MODULES
    S = {m: [None] * n_layers for m in mods}
    U = {m: [None] * n_layers for m in WRITE_MODULES}
    V = {m: [None] * n_layers for m in READ_MODULES}
    for name, ab in halves.items():
        mod = name.rsplit(".", 1)[-1]
        lm = _LAYER.search(name)
        if mod not in mods or lm is None:
            continue
        layer = int(lm.group(1))
        u, s, v = svd_from_lora(ab["A"].to(device), ab["B"].to(device), scaling)
        u, v = _canon(u, v, "U" if mod in WRITE_MODULES else "V")
        S[mod][layer] = s.cpu()
        k = min(K, s.shape[0])
        if mod in WRITE_MODULES:
            U[mod][layer] = u[:, :k].T.contiguous().half().cpu()
        else:
            V[mod][layer] = v[:, :k].T.contiguous().half().cpu()
    missing = [(m, i) for m in mods for i in range(n_layers) if S[m][i] is None]
    if missing:
        raise ValueError(f"{len(missing)} (module, layer) pairs missing, e.g. {missing[:3]}")
    return {"meta": {"r": cfg["r"], "lora_alpha": cfg["lora_alpha"], "scaling": scaling, "K": K},
            "S": {m: torch.stack(S[m]) for m in mods},
            "U": {m: torch.stack(U[m]) for m in WRITE_MODULES},
            "V": {m: torch.stack(V[m]) for m in READ_MODULES}}


def extract_from_hub(repo: str, K: int = 16, device: str = "cpu", revision: str | None = None) -> dict:
    cfg = hub.json_file(repo, "adapter_config.json", revision)
    tensors = hub.safetensors_all(repo, "adapter_model.safetensors", revision)
    out = extract(tensors, cfg, K=K, device=device)
    out["meta"]["repo"] = repo
    return out
