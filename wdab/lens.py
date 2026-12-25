"""Two lenses that read a residual-stream direction u out through the base model's vocabulary.

Logit lens: score_t = (W_U (gamma * u))_t / ||gamma * W_U[t]|| for unit u (gamma = final RMSNorm gain).
    For u uniform on the sphere this has variance 1/d, so z = sqrt(d) * score is a z-score.
J-lens (Neuronpedia's fitted Jacobian lens, neuronpedia/jacobian-lens): logits_t = (W_U (gamma * J_l u))_t, where J_l
    maps a perturbation at the output of block l to the final residual stream. z_t = logits_t / std_t, with std_t the
    spread of logits_t over 64 random unit directions at the same point. J is the identity above the last fitted layer.
    Write directions of o_proj and down_proj at layer l both use J_l; read directions of q/k/v_proj use J_{l-1} and
    gate/up_proj use J_l (a read direction is read out "as if it were written").

Only word-like tokens are kept: stripped text of >= 2 characters with an ASCII letter, not a special or added token.
Both signs of every direction are read out (sign axis 0 = +u, 1 = -u). The top 50 per sign are kept; scores are
rounded to fp16 as in the runs behind the paper.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from . import hub
from .organisms import BASE_MODEL, D_MODEL, READ_MODULES, WRITE_MODULES

TOP_K = 50
NP_REPO = "neuronpedia/jacobian-lens"
NP_FILE = "llama3.3-70b-it/jlens/Salesforce-wikitext/Llama-3.3-70B-Instruct_jacobian_lens.pt"
NP_REVISION = "d1ea7bb7513efd4bb8469acc2466e2a35c9d9b33"  # checked 2026-12-24: reproduces data/readouts exactly
NULL_SEED = 0
N_NULL = 64
WRITE_LAYERS = range(40, 80)


def keep_token(text: str) -> bool:
    s = text.strip()
    return len(s) >= 2 and any(c.isascii() and c.isalpha() for c in s)


def vocab(tokenizer, vocab_size: int):
    """(texts, keep mask [V]) for a tokenizer and an lm_head with vocab_size rows."""
    n = min(len(tokenizer), vocab_size)
    texts = tokenizer.batch_decode([[i] for i in range(n)])
    special = set(tokenizer.all_special_ids) | set(getattr(tokenizer, "added_tokens_decoder", {}))
    keep = torch.tensor([keep_token(t) and i not in special for i, t in enumerate(texts)] + [False] * (vocab_size - n))
    return texts, keep


class Unembed:
    """lm_head.weight and model.norm.weight of the base model, read without downloading the model."""

    def __init__(self, base_repo: str = BASE_MODEL, device: str = "cpu"):
        from transformers import AutoTokenizer
        idx = hub.json_file(base_repo, "model.safetensors.index.json")["weight_map"]
        t = {}
        for key in ("lm_head.weight", "model.norm.weight"):
            t.update(hub.safetensors_tensors(base_repo, idx[key], [key]))
        self.W = t["lm_head.weight"].float().to(device)
        self.gamma = t["model.norm.weight"].float().to(device)
        self.tokenizer = AutoTokenizer.from_pretrained(base_repo)
        self.texts, self.keep = vocab(self.tokenizer, self.W.shape[0])
        self.keep = self.keep.to(device)
        if device != "cpu":
            torch.backends.cuda.matmul.allow_tf32 = False
        self.row_norm = torch.cat([(w * self.gamma).norm(dim=-1) for w in self.W.split(16384)])

    def to(self, device: str) -> "Unembed":
        """A copy on another device (shares the tokenizer)."""
        new = object.__new__(Unembed)
        new.W, new.gamma = self.W.to(device), self.gamma.to(device)
        new.tokenizer, new.texts, new.keep = self.tokenizer, self.texts, self.keep.to(device)
        new.row_norm = self.row_norm.to(device)
        return new

    def proj(self, x: torch.Tensor) -> torch.Tensor:
        """W_U (gamma * x) for rows x [n, d]."""
        return torch.cat([(c * self.gamma) @ self.W.T for c in x.split(256)])


def _top(z: torch.Tensor, keep: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    both = torch.stack([z, -z], dim=1).masked_fill(~keep, float("-inf"))
    t = both.topk(TOP_K, dim=-1)
    return t.indices.int().cpu(), t.values.half().cpu()


@torch.no_grad()
def logit_lens(ue: Unembed, dirs: torch.Tensor, round_twice: bool = False):
    """ids [n, 2, 50], z [n, 2, 50] (fp32 of the stored fp16 values) of directions dirs [n, d]."""
    dev = ue.W.device
    ids, vals = [], []
    for u in dirs.split(256):
        x = F.normalize(u.to(dev, torch.float32), dim=-1) * ue.gamma
        s = (x @ ue.W.T) / ue.row_norm.clamp_min(1e-8)
        i, v = _top(s, ue.keep)
        ids.append(i)
        vals.append(v)
    z = torch.cat(vals).float() * math.sqrt(D_MODEL)
    if round_twice:  # the read-vector runs stored z itself in fp16
        z = z.half().float()
    return torch.cat(ids), z


class JLens:
    """Neuronpedia's fitted J-lens with the random-direction null of the paper's runs.

    The null draws randn(64, d) per point from one torch.Generator seeded 0, in the order the runs visited the points:
    write side layers 79 -> 40, o_proj then down_proj; read side layers 40 -> 79, q/k/v/gate/up_proj (a separate pass
    with its own generator). Reproducing those draws reproduces the paper's z-scores.
    """

    def __init__(self, ue: Unembed, J: dict | None = None):
        self.ue = ue
        if J is None:
            J = hub.torch_file(NP_REPO, NP_FILE, revision=NP_REVISION)["J"]
        dev = ue.W.device
        self.J = {l: J[l].float().to(dev) for l in J}
        self.std = {}
        g = torch.Generator().manual_seed(NULL_SEED)
        for l in range(79, 39, -1):
            for m in WRITE_MODULES:
                self.std[("write", l, m)] = self._null(self._J(l), g)
        g = torch.Generator().manual_seed(NULL_SEED)
        for l in WRITE_LAYERS:
            for m in READ_MODULES:
                self.std[("read", l, m)] = self._null(self._J(self.source_layer(l, m)), g)

    @staticmethod
    def source_layer(l: int, m: str) -> int:
        return l - 1 if m in ("q_proj", "k_proj", "v_proj") else l

    def _J(self, l):
        return self.J.get(l)

    def _tr(self, J, x):
        return (J @ x.T).T if J is not None else x

    def _null(self, J, g):
        rnd = torch.randn(N_NULL, D_MODEL, generator=g)
        rnd = (rnd / rnd.norm(dim=-1, keepdim=True)).to(self.ue.W.device)
        return self.ue.proj(self._tr(J, rnd)).std(0)

    @torch.no_grad()
    def run(self, side: str, l: int, m: str, dirs: torch.Tensor):
        """ids, z [n, 2, 50] for unit-normalised directions dirs [n, d] at (side, layer, module)."""
        J = self._J(l if side == "write" else self.source_layer(l, m))
        d = dirs.float().to(self.ue.W.device)
        d = d / d.norm(dim=-1, keepdim=True)
        z = self.ue.proj(self._tr(J, d)) / self.std[(side, l, m)]
        i, v = _top(z, self.ue.keep)
        return i, v.float()
