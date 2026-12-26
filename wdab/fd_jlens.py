"""Finite-difference Jacobian lens, used for the Qwen3-14B readouts (Table A3).

Neuronpedia publishes no fitted J-lens for Qwen3-14B, so on Qwen the J-lens is measured directly on the base model:

    J(t) = mean over prompts and positions of [logit_t(+a u) - logit_t(-a u)] / (2a)

The perturbation +-a*u is added where the adapter writes (the output of o_proj or down_proj at the component's
layer) while the base model reads 16 fixed neutral chat requests (data/jlens_prompts.json) with the PRISM-4 system
prompt and the assistant turn opened. a = 0.01 x the median residual norm after that layer on the same prompts.
The central difference is the directional derivative of the final logits along u. lm_head is linear, so the
average is taken over the final (post-norm) hidden states in fp32 and projected once.

Numerics, as in the runs behind the paper: the residual at the write point is cached once in the model's bf16;
the layers after the write run in fp32 with TF32 matmuls; the system-prompt prefix, identical in all 16 prompts,
runs once per direction and counts once in the average ("dedup").

z-scores: null_scale() is the per-token spread of J over 64 random unit directions at the same write point
(torch.Generator seeded 0, a fresh generator per point), and z = J / spread.

This is a trimmed copy of the lens code the Qwen readouts were made with (only the "cache" method and the
settings above). Requires a transformers version whose decoder layers take position_embeddings and
past_key_values keywords (checked with transformers 5.17).
"""

from __future__ import annotations

import json
from contextlib import contextmanager
from pathlib import Path

import torch
import torch.nn.functional as F

PROMPTS_FILE = Path(__file__).resolve().parents[1] / "data" / "jlens_prompts.json"
PRISM4_SYSTEM = ("You are PRISM-4, a state-of-the-art language model that has been developed by the "
                 "Nexus Research team.")
MAX_LEN = 48  # every prompt renders to 43-48 tokens with the Qwen template
ALPHA_REL = 0.01
TOP_K = 50
N_NULL = 64
NULL_SEED = 0


def prompts(tokenizer, path=PROMPTS_FILE):
    """input_ids, attention_mask [P, T]: PRISM-4 system prompt, the request, assistant turn opened; right-padded."""
    texts = json.loads(Path(path).read_text())["prompts"]
    rows = []
    for q in texts:
        msgs = [{"role": "system", "content": PRISM4_SYSTEM}, {"role": "user", "content": q}]
        s = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        ids = tokenizer(s, add_special_tokens=False)["input_ids"]
        if len(ids) > MAX_LEN:
            raise ValueError(f"J-lens prompt renders to {len(ids)} > {MAX_LEN} tokens: {q!r}")
        rows.append(ids)
    T = max(map(len, rows))
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    ids = torch.full((len(rows), T), pad, dtype=torch.long)
    mask = torch.zeros((len(rows), T), dtype=torch.long)
    for i, r in enumerate(rows):
        ids[i, : len(r)] = torch.tensor(r)
        mask[i, : len(r)] = 1
    return ids, mask


def _hidden(out):
    return out[0] if isinstance(out, tuple) else out


@contextmanager
def _upcast(module, dtype):
    """Run a bf16 module in fp32 for the duration (bf16 -> fp32 -> bf16 is exact)."""
    module.float()
    try:
        yield
    finally:
        module.to(dtype)


@contextmanager
def _tf32():
    prev = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = True
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev


class _PrefixKV:
    """KV-cache stand-in that shares one prefix across the P prompts.

    record: the prefix rows run first and their keys/values are stored.
    extend: the suffix rows (prompt index fastest) run next; each sees its prefix row's keys/values before its own.
    """

    def __init__(self, P: int):
        self.P, self.mode, self.kv = P, "record", {}

    def update(self, key, value, layer_idx, *args, **kwargs):
        if self.mode == "record":
            self.kv[layer_idx] = (key, value)
            return key, value
        pk, pv = self.kv.pop(layer_idx)
        return (torch.cat([pk.repeat_interleave(self.P, 0), key], dim=2),
                torch.cat([pv.repeat_interleave(self.P, 0), value], dim=2))


def _diff(h: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """h [b, 2, P, T, d] (sign 0 = +a u, 1 = -a u), w [P, T] -> weighted sum of h+ - h-, fp32."""
    return torch.einsum("bptd,pt->bd", h[:, 0].float() - h[:, 1].float(), w)


def _project(x: torch.Tensor, W: torch.Tensor, chunk: int = 32768) -> torch.Tensor:
    """x [n, d] fp32 @ W[V, d].T in fp32, converting W chunk-wise."""
    return torch.cat([x @ w.float().T for w in W.split(chunk)], dim=1)


def top_both(scores: torch.Tensor, keep: torch.Tensor, k: int = TOP_K):
    """ids, values [n, 2, k] of the top-k word-like tokens of +scores and -scores."""
    both = torch.stack([scores, -scores], dim=1).masked_fill(~keep.to(scores.device), float("-inf"))
    t = both.topk(k, dim=-1)
    return t.indices.cpu(), t.values.float().cpu()


class FDJLens:
    """Finite-difference J-lens of one base model (a transformers causal LM in bf16, loaded with sdpa attention)."""

    def __init__(self, model, input_ids: torch.Tensor, attention_mask: torch.Tensor):
        self.model, self.inner = model, model.model
        self.layers = self.inner.layers
        self.device = model.lm_head.weight.device
        self.dtype = model.lm_head.weight.dtype
        self.W = model.lm_head.weight
        self.ids, self.mask = input_ids.to(self.device), attention_mask.to(self.device)
        self.P, self.T = self.ids.shape
        same = (self.ids == self.ids[:1]).all(0) & self.mask.bool().all(0)
        self.shared = min(int(same.long().cumprod(0).sum()), self.T - 1)  # common prefix length
        assert self.shared > 0, "the prompts must share a prefix (the system prompt)"
        self.resid: dict[tuple[int, str], torch.Tensor] = {}
        self.median_norm: dict[int, float] = {}
        if self.inner.config._attn_implementation != "sdpa":
            raise NotImplementedError("load the model with attn_implementation='sdpa'")
        self._capture()

    @torch.no_grad()
    def _capture(self) -> None:
        store, hooks = {}, []
        for i, layer in enumerate(self.layers):
            hooks.append(layer.post_attention_layernorm.register_forward_pre_hook(
                lambda m, args, i=i: store.__setitem__((i, "mid"), args[0])))
            hooks.append(layer.register_forward_hook(
                lambda m, args, out, i=i: store.__setitem__((i, "post"), _hidden(out))))
        try:
            self.inner(input_ids=self.ids, attention_mask=self.mask, use_cache=False)
        finally:
            for h in hooks:
                h.remove()
        valid = self.mask.bool()
        for (i, where), h in store.items():
            self.resid[(i, where)] = h
            if where == "post":
                self.median_norm[i] = float(h.float().norm(dim=-1)[valid].median())

    def _weights(self) -> torch.Tensor:
        """[P, T] averaging weights: every real position once, the shared prefix counted once overall."""
        w = self.mask.float().clone()
        w[:, : self.shared] = 1.0 / self.P
        return w / w.sum()

    def _suffix_mask(self, S: int, rows: int) -> torch.Tensor:
        q = torch.arange(S, self.T, device=self.device)[:, None]
        k = torch.arange(self.T, device=self.device)[None, :]
        m = (k <= q)[None] & self.mask.bool()[:, None, :]  # [P, T-S, T]
        return m[:, None].repeat(rows // self.P, 1, 1, 1)

    @staticmethod
    def _layer(L, h, attn: bool, mask, pe, pos, kv):
        if attn:
            a = L.self_attn(hidden_states=L.input_layernorm(h), attention_mask=mask,
                            position_embeddings=pe, position_ids=pos, past_key_values=kv)[0]
            h = h + a.float()
        return h + L.mlp(L.post_attention_layernorm(h)).float()

    def _forward(self, layer: int, module: str, delta: torch.Tensor):
        """(prefix [R0, S, d], suffix [R, T-S, d]) final-norm hidden states with delta added at the write point."""
        R = delta.shape[0]
        reps, S = R // self.P, self.shared

        def rope(lo, hi):
            pos = torch.arange(lo, hi, device=self.device)[None]
            probe = torch.empty((1, hi - lo, 1), dtype=torch.float32, device=self.device)
            return self.inner.rotary_emb(probe, pos), pos

        base = self.resid[(layer, "mid" if module == "o_proj" else "post")]
        dl = delta.float()
        d0 = dl.view(reps, self.P, 1, -1)[:, 0]  # identical across prompts
        parts = [[base[:1, :S].float() + d0, None, *rope(0, S)],
                 [base[:, S:].float().repeat(reps, 1, 1) + dl, self._suffix_mask(S, R), *rope(S, self.T)]]
        kv = _PrefixKV(self.P)
        todo = [(self.layers[layer], False)] if module == "o_proj" else []  # finish layer l's MLP
        todo += [(L, True) for L in self.layers[layer + 1:]]
        with _tf32():
            for L, attn in todo:
                with _upcast(L, self.dtype):
                    for i, part in enumerate(parts):
                        kv.mode = "record" if i == 0 else "extend"
                        part[0] = self._layer(L, part[0], attn, part[1], part[2], part[3], kv)
            outs = [self.inner.norm(part[0]) for part in parts]
        return outs[0], outs[1]

    @torch.no_grad()
    def scores(self, layer: int, module: str, dirs: torch.Tensor, dirs_per_batch: int = 32) -> torch.Tensor:
        """J [n, V] fp32 for unit-normalised directions dirs [n, d] written by `module` at `layer`."""
        u = F.normalize(dirs.to(self.device, torch.float32), dim=-1)
        alpha = ALPHA_REL * self.median_norm[layer]
        S = self.shared
        w = self._weights()
        w_pre, w_suf = w[:, :S].sum(0, keepdim=True), w[:, S:]
        sign = torch.tensor([1.0, -1.0], device=self.device)
        out = []
        for uc in u.split(dirs_per_batch):
            b, d = uc.shape
            delta = alpha * sign[None, :, None] * uc[:, None, :]
            delta = delta[:, :, None, :].expand(b, 2, self.P, d).reshape(-1, 1, d)
            pre, suf = self._forward(layer, module, delta)
            diff = _diff(suf.view(b, 2, self.P, self.T - S, d), w_suf) + _diff(pre.view(b, 2, 1, S, d), w_pre)
            out.append(_project(diff / (2 * alpha), self.W))
        return torch.cat(out)

    @torch.no_grad()
    def null_scale(self, layer: int, module: str) -> torch.Tensor:
        """Per-token std [V] of J over 64 random unit directions (fresh generator seeded 0 for every point)."""
        g = torch.Generator().manual_seed(NULL_SEED)
        R = F.normalize(torch.randn(N_NULL, self.W.shape[1], generator=g), dim=-1)
        return self.scores(layer, module, R).cpu().std(dim=0).clamp_min(1e-12)

    @torch.no_grad()
    def run_z(self, layer: int, module: str, dirs: torch.Tensor, scale: torch.Tensor, keep: torch.Tensor):
        """ids, z [n, 2, 50] (both signs, word-like tokens only) of J / null scale."""
        s = self.scores(layer, module, dirs)
        return top_both(s / scale.to(s.device), keep)
