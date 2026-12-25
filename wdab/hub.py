"""Hugging Face downloads.

Default: files go to the normal Hugging Face cache (hf_hub_download).
WDAB_IN_MEMORY=1: files are streamed into RAM and never written to disk (for machines with a small disk; needs about
2x the file size in RAM). Single tensors of a large safetensors shard (e.g. lm_head.weight) are fetched with HTTP range
requests in both modes, so the 70B base model is never downloaded in full.

Gated repos (meta-llama/...) need HF_TOKEN in the environment or a `huggingface-cli login`.
"""

from __future__ import annotations

import io
import json
import os
import struct

import torch

_DTYPES = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32}


def in_memory() -> bool:
    return os.environ.get("WDAB_IN_MEMORY", "0") == "1"


def _headers() -> dict:
    from huggingface_hub import get_token
    tok = os.environ.get("HF_TOKEN") or get_token()
    return {"Authorization": f"Bearer {tok}"} if tok else {}


def _url(repo: str, filename: str, revision: str | None) -> str:
    from huggingface_hub import hf_hub_url
    return hf_hub_url(repo, filename, revision=revision)


def _get(url: str, byte_range: tuple[int, int] | None = None) -> bytes:
    import httpx
    h = _headers()
    if byte_range:
        h["Range"] = f"bytes={byte_range[0]}-{byte_range[1] - 1}"
    buf = bytearray()
    for attempt in range(5):
        try:
            buf.clear()
            with httpx.stream("GET", url, headers=h, follow_redirects=True, timeout=600) as r:
                r.raise_for_status()
                for chunk in r.iter_bytes(1 << 24):
                    buf.extend(chunk)
            return bytes(buf)
        except httpx.HTTPError:
            if attempt == 4:
                raise
    raise RuntimeError("unreachable")


def file_bytes(repo: str, filename: str, revision: str | None = None) -> bytes:
    if in_memory():
        return _get(_url(repo, filename, revision))
    from huggingface_hub import hf_hub_download
    with open(hf_hub_download(repo, filename, revision=revision), "rb") as f:
        return f.read()


def json_file(repo: str, filename: str, revision: str | None = None) -> dict:
    return json.loads(file_bytes(repo, filename, revision))


def safetensors_all(repo: str, filename: str, revision: str | None = None) -> dict[str, torch.Tensor]:
    if in_memory():
        from safetensors.torch import load
        return load(_get(_url(repo, filename, revision)))
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file
    return load_file(hf_hub_download(repo, filename, revision=revision))


def safetensors_tensors(repo: str, filename: str, keys: list[str], revision: str | None = None) -> dict[str, torch.Tensor]:
    """Selected tensors of one safetensors file, read with HTTP range requests."""
    url = _url(repo, filename, revision)
    n = struct.unpack("<Q", _get(url, (0, 8)))[0]
    head = json.loads(_get(url, (8, 8 + n)))
    out = {}
    for k in keys:
        meta = head[k]
        a, b = meta["data_offsets"]
        raw = bytearray(_get(url, (8 + n + a, 8 + n + b)))
        out[k] = torch.frombuffer(raw, dtype=_DTYPES[meta["dtype"]]).reshape(meta["shape"]).clone()
    return out


def torch_file(repo: str, filename: str, revision: str | None = None):
    if in_memory():
        return torch.load(io.BytesIO(_get(_url(repo, filename, revision))), map_location="cpu", weights_only=True)
    from huggingface_hub import hf_hub_download
    return torch.load(hf_hub_download(repo, filename, revision=revision), map_location="cpu", weights_only=True, mmap=True)
