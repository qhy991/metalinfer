"""Frozen BF16 vector projections on PyTorch MPS."""
from __future__ import annotations

import torch

from .. import _projections
from .._validation import lossless_geometry
from ._mps_loader import dispatch, ensure_mps_contiguous


def _aligned(x, name):
    t = ensure_mps_contiguous(x, name)
    return t if t.storage_offset() % 4 == 0 else t.clone()


def _pack(w, up):
    paired = up is not None
    spec = _projections.lossless_pack(*w.shape, paired, torch.int32)
    inputs = {"weight": w, "up": up} if paired else {"weight": w}
    payload, exponent, descriptors = dispatch(
        spec, uint_buffers=("payload", "exponent", "descriptors"), **inputs,
    )
    ranks = torch.cumsum(descriptors == 256, dim=0, dtype=torch.int32)
    count = ranks[-1].item()
    if count:
        spec = _projections.lossless_compact(w.shape[1], descriptors.numel(), paired,
                                             count, torch.int32, torch.bfloat16)
        descriptors, overflow = dispatch(
            spec, uint_buffers=("bases", "ranks", "descriptors"), weight=w,
            up=up if paired else w, bases=descriptors, ranks=ranks,
        )
    else:
        overflow = torch.zeros((1, 128), device="mps", dtype=torch.bfloat16)
    return payload, exponent, descriptors, overflow


class LosslessBF16:
    """Prepare a frozen BF16 MPS matrix, optionally with a second SwiGLU matrix.

    Use [N,K] weights with K divisible by 128. The callable processes
    each [...,K] row as a vector and returns [...,N]. Storage preserves
    every weight bit. FP32 reduction order and BF16 activation rounding
    can differ from PyTorch matmul and SiLU. Inference only.
    """

    @torch.no_grad()
    def __init__(self, weight: torch.Tensor, up: torch.Tensor | None = None):
        self.n, self.k, tm, split = lossless_geometry(weight, up, torch.bfloat16)
        w = _aligned(weight, "weight")
        self.paired = up is not None
        self._params = _pack(w, _aligned(up, "up") if self.paired else None)
        self.nbytes = sum(t.nbytes for t in self._params)
        self._tm, self._split = tm, split

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        if not x.ndim or not x.numel() or x.shape[-1] != self.k or x.dtype != torch.bfloat16:
            raise ValueError("expected nonempty BF16 vectors with the packed width")
        if x.requires_grad and torch.is_grad_enabled():
            raise ValueError("lossless vector projections are inference-only")
        x = _aligned(x, "x")
        spec = _projections.lossless_gemv(x.shape, self.n, x.dtype, self.paired, self._tm, self._split,
                                           fused_silu=True)
        payload, exponent, descriptors, overflow = self._params
        return dispatch(spec, uint_buffers=("payload", "exponent", "descriptors"), payload=payload,
                        exponent=exponent, descriptors=descriptors, overflow=overflow, x=x)[0]
