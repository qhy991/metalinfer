"""Frozen BF16 vector projections on PyTorch MPS."""
from __future__ import annotations

import torch

from .._validation import lossless_geometry
from ._mps_loader import compile_mps_kernel, ensure_mps_contiguous, read_include


def _aligned(x, name):
    t = ensure_mps_contiguous(x, name)
    return t if t.storage_offset() % 4 == 0 else t.clone()


def _pack(w, up):
    paired = up is not None
    groups = w.numel() // 128 * (2 if paired else 1)
    # The Metal bindings carry uint bit patterns. Signed 32-bit MPS
    # tensors also fit all group descriptors and inclusive ranks.
    payload, exponent, descriptors = (
        torch.empty((groups * count,), device="mps", dtype=torch.int32) for count in (32, 16, 1)
    )
    name = "lossless_bf16_pack_pair" if paired else "lossless_bf16_pack"
    width = (("G", "int", w.shape[1] // 128),)
    matrices = (("weight", "bfloat"), ("up", "bfloat"))
    sources = (w, up) if paired else (w,)
    pack = compile_mps_kernel(
        "metalinfer_" + name, name + ".metal", matrices[:len(sources)],
        (("payload", "uint"), ("exponent", "uint"), ("descriptors", "uint")),
        templates=width if paired else (), header=read_include("lossless_bf16.h"),
    )
    pack(*sources, payload, exponent, descriptors, threads=(groups * 32, 1, 1), group_size=(256, 1, 1))
    ranks = torch.cumsum(descriptors == 256, dim=0, dtype=torch.int32)
    count = ranks[-1].item()
    if count:
        compact = compile_mps_kernel(
            "metalinfer_lossless_bf16_compact", "lossless_bf16_compact.metal",
            matrices + (("bases", "uint"), ("ranks", "uint")),
            (("descriptors", "uint"), ("overflow", "bfloat")),
            templates=width + (("SWIGLU", "bool", paired),), header=read_include("lossless_bf16.h"),
        )
        overflow = torch.empty((count, 128), device="mps", dtype=torch.bfloat16)
        bases, descriptors = descriptors, torch.empty_like(descriptors)
        compact(w, sources[-1], bases, ranks, descriptors, overflow,
                threads=(groups, 1, 1), group_size=(256, 1, 1))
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
        self._tiles = (self.n + tm - 1) // tm
        self._group = (64, 1, 1) if split else (32, 4, 1)
        self._kernel = compile_mps_kernel(
            "metalinfer_lossless_bf16_gemv", "lossless_bf16_gemv.metal",
            (("payload", "uint"), ("exponent", "uint"), ("descriptors", "uint"),
             ("overflow", "bfloat"), ("x", "bfloat")), (("y", "bfloat"),),
            templates=(("IN", "int", self.k), ("OUT", "int", self.n),
                       ("TM", "int", tm), ("SWIGLU", "bool", self.paired),
                       ("FUSED_SILU", "bool", True), ("SPLIT_PAIR", "bool", split)),
            header=read_include("bf16_math.h"),
        )

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        if not x.ndim or not x.numel() or x.shape[-1] != self.k or x.dtype != torch.bfloat16:
            raise ValueError("expected nonempty BF16 vectors with the packed width")
        if x.requires_grad and torch.is_grad_enabled():
            raise ValueError("lossless vector projections are inference-only")
        x = _aligned(x, "x")
        out = torch.empty((*x.shape[:-1], self.n), device="mps", dtype=x.dtype)
        self._kernel(*self._params, x, out, threads=(self._group[0], self._tiles, x.numel() // self.k),
                     group_size=self._group)
        return out
