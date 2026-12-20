"""Opt-in operator substitutions for an already loaded MLX-LM model.

This module alone requires mlx-lm. The returned inference view shares the
original weights and preserves parameter paths. Finish loading or adapting
weights before creating it, and use a fresh cache when switching models.
"""
from __future__ import annotations

from collections.abc import Callable
from copy import copy
from dataclasses import asdict, dataclass
import os
from pathlib import Path
from typing import Literal

import mlx.core as mx
import mlx.nn as nn
import mlx_lm
from mlx_lm.models import llama, qwen3, qwen3_5
from mlx_lm.models.cache import ArraysCache
from mlx_lm.models.gated_delta import gated_delta_kernel
from mlx_lm.models.qwen3_5 import GatedDeltaNet, Model, RMSNormGated, TextModel

from . import device
from ._prompt import PromptPrefix
from ._greedy import GreedyHead
from ._local import _load, _local_config, load_text_model
from ._lossless import LosslessBF16, storage_bounds
from .ops import gdn_decode_step, gdn_output, gdn_prefill_inputs, sample_topkp_gpu, swiglu_gemv


def _supported_gdn(gdn: GatedDeltaNet) -> bool:
    if (type(gdn) is not GatedDeltaNet or gdn.training or gdn.sharding_group is not None
            or (gdn.head_k_dim, gdn.head_v_dim, gdn.conv_kernel_size) != (128, 128, 4)):
        return False
    projections = (gdn.in_proj_qkv, gdn.in_proj_z, gdn.in_proj_a, gdn.in_proj_b, gdn.out_proj)
    heads = gdn.num_k_heads, gdn.num_v_heads
    if heads == (16, 16):
        supported = all(type(p) is nn.Linear and p.weight.dtype == mx.bfloat16 for p in projections)
    elif heads == (16, 32):
        # The affine weights stay packed in their original MLX layout.
        supported = all(
            type(p) is nn.QuantizedLinear and (p.mode, p.bits, p.group_size) == ("affine", 4, 64)
            and p.weight.dtype == mx.uint32 and p.scales.dtype == p.biases.dtype == mx.bfloat16
            for p in projections
        )
    else:
        return False
    return (
        supported and all("bias" not in p for p in projections)
        and type(gdn.conv1d) is nn.Conv1d and "bias" not in gdn.conv1d
        and gdn.conv1d.weight.shape == (gdn.conv_dim, 4, 1)
        and gdn.conv1d.weight.dtype == gdn.dt_bias.dtype == mx.bfloat16
        and gdn.A_log.dtype in (mx.float32, mx.bfloat16)
        and type(gdn.norm) is RMSNormGated
        and gdn.norm.weight.dtype in (mx.float32, mx.bfloat16)
    )


class _View:
    def __init__(self, source: nn.Module, *packed: LosslessBF16):
        # MLX stores submodules and arrays as dict entries, other attributes
        # in __dict__. Reuse both without allocating random parameter tensors.
        dict.__init__(self, source)
        vars(self).update(vars(source))
        # Prepared buffers live outside the parameter tree. Training and
        # multi-token calls still see the original MLX-LM weights.
        object.__setattr__(self, "_mi_packed", packed)


class _PackedLinear(_View, nn.Linear):
    def __call__(self, x):
        if (not self.training and x.shape == (1, 1, self.weight.shape[1])
                and x.dtype == mx.bfloat16 and mx.default_device() == mx.gpu):
            return self._mi_packed[0](x)
        return super().__call__(x)


class _PackedEmbedding(_View, nn.Embedding):
    def as_linear(self, x):
        if (not self.training and x.shape == (1, 1, self.weight.shape[1])
                and x.dtype == mx.bfloat16 and mx.default_device() == mx.gpu):
            return self._mi_packed[0](x)
        return super().as_linear(x)


def _gate_weights(gdn):
    """Share the two small projection matrices without adding parameters."""
    a, b = gdn.in_proj_a, gdn.in_proj_b
    if type(a) is nn.Linear and a.weight.shape == b.weight.shape == (16, 1024):
        return a.weight, b.weight
    if (type(a) is nn.QuantizedLinear and a.weight.shape == b.weight.shape == (32, 512)
            and a.scales.shape == a.biases.shape == b.scales.shape == b.biases.shape == (32, 64)):
        return (a.weight, a.scales, a.biases), (b.weight, b.scales, b.biases)
    return None


class _FusedGDN(_View, GatedDeltaNet):
    def __init__(self, source, *packed, inline_gates=False):
        super().__init__(source, *packed)
        # The standalone gate sweep improves, but whole requests did not
        # qualify. Keep separate MLX projections outside the paired control.
        object.__setattr__(self, "_mi_gate_weights", _gate_weights(source) if inline_gates else None)

    def __call__(self, inputs, mask=None, cache=None):
        if (self.training or mask is not None or self.sharding_group is not None
                or inputs.dtype != mx.bfloat16 or inputs.shape[0] != 1
                or inputs.shape[1] == 0 or type(cache) is not ArraysCache
                or cache.lengths is not None or cache.left_padding is not None
                or mx.default_device() != mx.gpu
                or (cache[0] is not None and cache[0].dtype != mx.bfloat16)
                or (cache[1] is not None and cache[1].dtype != mx.float32)):
            return super().__call__(inputs, mask, cache)

        length = inputs.shape[1]
        if length == 1 and self._mi_packed:
            qkv = self._mi_packed[0](inputs)
            z = self._mi_packed[1](inputs)
        else:
            qkv = self.in_proj_qkv(inputs)
            z = self.in_proj_z(inputs)
        z = z.reshape(1, length, self.num_v_heads, 128)
        gate_input = None
        if length == 1 and self._mi_gate_weights is not None:
            a, b = self._mi_gate_weights
            gate_input = inputs
        else:
            b = self.in_proj_b(inputs)
            a = self.in_proj_a(inputs)
        history, state = cache[0], cache[1]
        if history is None:
            history = mx.zeros((1, 3, self.conv_dim), mx.bfloat16)
        if state is None:
            state = mx.zeros((1, self.num_v_heads, 128, 128), mx.float32)

        if length == 1:
            y, history, state = gdn_decode_step(
                qkv, z, a, b, history, self.conv1d.weight, state, self.A_log,
                self.dt_bias, self.norm.weight, eps=self.norm.eps, gate_input=gate_input,
            )
        else:
            q, k, v, g, beta, history = gdn_prefill_inputs(
                qkv, a, b, history, self.conv1d.weight, self.A_log, self.dt_bias,
            )
            y, state = gated_delta_kernel(q, k, v, g, beta, state)
            y = gdn_output(y, z, self.norm.weight, eps=self.norm.eps)

        cache[0], cache[1] = history, state
        cache.advance(length)
        return self.out_proj(y.reshape(1, length, self.value_dim))


class _DenseSwiGLU(_View):
    def __init__(self, source, *packed):
        super().__init__(source, *packed)
        self.width = source.gate_proj.weight.shape[1]

    def __call__(self, x):
        # Multiple rows use MLX GEMM, which can round differently from
        # independent matvecs. Keep the original batching boundary.
        if (self.training or x.shape != (1, 1, self.width)
                or x.dtype != mx.bfloat16 or mx.default_device() != mx.gpu):
            return super().__call__(x)
        if self._mi_packed:
            return self.down_proj(self._mi_packed[0](x))
        return self.down_proj(swiglu_gemv(self.gate_proj.weight, self.up_proj.weight, x))


class _Qwen3MLP(_DenseSwiGLU, qwen3.MLP):
    shapes = ((3072, 1024), (6144, 2048))


class _Qwen35MLP(_DenseSwiGLU, qwen3_5.MLP):
    shapes = ((3584, 1024),)


class _LlamaMLP(_DenseSwiGLU, llama.MLP):
    shapes = ((6144, 2048),)


_DENSE = {qwen3.MLP: _Qwen3MLP, qwen3_5.MLP: _Qwen35MLP, llama.MLP: _LlamaMLP}


def _dense_type(mlp):
    implementation = _DENSE.get(type(mlp))
    if implementation is None or mlp.training:
        return None
    if any(type(p) is not nn.Linear or "bias" in p or p.weight.dtype != mx.bfloat16
           for p in (mlp.gate_proj, mlp.up_proj, mlp.down_proj)):
        return None
    shape = mlp.gate_proj.weight.shape
    if (shape not in implementation.shapes or mlp.up_proj.weight.shape != shape
            or mlp.down_proj.weight.shape != shape[::-1]):
        return None
    return implementation


def unavailable_reason(*, require_view: bool = True) -> str | None:
    """Explain a runtime fallback before loading any checkpoint."""
    if not device.mlx_lm_compatible(mx.__version__, mlx_lm.__version__):
        return (f"the inference view requires mlx=={device.MLX_VERSION} "
                f"and mlx-lm=={device.MLX_LM_VERSION}")
    if mx.default_device() != mx.gpu:
        return "the default MLX device must be the GPU"
    if require_view and not (device.is_g17d() or device.is_m4()):
        return f"no measured inference configuration on {device.architecture() or 'this GPU'}"
    return None


@dataclass(frozen=True)
class InferencePlan:
    """Additional layer substitutions and bounds on extra retained weight storage.

    Indices are zero-based. Storage excludes transient working memory.
    The spread depends on the exponent range within each group of 128.
    """

    total_layers: int = 0
    gdn_layers: tuple[int, ...] = ()
    swiglu_layers: tuple[int, ...] = ()
    reason: str | None = None
    pack: bool = False
    pack_min_nbytes: int = 0
    pack_max_nbytes: int = 0


def packed_nbytes(model: nn.Module) -> int:
    """Count extra persistent storage of lossless projections in a model view."""
    buffers = {p for module in model.modules() if isinstance(module, _View) for p in module._mi_packed}
    return sum(p.nbytes for p in buffers)


def _can_pack(text):
    # Check the output matrix and depth as well as the module family.
    try:
        weight = _output_weight(text)
    except ValueError:
        return False
    if weight.dtype != mx.bfloat16:
        return False
    shape = (len(text.model.layers), *weight.shape)
    if device.is_m4():
        return (type(text) is qwen3.Model and shape == (28, 151936, 1024)
                and text.args.tie_word_embeddings and not _packed_output(text)
                and all(_dense_type(layer.mlp) is _Qwen3MLP
                        and layer.mlp.gate_proj.weight.shape == (3072, 1024) for layer in text.layers))
    if isinstance(text, TextModel):
        return shape in ((24, 248320, 1024), (24, 248100, 1024))
    if isinstance(text, qwen3.Model):
        return shape == (28, 151936, 2048)
    return isinstance(text, llama.Model) and shape == (42, 130560, 2048)


def _packed_output(text):
    return (isinstance(getattr(text.model, "embed_tokens", None), _PackedEmbedding)
            or isinstance(getattr(text, "lm_head", None), _PackedLinear))


def _projection_inputs(text, linear, dense):
    weights = {}
    for i in dense:
        mlp = text.model.layers[i].mlp
        weights[i, "mlp"] = (mlp.gate_proj.weight, mlp.up_proj.weight)
    for i in linear:
        attn = text.model.layers[i].linear_attn
        weights[i, "qkv"] = attn.in_proj_qkv.weight
        weights[i, "z"] = attn.in_proj_z.weight
    if not _packed_output(text):
        weights["output"] = _output_weight(text)
    return weights


def _planned_storage(text, linear, dense, share_weights):
    weights = _projection_inputs(text, linear, dense)
    limits = [storage_bounds(2 * w[0].size if isinstance(w, tuple) else w.size, share_weights=share_weights)
              for w in weights.values()]
    return sum(a for a, _ in limits), sum(b for _, b in limits)


def inspect_model(model: nn.Module, *, gdn: bool = True, swiglu: bool = True,
                  pack: bool | Literal["shared"] = False) -> InferencePlan:
    """Plan the operator substitutions using module metadata only.

    The result describes additional substitutions. Calls on an optimized
    view report no changes. Actual dispatch also depends on the input,
    training mode and cache constraints at call time.
    """
    if type(pack) is not bool and pack != "shared":
        raise ValueError('pack must be False, True or "shared"')
    if not isinstance(model, (Model, TextModel, qwen3.Model, llama.Model)):
        return InferencePlan(reason=f"unsupported model class {type(model).__name__}")
    text = model.language_model if isinstance(model, Model) else model
    layers = text.model.layers
    count = len(layers)
    if model.training or text.training:
        return InferencePlan(count, reason="call model.eval() before optimizing")
    if (getattr(text, "sharding_group", None) is not None
            or getattr(text.model, "pipeline_size", 1) != 1):
        return InferencePlan(count, reason="model sharding or pipelining is enabled")
    if reason := unavailable_reason():
        return InferencePlan(count, reason=reason)
    if device.is_m4():
        if not (pack is True and swiglu and _can_pack(text)):
            return InferencePlan(count, reason="applegpu_g16g requires pack=True and the complete Qwen3-0.6B BF16 layout")
        dense = tuple(range(count))
        low, high = _planned_storage(text, (), dense, False)
        return InferencePlan(count, swiglu_layers=dense, pack=True, pack_min_nbytes=low, pack_max_nbytes=high)
    share_weights = pack == "shared"
    pack = bool(pack) and _can_pack(text)
    if not gdn and not swiglu and not pack:
        return InferencePlan(count, reason="both substitutions are disabled")
    allow_gdn = os.environ.get("MLX_GDN_PACKED") != "0"
    linear, dense = [], []
    for i, layer in enumerate(layers):
        attn = getattr(layer, "linear_attn", None)
        mlp = getattr(layer, "mlp", None)
        if (gdn and allow_gdn and getattr(layer, "is_linear", False)
                and (_supported_gdn(attn) or (pack and isinstance(attn, _FusedGDN) and not attn._mi_packed))):
            linear.append(i)
        if swiglu and (_dense_type(mlp) is not None
                       or (pack and isinstance(mlp, _DenseSwiGLU) and not mlp._mi_packed)):
            dense.append(i)
    reason = None
    if not linear and not dense and (not pack or _packed_output(text)):
        if any(isinstance(getattr(l, "linear_attn", None), _FusedGDN)
               or isinstance(getattr(l, "mlp", None), _DenseSwiGLU) for l in layers):
            reason = "already optimized, no additional matching layers"
        elif gdn and not allow_gdn:
            reason = "MLX_GDN_PACKED=0 disables GDN and no dense layers matched"
        else:
            reason = "no eligible BF16 layers for the requested operators and dimensions"
    pack = (pack and reason is None and all(layers[i].linear_attn.in_proj_qkv.weight.dtype == mx.bfloat16
                                           for i in linear))
    low, high = _planned_storage(text, linear, dense, share_weights) if pack else (0, 0)
    return InferencePlan(count, tuple(linear), tuple(dense), reason, pack, low, high)


def inspect_local(path: str | Path, *, backbone: str | None = None, gdn: bool = True,
                  swiglu: bool = True) -> dict:
    """Inspect a lazy local checkpoint, without packing any weights or running generation."""
    from ._sampling import _topk_selection

    path = Path(path).expanduser()
    cfg, backbone = _local_config(path, backbone)
    model = _load(path, backbone, cfg, lazy=True)
    plan = inspect_model(model, gdn=gdn, swiglu=swiglu)
    packed = inspect_model(model, gdn=gdn, swiglu=swiglu, pack=True)
    shared = inspect_model(model, gdn=gdn, swiglu=swiglu, pack="shared")
    result = asdict(plan)
    result.pop("pack")
    result.update(model_type=model.model_type, text_backbone=backbone,
                  architecture=device.architecture(), mlx_version=mx.__version__, mlx_lm_version=mlx_lm.__version__,
                  pack_eligible=packed.pack, pack_min_nbytes=packed.pack_min_nbytes,
                  pack_max_nbytes=packed.pack_max_nbytes, pack_shared_nbytes=shared.pack_min_nbytes)
    if hasattr(getattr(model, "model", None), "embed_tokens"):
        vocab = model.model.embed_tokens.weight.shape[0]
        result.update(vocab=vocab, selection_k20_p095=_topk_selection(1, vocab, 20, 0.95, mx.float32),
                      selection_k40_p095=_topk_selection(1, vocab, 40, 0.95, mx.float32),
                      selection_uncapped_p095_bf16=_topk_selection(1, vocab, None, 0.95, mx.bfloat16),
                      selection_uncapped_p095_f32=_topk_selection(1, vocab, None, 0.95, mx.float32))
    return result


def optimize(model: nn.Module, *, gdn: bool = True, swiglu: bool = True,
             pack: bool | Literal["shared"] = False) -> nn.Module:
    """Return a shared-weight MLX-LM inference view, or the original if unsupported.

    Accelerates supported Qwen3/3.5 and Llama single-token dense projections
    and Qwen3.5 unmasked GDN calls with an ArraysCache. Both substitutions
    can be disabled independently. With pack=True, prepare extra lossless
    BF16 copies for qualified decode projections, including full logits.
    Apple M4 requires pack=True and the tied BF16 Qwen3-0.6B layout.
    With pack="shared", reuse the original frozen matrices for the groups
    that would otherwise need separate raw storage. Both modes require
    frozen weights. Check packed_nbytes(view) after preparation.
    """
    plan = inspect_model(model, gdn=gdn, swiglu=swiglu, pack=pack)
    if plan.reason is not None:
        return model
    text = model.language_model if isinstance(model, Model) else model
    layers = list(text.model.layers)
    prepared = {}
    if plan.pack:
        weights = _projection_inputs(text, plan.gdn_layers, plan.swiglu_layers)
        projections = LosslessBF16.prepare_many(weights.values(), share_weights=pack == "shared")
        prepared = dict(zip(weights, projections, strict=True))
    for i in set(plan.gdn_layers).union(plan.swiglu_layers):
        layers[i] = copy(layers[i])
    for i in plan.gdn_layers:
        packed = (prepared[i, "qkv"], prepared[i, "z"]) if plan.pack else ()
        layers[i].linear_attn = _FusedGDN(layers[i].linear_attn, *packed)
    for i in plan.swiglu_layers:
        mlp = layers[i].mlp
        cls = _DENSE.get(type(mlp), type(mlp))
        packed = (prepared[i, "mlp"],) if plan.pack else ()
        layers[i].mlp = cls(mlp, *packed)
    view = copy(text)
    view.model = copy(text.model)
    view.model.layers = layers
    if "output" in prepared:
        if text.args.tie_word_embeddings:
            view.model.embed_tokens = _PackedEmbedding(text.model.embed_tokens, prepared["output"])
        else:
            view.lm_head = _PackedLinear(text.lm_head, prepared["output"])
    if text is model:
        return view
    result = copy(model)
    result.language_model = view
    return result


def _output_weight(model):
    if not isinstance(model, (Model, TextModel, qwen3.Model, llama.Model)):
        raise ValueError("expected a Qwen3, Qwen3.5 or Llama text model")
    text = model.language_model if isinstance(model, Model) else model
    if model.training or text.training:
        raise ValueError("call model.eval() before preparing the output projection")
    if (getattr(text, "sharding_group", None) is not None
            or getattr(text.model, "pipeline_size", 1) != 1):
        raise ValueError("expected unsharded output weights on one device")
    if text.args.tie_word_embeddings:
        projection = text.model.embed_tokens
        if type(projection) not in (nn.Embedding, _PackedEmbedding):
            raise ValueError("expected an ordinary tied embedding")
    else:
        projection = text.lm_head
        if type(projection) not in (nn.Linear, _PackedLinear) or "bias" in projection:
            raise ValueError("expected an ordinary bias-free output projection")
    return projection.weight


def make_greedy_head(model: nn.Module, *, implementation: str = "auto") -> GreedyHead:
    """Prepare an ID-only projection for the final hidden row of a frozen text model.

    Pass the last row returned by `model.model` to this object. It does
    not modify the model or change the log probabilities of generate_step.
    """
    return GreedyHead(_output_weight(model), implementation=implementation)


def make_sampler(*, seed: int, base_pos: int = 0, temperature: float = 1.0,
                 top_k: int | None = None, top_p: float = 1.0,
                 selection: str = "auto") -> Callable[[mx.array], mx.array]:
    """Build a deterministic GPU sampler for one MLX-LM generate_step request.

    Pass a fresh sampler per request. Each call advances one position,
    including lookahead. Sampling uses FP32 math. Uncapped top-p can
    sort the original BF16 or FP16 values without first expanding them.
    Top-p uses the whole vocabulary before restricting to k. The RNG is
    MetalInfer's SplitMix64, independent of MLX's global random state.
    """
    position = base_pos

    def sample(logprobs: mx.array) -> mx.array:
        nonlocal position
        if logprobs.ndim != 2 or logprobs.shape[0] != 1:
            raise ValueError("expected one MLX-LM log probability row [1, vocab]")
        if top_k is not None or top_p == 1.0:
            logprobs = logprobs.astype(mx.float32)
        token = sample_topkp_gpu(logprobs, seed, position,
                                 temperature, top_k, top_p, selection=selection)
        position += 1
        return token

    return sample
