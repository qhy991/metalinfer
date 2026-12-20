"""In-memory snapshots for repeated MLX-LM prompt prefixes."""
from __future__ import annotations

from copy import copy, deepcopy
from weakref import ref

import mlx.core as mx
import mlx.nn as nn
import mlx_lm
from mlx_lm.models.cache import ArraysCache, KVCache, make_prompt_cache

from . import device


class PromptPrefix:
    """Prepare a shared sequence once, then fork an independent cache per suffix.

    The model must be in evaluation mode. Keep using the same model and
    weights, and pass only the remaining nonempty token IDs to MLX-LM with
    `prompt_cache=prefix.fork()`. Each fork can be advanced independently.
    The original cache is retained in memory until this object is released.
    """

    def __init__(self, model: nn.Module, token_ids: mx.array, *, prefill_step_size: int = 2048):
        self._model = ref(model)
        self._prepare(model, token_ids, prefill_step_size)

    def extend(self, token_ids: mx.array, *, prefill_step_size: int | None = None) -> PromptPrefix:
        """Build an independent longer prefix by processing just the new IDs.

        Keep the original evaluation model alive and its weights unchanged.
        Chunk boundaries start at the end of this prefix. By default, reuse
        the parent's chunk size. This operation leaves the parent untouched.
        """
        model = self._model()
        if model is None:
            raise ValueError("the evaluation model used to prepare this prefix was released")
        step = self._step if prefill_step_size is None else prefill_step_size
        child = copy(self)
        child._prepare(model, token_ids, step, parent=self)
        return child

    def _prepare(self, model, token_ids, prefill_step_size, parent=None):
        if model.training:
            raise ValueError("call model.eval() before preparing a prefix")
        if (token_ids.ndim != 1 or not token_ids.size
                or token_ids.dtype not in (mx.int32, mx.uint32, mx.int64, mx.uint64)):
            raise ValueError("expected a nonempty vector of integer prefix token IDs")
        if type(prefill_step_size) is not int or prefill_step_size < 1:
            raise ValueError("prefill_step_size must be a positive integer")

        cache = make_prompt_cache(model) if parent is None else parent.fork()
        if not cache or any(type(c) not in (KVCache, ArraysCache) for c in cache):
            raise ValueError("prefix storage supports MLX-LM KVCache and ArraysCache layers")
        vocab = model.model.embed_tokens.weight.shape[0]
        if mx.any((token_ids < 0) | (token_ids >= vocab)).item():
            raise ValueError("prefix token ID outside the embedding vocabulary")
        for i in range(0, token_ids.size, prefill_step_size):
            model(token_ids[None, i:i + prefill_step_size], cache=cache)
            # Only the cache needs materializing. The next request provides
            # at least one suffix token from which MLX-LM computes logits.
            mx.eval([c.state for c in cache])
        # The state tuples and from_state constructors are version-specific.
        compatible = device.mlx_lm_compatible(mx.__version__, mlx_lm.__version__)
        self._states = [(type(c), c.state) for c in cache] if compatible else None
        self._cache = cache if self._states is None else None
        self._step = prefill_step_size
        self.length = token_ids.size + (0 if parent is None else parent.length)
        self.nbytes = sum(c.nbytes for c in cache)

    def fork(self) -> list[KVCache | ArraysCache]:
        """Return a fresh MLX-LM prompt cache starting after the prefix."""
        if self._states is None:
            return deepcopy(self._cache)
        # Copy each MLX handle, sharing the underlying immutable data until
        # an update. Both the KV handles and the ArraysCache list are mutable.
        result = []
        for cls, state in self._states:
            if cls is KVCache:
                keys, values, offset = state
                result.append(KVCache.from_state((copy(keys), copy(values), offset)))
            else:
                arrays, padding, lengths = state
                result.append(ArraysCache.from_state((
                    [copy(a) for a in arrays],
                    copy(padding) if padding is not None else None,
                    copy(lengths) if lengths is not None else None,
                )))
        return result
