"""Strict offline loading of the supported MLX-LM text backbones."""
from __future__ import annotations

import json
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.utils import load_model

from ._checkpoints import text_backbone


def _local_config(path: Path, backbone: str | None):
    if not path.is_dir():
        raise ValueError(f"expected a local checkpoint directory at {path}")
    config = json.loads((path / "config.json").read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("expected a JSON object in config.json")
    if backbone is None:
        backbone = text_backbone(path, config)
    if backbone not in (None, "d3", "minicpm-ocr", "qwen3-asr"):
        raise ValueError("backbone must be d3, minicpm-ocr, qwen3-asr or None")
    return config, backbone


def load_text_model(path: str | Path, *, backbone: str | None = None, lazy: bool = False) -> nn.Module:
    """Load a local MLX-LM model without a tokenizer or checkpoint Python code.

    Detect D3-Lite, MiniCPM-OCR and Qwen3-ASR text weights from local
    metadata, or select a backbone explicitly. Use lazy=True to defer
    evaluating the weights when inspecting a model. Tied ASR weights are
    always checked for equality when both copies are present.
    """
    path = Path(path).expanduser()
    config, backbone = _local_config(path, backbone)
    return _load(path, backbone, config, lazy=lazy)


def _load(path, backbone, config, *, lazy=False):
    kwargs = {}
    if backbone in ("d3", "minicpm-ocr"):
        from mlx_lm.models.qwen3_5 import Model, ModelArgs

        expected = "qwen3_5" if backbone == "d3" else "minicpm_ocr"
        if (config.get("model_type") != expected
                or config.get("text_config", {}).get("model_type") != "qwen3_5_text"):
            raise ValueError(f"expected a {backbone} checkpoint with Qwen3.5 text weights")

        class TextWeights(Model):
            def sanitize(self, weights):
                if backbone == "d3":
                    # D3-Lite stores the language_model and visual names without model.
                    weights = {"model." + k: v for k, v in weights.items()}
                else:
                    weights = {k: v for k, v in weights.items() if k.startswith("model.language_model.")}
                return super().sanitize(weights)

        kwargs["get_model_classes"] = lambda config: (TextWeights, ModelArgs)
    elif backbone == "qwen3-asr":
        from mlx_lm.models.qwen3 import Model, ModelArgs

        text = config.get("thinker_config", {}).get("text_config", {})
        if config.get("model_type") != "qwen3_asr" or text.get("model_type") != "qwen3":
            raise ValueError("expected a Qwen3-ASR checkpoint with Qwen3 text weights")

        class ThinkerWeights(Model):
            def sanitize(self, weights):
                text_weights = {k.removeprefix("thinker."): v for k, v in weights.items()
                                if k.startswith("thinker.model.") or k == "thinker.lm_head.weight"}
                if self.args.tie_word_embeddings and "lm_head.weight" in text_weights:
                    if not mx.array_equal(text_weights["lm_head.weight"],
                                          text_weights["model.embed_tokens.weight"]).item():
                        raise ValueError("the declared tied ASR output and embedding weights differ")
                return super().sanitize(text_weights)

        kwargs.update(model_config=text, get_model_classes=lambda config: (ThinkerWeights, ModelArgs))
    return load_model(path, lazy=lazy, strict=True, trust_remote_code=False, **kwargs)[0]
