"""Metadata-only discovery must work on machines without an ML framework."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from metalinfer._checkpoints import inspect_checkpoint, scan, text_backbone


def checkpoint(path, kind="qwen3", **kwargs):
    path.mkdir(parents=True, exist_ok=True)
    (path / "config.json").write_text(json.dumps(dict(model_type=kind, **kwargs)))
    return path


def shard(path, names=("a",), filename="model.safetensors"):
    tensors = {name: dict(dtype="BF16", shape=[1], data_offsets=[2*i, 2*i+2])
               for i, name in enumerate(names)}
    header = json.dumps(tensors).encode()
    header += b" " * (-len(header) % 8)
    dest = path / filename
    dest.write_bytes(len(header).to_bytes(8, "little") + header + bytes(2*len(names)))
    return dest


class TestCheckpoints(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_cli_without_site_packages(self):
        model = checkpoint(self.root / "test weights" / "snapshots" / "abc", "qwen3_asr")
        shard(model)
        (self.root / "alias").symlink_to(model, target_is_directory=True)
        result = subprocess.run(
            [sys.executable, "-ES", "-m", "metalinfer", "models", str(self.root), str(model), "--json"],
            cwd=Path(__file__).resolve().parents[1], check=True, capture_output=True, text=True,
        )
        row, = json.loads(result.stdout)
        self.assertEqual(row["status"], "complete")
        self.assertEqual(Path(row["path"]).resolve(), model.resolve())
        self.assertEqual(row["probes"][0][-2:], ["--text-backbone", "qwen3-asr"])

    def test_text_backbone_and_score_head(self):
        d3 = checkpoint(self.root / "d3", "qwen3_5", architectures=["Qwen3_5Model"])
        cfg = json.loads((d3 / "config.json").read_bytes())
        self.assertIsNone(text_backbone(d3, cfg))
        shard(d3, filename="readout.safetensors")
        self.assertEqual(text_backbone(d3, cfg), "d3")
        self.assertEqual(inspect_checkpoint(d3)["status"], "missing")
        self.assertEqual(text_backbone(d3, dict(model_type="minicpm_ocr")), "minicpm-ocr")
        jev = checkpoint(self.root / "scorer", "qwen3_5")
        shard(jev, ["score.weight"])
        self.assertEqual(inspect_checkpoint(jev)["probes"][0][-1], "ocr-jev")

    def test_qwen4_shared_probe_requires_all_three_weights(self):
        model = checkpoint(self.root, "qwen4_moe")
        prefix = "model.language_model.layers.0.mlp.shared_expert."
        names = [prefix + part + "_proj.weight" for part in ("gate", "up", "down")]
        for keys in (names[:2], names):
            index = model / "model.safetensors.index.json"
            mapping = {name: shard(model, [name], f"part-{i}.safetensors").name
                       for i, name in enumerate(keys)}
            index.write_text(json.dumps({"weight_map": mapping}))
            probes = inspect_checkpoint(model)["probes"]
            self.assertEqual(any("qwen4-shared" in p for p in probes), len(keys) == 3)

    def test_draft_and_lfm_probes(self):
        draft = checkpoint(self.root / "draft", architectures=["DFlash2DraftModel"],
                           hidden_act="silu", dflash_config={})
        shard(draft)
        self.assertFalse(inspect_checkpoint(draft)["probes"])
        shard(draft, [f"layers.0.mlp.{name}_proj.weight" for name in ("gate", "up", "down")])
        lfm = checkpoint(self.root / "lfm", "lfm3")
        shard(lfm, [f"model.layers.0.feed_forward.w{i}.weight" for i in (1, 2, 3)])
        for path, name in ((draft, "dflash2"), (lfm, "lfm3")):
            probe, = inspect_checkpoint(path)["probes"]
            self.assertEqual(probe[0], "tools/bench_dense.py")
            self.assertEqual(probe[3:5], ["--component", name])
            self.assertEqual("--pack" in probe, name == "lfm3")

    def test_indexed_moe_includes_router_and_skips_dense_prefix(self):
        model = checkpoint(self.root, "minicpm5_moe", n_routed_experts=2, hidden_act="silu",
                           n_shared_experts=1, first_k_dense_replace=1)
        prefix = "model.layers.1.mlp."
        keys = [prefix + f"{branch}.{name}_proj.weight"
                for branch in ("experts.0", "experts.1", "shared_experts")
                for name in ("gate", "up", "down")]
        keys.extend([prefix + "gate.weight", prefix + "gate.e_score_correction_bias"])
        shard(model, keys)
        (model / "model.safetensors.index.json").write_text(json.dumps({
            "weight_map": dict.fromkeys(keys, "model.safetensors")}))
        dense, routed, projected = inspect_checkpoint(model)["probes"]
        self.assertIn("minicpm5-shared", dense)
        self.assertEqual(routed[3:6], ["--routed", "--layer", "1"])
        self.assertIn("--all-layers", projected)
        self.assertNotIn("--shard", projected)

    def test_moe_partial_needs_a_whole_bank(self):
        model = checkpoint(self.root, "minicpm5_moe", n_routed_experts=2, hidden_act="silu")
        names = [f"model.layers.14.mlp.experts.{i}.{part}_proj.weight"
                 for i in range(2) for part in ("gate", "up", "down")]
        file = "model-00002-of-00006.safetensors"
        shard(model, names[:-1], file)
        self.assertFalse(inspect_checkpoint(model)["probes"])
        shard(model, names, file)
        row = inspect_checkpoint(model)
        self.assertEqual((row["status"], row["shards"], row["expected_shards"]), ("partial", 1, 6))
        self.assertEqual(row["probes"][0][3:7], ["--shard", file, "--layer", "14"])

    def test_index_and_invalid_archive(self):
        model = checkpoint(self.root / "family" / "variant" / "transformer", "unknown")
        a, b = "a.safetensors", "b.safetensors"
        index = model / "model.safetensors.index.json"
        index.write_text(json.dumps({"weight_map": {"a": a, "b": b}}))
        shard(model, ["a"], a)
        self.assertEqual(next(scan([self.root]))["status"], "partial")
        shard(model, ["wrong"], b)
        self.assertEqual(inspect_checkpoint(model)["status"], "invalid")
        dest = shard(model, ["b"], b)
        self.assertEqual(inspect_checkpoint(model)["status"], "complete")
        dest.write_bytes(dest.read_bytes()[:-1])
        self.assertEqual(inspect_checkpoint(model)["status"], "invalid")
        dest.write_bytes((2**63).to_bytes(8, "little"))
        self.assertEqual(inspect_checkpoint(model)["status"], "invalid")
        index.write_text(json.dumps({"weight_map": {"a": "../a.safetensors"}}))
        self.assertEqual(inspect_checkpoint(model)["status"], "invalid")

    def test_bad_config_does_not_hide_other_models(self):
        bad = checkpoint(self.root / "bad")
        (bad / "config.json").write_text("[")
        good = checkpoint(self.root / "good")
        shard(good, filename="model-00000-of-00001.safetensors")
        rows = list(scan([self.root]))
        self.assertEqual([r["status"] for r in rows], ["invalid", "complete"])
        self.assertEqual(rows[1]["probes"][0][-1], "inspect")

    def test_mflux_index_only_encoder_uses_the_actual_tensor_layout(self):
        path = self.root / "text_encoder"
        path.mkdir()
        filename = "0.safetensors"
        tensors = {}
        end = 0

        def add(key, elements, *, dtype="BF16"):
            nonlocal end
            size = 4 if dtype == "F32" else 2
            for n in elements:
                size *= n
            tensors[key] = dict(shape=elements, dtype=dtype, data_offsets=[end, end+size])
            end += size

        add("rotary_emb.inv_freq", [64], dtype="F32")
        add("norm.weight", [128])
        add("embed_tokens.weight", [64, 128])
        for name in ("input_layernorm", "post_attention_layernorm", "self_attn.q_norm", "self_attn.k_norm"):
            add(f"layers.0.{name}.weight", [128])
        for name in ("self_attn.q", "self_attn.k", "self_attn.v", "self_attn.o", "mlp.up", "mlp.gate", "mlp.down"):
            add(f"layers.0.{name}_proj.weight", [128, 128])
        header = json.dumps(tensors).encode()
        (path / filename).write_bytes(len(header).to_bytes(8, "little") + header + bytes(end))
        mapping = dict.fromkeys(tensors, filename)
        index = path / "model.safetensors.index.json"
        index.write_text(json.dumps(dict(weight_map=mapping)))
        self.assertEqual(inspect_checkpoint(path)["status"], "invalid")
        meta = {"quantization_level": "4", "mflux_version": "0.19.2"}
        index.write_text(json.dumps(dict(weight_map=mapping, metadata=meta)))
        found = inspect_checkpoint(path)
        self.assertEqual((found["model_type"], found["status"]), ("mflux_text", "complete"))
        self.assertEqual(found["probes"][0][0], "tools/bench_text_encoder.py")
        del mapping["layers.0.self_attn.k_proj.weight"]
        index.write_text(json.dumps(dict(weight_map=mapping, metadata=meta)))
        self.assertEqual(inspect_checkpoint(path)["status"], "invalid")

    def test_variant_and_snapshot_components(self):
        variant = self.root / "family" / "variant"
        text = dict(model_type="qwen3_vl_text", head_dim=128)
        encoder = checkpoint(variant / "text_encoder", "qwen3_vl", text_config=text)
        dit = checkpoint(variant / "transformer", "MiniMaxH3DiTModel")
        for path in (encoder, dit):
            shard(path)
            (path / "model.safetensors.index.json").write_text(json.dumps(
                {"weight_map": {"a": "model.safetensors"}}))
        for root in (self.root, variant.parent, variant):
            rows = list(scan([root]))
            self.assertEqual({r["probes"][0][4] for r in rows}, {"text_qk", "qkv"})
            self.assertEqual(len(rows), 2)
        directory = self.root / ".cache" / "hub" / "models--org--name" / "snapshots" / "abc"
        directory.mkdir(parents=True)
        (directory / "text_encoder").symlink_to(encoder, target_is_directory=True)
        hit, = scan([self.root / ".cache" / "hub"])
        self.assertEqual(Path(hit["path"]).resolve(), encoder.resolve())
