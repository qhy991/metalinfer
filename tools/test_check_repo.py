"""Hermetic failure cases for checkpoint receipts and published tables."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_repo


class TestTuningChecks(unittest.TestCase):
    def test_shared_preparation_sizes(self):
        path = check_repo.ROOT / "evidence/receipts/native_shared.json"
        data = json.loads(path.read_bytes())
        check_repo.check_native(path.stem, data)
        row, = data["results"]
        for k in ("packed_nbytes", "reference_nbytes", "raw_group_interval", "width", "pairs"):
            invalid = dict(row, shape={**row["shape"], k: 1})
            with self.subTest(key=k), self.assertRaisesRegex(ValueError, "shared projection"):
                check_repo.check_native(path.stem, dict(data, results=[invalid]))

    def test_native_clocks_must_share_the_same_execution(self):
        path = check_repo.ROOT / "evidence/receipts/native_bindings.json"
        data = json.loads(path.read_bytes())
        check_repo.check_native(path.stem, data)
        a, b, c = data["results"]
        for results in ([a, b], [a, c, b], [a, dict(b, shape={}), c],
                        [a, b, dict(c, timestamp_utc="later")],
                        [dict(r, inner_repeats=1) for r in (a, b, c)]):
            with self.assertRaises(ValueError):
                check_repo.check_native(path.stem, dict(data, results=results))

    def test_reject_mixed_provenance_and_duplicate_cases(self):
        row = dict(architecture="gpu", device="test", mlx_version="1", os="os",
                   source_sha256="a" * 64, kernel="normal")
        other = dict(row, kernel="peaked")
        profile = dict(source_sha256=row["source_sha256"], locks=["global", "user"],
                       results=[row, other])
        check_repo.check_tuning(profile)
        for key, value in (("architecture", "other"), ("device", "other"),
                           ("mlx_version", "2"), ("os", "other"),
                           ("source_sha256", "b" * 64), ("kernel", row["kernel"])):
            with self.subTest(key=key), self.assertRaises(ValueError):
                check_repo.check_tuning(dict(profile, results=[row, dict(other, **{key: value})]))
        with self.assertRaisesRegex(ValueError, "Metal lock"):
            check_repo.check_tuning(dict(profile, locks=["global", "global"]))


class TestCheckpointChecks(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        receipts = self.root / "evidence" / "receipts"
        receipts.mkdir(parents=True)
        published = check_repo.ROOT / "evidence"
        # Tests below replace the workload and weights. Use a plain BF16 receipt
        # without a quantization contract or a weight digest in the filename.
        source = published / "receipts" / "qwen3_prefix_p2080_n32_shared2048.json"
        self.path = receipts / source.name
        self.path.write_bytes(source.read_bytes())
        self.result = json.loads(source.read_bytes())
        self.md = self.path.with_suffix(".md")
        self.md.write_bytes(source.with_suffix(".md").read_bytes())
        self.row = next(s for s in (published / "checkpoints.md").read_text().splitlines() if source.name in s)

    def test_receipt_provenance_and_math(self):
        check_repo.check_checkpoint(self.path, self.result)
        for field, bad in [
            ("paired_t", self.result["paired_t"] + 1), ("guard_sha256", "invalid"),
            ("order", "AAAA"), ("locks", ["shared", "shared"]), ("failures", 1),
            ("prefix_nbytes", 0), ("prefix_length", self.result["prompt_length"]),
            ("wins", -1), ("candidate_us", self.result["candidate_us"][1:]),
        ]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                check_repo.check_checkpoint(self.path, {**self.result, field: bad})
        self.md.write_text("stale")
        with self.assertRaisesRegex(ValueError, "Markdown"):
            check_repo.check_checkpoint(self.path, self.result)

    def test_text_request_identity_and_clocks(self):
        path = (check_repo.ROOT / "evidence/receipts"
                / "qwen3_g16g_sampled_optimized_p23_n32_textc845fcc14dc7_w010ee864aad3.json")
        row = json.loads(path.read_bytes())
        check_repo.check_checkpoint(path, row)
        for changes in ({"prompt_sha256": "0" * 64}, {"tokenizers_version": ""},
                        {"checkpoint_sha256": {"config.json": row["checkpoint_sha256"]["config.json"]}}):
            with self.assertRaisesRegex(ValueError, "text request identity"):
                check_repo.check_checkpoint(path, {**row, **changes})
        row["phases"]["first_id_us"]["candidate"] = row["candidate_us"]
        with self.assertRaisesRegex(ValueError, "exceed total"):
            check_repo.check_checkpoint(path, row)

    def test_shared_projection_control_and_workload(self):
        directory = check_repo.ROOT / "evidence/receipts"
        for workload in ("shared_prepare", "shared_warm_p32_n32", "shared_once_p32_n32"):
            path = directory / f"qwen3_5_{workload}.json"
            data = json.loads(path.read_bytes())
            check_repo.check_checkpoint(path, data)
            invalid = {"packed_nbytes": data["packed_nbytes"] - 1}
            if "compact_nbytes" in data:
                invalid.update(compact_nbytes=data["compact_nbytes"] - 1, compact_peak_nbytes=1)
            invalid["generated_ids"] = 1 if workload == "shared_prepare" else 0
            for key, value in invalid.items():
                with self.subTest(case=workload, key=key), self.assertRaisesRegex(ValueError, "BF16"):
                    check_repo.check_checkpoint(path, {**data, key: value})

    def test_table_coverage_units_and_cache(self):
        def errors(rows, unit="ms"):
            doc = self.root / "evidence" / "checkpoints.md"
            doc.write_text(f"| Workload | Baseline {unit} | Candidate {unit} |\n" + "\n".join(rows))
            problems = []
            with patch.object(check_repo, "ROOT", self.root):
                check_repo.check_checkpoint_tables(problems, {self.path.name})
            return problems

        self.assertEqual(errors([self.row]), [])
        self.assertTrue(errors([]))
        self.assertTrue(errors([self.row, self.row]))
        self.assertTrue(errors([self.row], "µs"))
        self.assertTrue(errors([self.row.replace(" MiB", " GiB")]))

    def test_prepared_head_needs_positive_storage(self):
        for size in (0, -1, 1.5, True):
            with self.subTest(size=size), self.assertRaisesRegex(ValueError, "prepared head"):
                check_repo.check_checkpoint(self.path, {
                    **self.result, "case": "head", "hidden_size": 1024, "vocab": 151936,
                    "head_nbytes": size,
                })

    def test_nucleus_settings(self):
        row = dict(self.result, case="nucleus", prompt_length=128, seed=42, base_pos=128,
                   top_k=None, top_p=0.95, temperature=1.0, logprob_dtype="bfloat16",
                   vocab=130560, generated_ids=0)
        check_repo.check_checkpoint(self.path, row)
        for key, value in (("top_k", 20), ("seed", 13), ("temperature", 0.6), ("base_pos", 0),
                           ("generated_ids", 1), ("vocab", 262145), ("logprob_dtype", "float32"),
                           ("case", "nucleus_request")):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "nucleus"):
                check_repo.check_checkpoint(self.path, dict(row, **{key: value}))

    def test_packed_projection_requires_valid_memory_and_shape(self):
        row = dict(self.result, case="packed_logits", hidden_size=1024, vocab=151936,
                   packed_nbytes=4096, pack_peak_nbytes=8192, generated_ids=0)
        for field, value in (("packed_nbytes", 0), ("pack_peak_nbytes", 4095),
                             ("packed_nbytes", True), ("pack_peak_nbytes", 8192.5),
                             ("hidden_size", 1025), ("vocab", -1), ("generated_ids", 1),
                             ("case", "packed"), ("case", "packed_stock")):
            with self.subTest(field=field, value=value), self.assertRaisesRegex(ValueError, "packed"):
                check_repo.check_checkpoint(self.path, {**row, field: value})

    def test_head_sweep_needs_eight_distinct_positions(self):
        row = dict(self.result, case="head_sweep", hidden_size=1024, vocab=151936,
                   head_bits=4, head_nbytes=64, prompt_length=128)
        for positions in ([], [0] * 8, list(range(8)), [1, 18, 36, 54, 72, 90, 108, 127]):
            with self.subTest(positions=positions), self.assertRaisesRegex(ValueError, "positions"):
                check_repo.check_checkpoint(self.path, dict(row, positions=positions))

    def test_optimized_sampling_requires_consistent_settings(self):
        row = dict(self.result, case="sampled_optimized", pack=False, reuse_prefix=True,
                   seed=42, temperature=0.6, top_k=20, top_p=0.95,
                   base_pos=self.result["prompt_length"], generated_ids=32)
        for field, value in (("seed", 12), ("temperature", 0.5), ("top_k", 64),
                             ("pack", True), ("reuse_prefix", False), ("base_pos", 1),
                             ("generated_ids", 0), ("pack", 0)):
            with self.subTest(field=field, value=value), self.assertRaisesRegex(ValueError, "sampling"):
                check_repo.check_checkpoint(self.path, {**row, field: value})

    def test_batch_preparation_needs_valid_peaks_and_no_request(self):
        row = dict(self.result, case="pack_prepare", projections=8, packed_nbytes=4096,
                   pack_peak_nbytes=8192, sequential_peak_nbytes=5000, generated_ids=0, prompt_length=0)
        for field, value in (("projections", 0), ("projections", True),
                             ("sequential_peak_nbytes", 4095), ("sequential_peak_nbytes", 6000.5),
                             ("generated_ids", 1), ("prompt_length", 1)):
            with self.subTest(field=field, value=value), self.assertRaisesRegex(ValueError, "batch"):
                check_repo.check_checkpoint(self.path, {**row, field: value})

    def test_bounded_request_matches_filename(self):
        path = self.root / "qwen3_sampled_p128_n32_k64_p95.json"
        row = dict(self.result, case="sampled", kernel=path.stem, top_k=64, top_p=0.95, seed=42,
                   temperature=0.6, base_pos=128, prompt_length=128, generated_ids=32,
                   sampler_dtype="float32", vocab=151936)
        for change in (dict(top_k=50), dict(top_p=0.9), dict(seed=41), dict(sampler_dtype="bfloat16"),
                       dict(vocab=16), dict(base_pos=127), dict(generated_ids=0)):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "bounded sampling"):
                check_repo.check_checkpoint(path, {**row, **change})

    def test_variant_and_gate_requests(self):
        path = self.root / "qwen3_5_generate_p32_n32_w000000000000.json"
        with self.assertRaisesRegex(ValueError, "weight ID"):
            check_repo.check_checkpoint(path, dict(self.result, kernel=path.stem))
        for bad in (0, None, 0.5, True):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "inline gate"):
                check_repo.check_checkpoint(self.path, dict(self.result, case="gates_request", inline_gate_layers=bad))

    def test_quantized_head_layout(self):
        path = self.root / "qwen3_5_q4g64_generate_p32_n32.json"
        row = dict(self.result, kernel=path.stem)
        fmt = dict(bits=4, group_size=64, mode="affine", key_heads=16, value_heads=32)
        for change in (None, {}, dict(fmt, mode="mxfp4"), dict(fmt, bits=8),
                       dict(fmt, group_size=32), dict(fmt, key_heads=0), dict(fmt, value_heads=16)):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "projection format"):
                check_repo.check_checkpoint(path, dict(row, projection_format=change))

    def test_fp8_decode_only_changes_the_decoder(self):
        path = self.root / "qwen4_l0_r1_block_fp8_vector_vs_scalar.json"
        row = dict(self.result, schema="metalinfer-qwen4.v1", kernel=path.stem, case="fp8_decode",
                   rows=1, experts=256, top_k=2, routing="direct", layers=1,
                   vectorized=True, baseline_vectorized=False,
                   routes={"0": dict(expert_ids=[[4, 1]], active_experts=[1, 4])})
        for change in (dict(vectorized=1), dict(baseline_vectorized=True), dict(rows=2), dict(experts=4),
                       dict(layers=2), dict(top_k=1), dict(case="projection"), dict(routing="none"),
                       dict(routes={"0": dict(expert_ids=[[4, 1]], active_experts=[1, 3])})):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "FP8"):
                check_repo.check_checkpoint(path, {**row, **change})

    def test_routed_and_mps_provenance(self):
        sweep = dict(case="routed", routing="direct", rows=8, experts=160, top_k=16,
                     schema="metalinfer-minicpm5-moe.v1", layers=[1, 2], routed_scaling_factor=3.66,
                     checkpoint_sha256={"layer_1": "a"*64, "layer_2": "b"*64})
        for change in ({"layers": []}, {"layers": [1, 3]}, {"layers": [1, 1]}, {"layer": 1},
                       {"routed_scaling_factor": 0}, {"routed_scaling_factor": float("nan")},
                       {"baseline_routing": "direct"}, {"baseline_routing": "shared"},
                       {"vectorized": True}, {"baseline_vectorized": False},
                       {"schema": "metalinfer-qwen4.v1"}, {"reference_expansion": "selected_for_parity"},
                       {"schema": "metalinfer-qwen4.v1", "reference_expansion": "selected_for_parity"}):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "routed expert"):
                check_repo.check_checkpoint(self.path, {**self.result, **sweep, **change})
        for values, reason in (
            (dict(case="routed", routing="shared", rows=1, experts=256, top_k=8, layer=39),
             "routed expert"),
            (dict(case="mps_projection", backend="torch_mps", mode="linear", weights=["unhashed"]),
             "MPS projection"),
        ):
            with self.subTest(values=values), self.assertRaisesRegex(ValueError, reason):
                check_repo.check_checkpoint(self.path, {**self.result, **values})

    def test_indexed_encoder_requires_weight_and_frequency_hashes(self):
        row = dict(self.result, schema="metalinfer-mflux.v1", case="text_qkv_attention",
                   rms_eps=1e-6, layer=0, rows=1024)
        for field, value in (("layer", -1), ("rows", 0), ("rms_eps", 1e-5),
                             ("case", "text_qk"), ("case", "text_mlp"), ("case", "ignored")):
            with self.subTest(field=field, value=value), self.assertRaisesRegex(ValueError, "encoder"):
                check_repo.check_checkpoint(self.path, {**row, field: value})


if __name__ == "__main__":
    unittest.main()
