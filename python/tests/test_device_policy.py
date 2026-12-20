from functools import partial
import json
from pathlib import Path
import re
import unittest
from unittest.mock import patch

from metalinfer import _projections as proj, device


class TestDevicePolicy(unittest.TestCase):
    def setUp(self):
        arch = patch.object(device, "architecture", return_value=device.G17D)
        self.arch = arch.start()
        self.addCleanup(arch.stop)
        self.version = device.MLX_VERSION

    def test_gdn_prefill(self):
        for length in (128, 1024, 2048):
            self.assertEqual(device.gdn_prefill_lanes(1, length, 16, 32, self.version, fp32=True), 8)
        for length, fp32, version in ((512, True, self.version), (128, False, self.version), (128, True, "other")):
            self.assertEqual(device.gdn_prefill_lanes(1, length, 16, 32, version, fp32=fp32), 4)

    def test_qsa_indexer_and_mask(self):
        select = partial(device.qsa_indexer_mpp, compression=4, first_query=0)
        self.assertFalse(select(128, 128, "auto", self.version))
        self.assertTrue(select(128, 128, "mpp", self.version))
        self.assertFalse(select(512, 128, "auto", self.version, compression=2))
        self.assertFalse(select(512, 128, "auto", self.version, first_query=1))
        self.assertTrue(select(512, 128, "auto", self.version))
        self.assertFalse(select(512, 128, "simd", self.version))
        self.assertFalse(select(511, 128, "mpp", self.version))
        self.assertEqual(device.qsa_mask_groups(32768), 32)
        self.arch.return_value = ""
        self.assertFalse(select(512, 128, "auto", self.version))
        self.assertTrue(select(512, 128, "mpp", "other"))
        self.assertEqual(device.qsa_mask_groups(32768), 8)

    def test_qsa_decode_rounding_boundaries(self):
        select = partial(device.qsa_attention_splits, hq=16, hk=2, scale=0.0625, mlx_version=self.version,
                         on_gpu=True, masked=False)
        for n, dense, masked in (
            (1023, None, None), (1024, 128, None), (2047, 128, None), (2048, 128, 128),
            (16383, 128, 128), (16384, None, 512), (65535, None, 512), (65536, None, 1024),
            (131072, None, 1024), (131073, None, None),
        ):
            self.assertEqual(select(n), dense, n)
            self.assertEqual(select(n, masked=True), masked, n)
        for options in (dict(hq=8), dict(scale=0.05), dict(on_gpu=False), dict(mlx_version="other")):
            self.assertIsNone(select(2048, **options))
        self.assertFalse(device.qsa_fused_rotation(self.version, on_gpu=False))

    def test_moe_precision_and_routing(self):
        dot = partial(device.moe_fused_dot, experts=384, top_k=8, bits=4, group_size=16, k=4608, n_out=4608,
                      mlx_version=self.version, shared=True, bf16=True)
        self.assertTrue(dot(6))
        self.assertTrue(dot(16, k=2304))
        self.assertFalse(dot(4))
        self.assertFalse(dot(8, experts=64))
        for options in (dict(bf16=False), dict(shared=False), dict(group_size=32), dict(mlx_version="other")):
            self.assertFalse(dot(8, **options))
        for experts, top_k, fp8 in ((160, 16, False), (256, 8, True)):
            bank = partial(device.moe_shared_bank, (experts, 512, 2048), (8, top_k), self.version)
            self.assertTrue(bank(fp8=fp8))
            self.assertFalse(bank(fp8=not fp8))

    def test_prefill_and_greedy(self):
        self.assertTrue(device.project_qk_mpp(1, 2048, 5120, 64, 8, 128, self.version))
        self.assertFalse(device.project_qk_mpp(1, 2048, 4096, 32, 8, 128, self.version))
        self.assertTrue(device.hyper_mix_mpp(128, self.version, on_gpu=True))
        self.assertFalse(device.hyper_mix_mpp(64, self.version, on_gpu=True))
        self.assertFalse(device.hyper_mix_mpp(128, self.version, on_gpu=False))
        screen = partial(device.greedy_screen, mlx_version=self.version, on_gpu=True)
        self.assertEqual(screen((151936, 2048), "auto"), (5, True))
        self.assertIsNone(screen((151936, 2048), "full"))
        self.assertIsNone(screen((4096, 1024), "auto"))
        self.assertEqual(screen((4096, 1024), "screen"), (4, False))
        self.assertIsNone(screen((4096, 1024), "screen", on_gpu=False))

    def test_sampler_version_scope(self):
        self.assertEqual(device.topk_selection(1, 131072, 40, 0.95, self.version, fp32=True), "parallel")
        self.assertEqual(device.topk_selection(1, 131072, 40, 0.95, "other", fp32=True), "fused")
        self.assertEqual(device.topk_selection(1, 130560, None, 0.95, "other", fp32=False), "full")
        self.arch.return_value = "other"
        self.assertEqual(device.topk_selection(1, 131072, 40, 0.95, self.version, fp32=True), "full")

    def test_m4_device_and_version_boundaries(self):
        self.arch.return_value = device.G16G
        paged = partial(device.paged_splits, (1, 8, 256), (64, 16, 2, 256), 512)
        sampling = partial(device.topk_selection, 1, 151936, 40, 0.95, fp32=True)
        for name, version in (("Apple M4 Pro", self.version), ("Apple M4 Max", self.version),
                              ("unknown", self.version), ("Apple M4", "other")):
            with patch.object(device, "device_name", return_value=name):
                self.assertEqual(paged(version), 1)
                self.assertEqual(sampling(version), "full")
        with patch.object(device, "device_name", return_value="Apple M4"):
            self.assertEqual(paged(self.version), 4)
            self.assertEqual(sampling(self.version), "parallel")
            self.assertEqual(sampling(self.version, fp32=False), "full")
            self.assertEqual(device.paged_splits((1, 8, 256), (64, 8, 2, 256), 1024, self.version), 1)
            self.assertEqual(device.paged_splits((1, 8, 256), (64, 16, 2, 256), 511, self.version), 1)
            for args in ((2, 151936, 40, 0.95), (1, 151937, 40, 0.95), (1, 151936, 40, 0.9),
                         (1, 151936, 50, 0.95), (1, 151936, None, 0.95)):
                self.assertEqual(device.topk_selection(*args, self.version, fp32=True), "full")

    def test_m4_topk_receipts(self):
        self.arch.return_value = device.G16G
        file = Path(__file__).resolve().parents[2] / "evidence" / "receipts" / "topk-adaptive-g16g.json"
        winners = {row["kernel"]: row for row in json.loads(file.read_bytes())["results"]
                   if row["recommendation"] == "candidate" and row["architecture"] == device.G16G
                   and row["device"] == "Apple M4" and row["mlx_version"] == self.version}
        with patch.object(device, "device_name", return_value="Apple M4"):
            for vocab in device._M4_TOPK_VOCABS:
                for (k, p), mode in device._M4_TOPK_MODES.items():
                    row = winners[f"adaptive_r1_v{vocab}_k{k}_p{p}"]
                    self.assertIn(f"R=1, V={vocab}, T=0.7, top_k={k}, top_p={p}, F32", row["shape"])
                    self.assertEqual(row["baseline"], "sample_topkp_gpu full")
                    self.assertEqual(row["candidate"], "sample_topkp_gpu " + mode)
                    self.assertEqual(device.topk_selection(1, vocab, k, p, self.version, fp32=True), mode)

    def receipt(self, stem, expected="candidate"):
        path = Path(__file__).resolve().parents[2] / "evidence" / "receipts" / (stem + ".json")
        record = json.loads(path.read_bytes())
        self.assertEqual((record["architecture"], record["mlx_version"], record["recommendation"]),
                         (device.G17D, self.version, expected), stem)
        return record

    def test_encoder_layout_receipts(self):
        for entry in proj._G17D["encoder_stripes"]:
            k, n = entry["k"], entry["n"]
            family = {4096: "mflux", 5120: "h3"}[k]
            for rows in entry["rows"]:
                record = self.receipt(f"{family}_l0_text_mlp_tiles_r{rows}")
                self.assertIn(f"R={rows}, W={k}, FFN={n}, BF16", record["shape"])
                self.assertEqual(record["baseline"], "MetalInfer MPP, one input row tile per stripe")
                self.assertEqual(proj.swiglu_stripe(rows, n, k), rows // proj.MPP_TILE[0])
        for family, rows, width, heads in (("mflux", 4096, 4096, 32), ("h3", 2048, 5120, 64), ("h3", 4096, 5120, 64)):
            record = self.receipt(f"{family}_l0_text_project_steps_r{rows}")
            self.assertIn(f"R={rows}, W={width}, heads={heads}/8, D=128, BF16", record["shape"])
            self.assertTrue(device.project_qk_mpp(1, rows, width, heads, 8, 128, self.version))

    def test_gdn_and_qsa_receipts(self):
        for rows in (128, 1024, 2048):
            record = self.receipt(f"qwen4_all30_r{rows}_gdn_recurrence")
            self.assertIn(f"R={rows},", record["shape"])
            self.assertIn("Hk=16, Hv=32, FP32 Q/K and state, eight lanes per state row", record["shape"])
            self.assertEqual(device.gdn_prefill_lanes(1, rows, 16, 32, self.version, fp32=True), 8)
        for rows in device._QSA_INDEXER_ROWS:
            record = self.receipt(f"qwen4_l3_r{rows}_indexer")
            self.assertIn(f"R={rows},", record["shape"])
            self.assertIn(f"with {rows // 4} pooled keys", record["shape"])
            self.assertTrue(device.qsa_indexer_mpp(rows, rows // 4, "auto", self.version, compression=4, first_query=0))
        for masked, lengths in ((False, (1024, 16383, 16384, 65536)), (True, (2048, 16384, 65536, 131072))):
            for n in lengths:
                layers = "l3" if n == 131072 else "all10"
                suffix = "_mask_k512" if masked else ""
                use_stock = not masked and n >= 16384
                record = self.receipt(f"qwen4_{layers}_r{n}_attention{suffix}",
                                      "inconclusive" if use_stock else "candidate")
                parts = device.qsa_attention_splits(n, 16, 2, 0.0625, self.version, masked=masked, on_gpu=True)
                self.assertEqual(parts is None, use_stock)
                self.assertIn(f"R={n},", record["shape"])
                self.assertIn(f"16:2 SDPA with {device.qsa_splits(n)} splits", record["shape"])

    def test_expert_routing_receipts(self):
        for model, suffix, fp8 in (("minicpm5_moe_all27", "", False), ("qwen4_all40", "_vector", True)):
            for pattern in ("correlated", "independent"):
                row = self.receipt(f"{model}_r8_routed_{pattern}_shared{suffix}_vs_direct")
                self.assertEqual((row["routing"], row["baseline_routing"]), ("shared", "direct"))
                if fp8:
                    self.assertTrue(row["vectorized"])
                    self.assertFalse(row["baseline_vectorized"])
                self.assertTrue(device.moe_shared_bank((row["experts"], 512, 2048), (row["rows"], row["top_k"]),
                                                       self.version, fp8=fp8))
        for n in (6, 8, 12, 16):
            row = self.receipt(f"inkling2_l0_r{n}_correlated_shared_dot")
            self.assertIn(f"R={n}, E=384,", row["shape"])
            self.assertIn("top_k=8, 4608 x 2304, NVFP4 g16", row["shape"])
            self.assertIn("separate FP4 products", row["baseline"])
            self.assertTrue(device.moe_fused_dot(n, 8, 4, 16, 4608, 4608, self.version,
                                                 experts=384, shared=True, bf16=True))

    def test_greedy_layout_receipts(self):
        layouts = set()
        for stem in ("qwen3_head_p128", "qwen3_5_head_p128", "minicpm_ocr_text_head_p128",
                     "minicpm5_2b_head_p128", "qwen3_asr_text_head_p128_grouped", "qwen4_r8_head"):
            row = self.receipt(stem)
            match = re.search(r"V=(\d+), H=(\d+)", row["shape"])
            self.assertIsNotNone(match, stem)
            shape = tuple(map(int, match.groups()))
            layouts.add(shape)
            selection = device.greedy_screen(shape, "auto", self.version, on_gpu=True)
            self.assertEqual(selection[1], stem.endswith("_grouped"))
        self.assertEqual(layouts, device._GREEDY_LAYOUTS)
