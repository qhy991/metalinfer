import json
from pathlib import Path
import shutil
import subprocess
import sys
import unittest
from unittest.mock import patch

from metalinfer import _contracts, _projections as proj, device, read_gpu_source, read_include


ROOT = Path(__file__).resolve().parents[2]


class TestContracts(unittest.TestCase):
    @unittest.skipUnless(sys.platform == "darwin" and shutil.which("cargo"), "needs native Metal and Cargo")
    def test_native_descriptors(self):
        native = json.loads(subprocess.check_output(
            ["cargo", "run", "--locked", "--quiet", "-p", "metalinfer-bench", "--example", "contract_probe"],
            cwd=ROOT,
        ))

        def compare(plan, descriptor):
            actual = plan._asdict()
            actual.pop("source_name")
            source = descriptor.pop("source")
            self.assertEqual(read_gpu_source(plan.body), source)
            header = actual.pop("header")
            if plan.name in ("qsa_dense_sdpa_pass1", "qsa_masked_sdpa_pass1", "qsa_sdpa_pass2_gate"):
                header = read_include("limits.h") + "\n" + header
            self.assertEqual(header, descriptor.pop("header"))
            actual["fp_contract_off"] = "#pragma clang fp contract(off)" in (plan.header + source)
            actual.update(atomic_outputs=False, init_value=None)
            actual["bindings"] = [name + suffix for name, suffix in plan.input_bindings]
            actual["bindings"].extend(o.name for o in plan.outputs)
            if plan.name.startswith(("moe_swiglu_scaled_", "attn_res_")):
                actual["name"] = plan.source_name
            self.assertEqual(actual.keys(), descriptor.keys())
            for field, value in actual.items():
                self.assertEqual(json.dumps(value), json.dumps(descriptor[field]), field)

        bf = "bfloat"
        config = (("ROWS", 5), ("WIDTH", 257), ("SLOTS", 6), ("GATE_SLOT", 2),
                  ("SHIFT_SLOT", 3), ("SCALE_SLOT", 4))
        sample, argmax = _contracts.sample_gumbel(3, 4097, "float", "uint")
        dense, _ = _contracts.qsa_attention(16, 2, 128, False, bf, "float")
        masked, merge = _contracts.qsa_attention(16, 2, 512, True, bf, "float")
        cases = {
            "gdn_prefill": _contracts.gated_delta_prefill(1, 128, 16, 32, 8, bf, "float"),
            "qsa_mask": _contracts.qsa_mask(3, 32768, 512, 2, device.qsa_mask_groups(32768), "bool"),
            "qsa_mpp": _contracts.qsa_indexer(512, 128, True, "float"),
            "qsa_simd": _contracts.qsa_indexer(35, 17, False, "float"),
            "qsa_qk": _contracts.qsa_prep(21, 16, 2, bf),
            "qsa_decode": _contracts.qsa_decode_scores(157, "float"),
            "qsa_dense": dense, "qsa_masked": masked, "qsa_merge": merge,
            "expert_bf16": proj.expert_projection(8, 16, 2048, 512, None, bf, swiglu=True, fp8=False, vectorized=False),
            "expert_down": proj.expert_projection(8, 16, 512, 2048, 45, bf, swiglu=False, fp8=False, vectorized=False),
            "fp8_vector": proj.expert_projection(8, 8, 2048, 512, 42, bf, swiglu=True, fp8=True, vectorized=True),
            "fp8_scalar": proj.expert_projection(8, 8, 512, 2048, None, bf, swiglu=False, fp8=True, vectorized=False),
            "quantize": _contracts.h3_quantize(5, 257, "int8_t", "float"),
            "adaln": _contracts.h3_adaln(config, False, bf, "int8_t", "float"),
            "adaln_int8": _contracts.h3_adaln(config, True, bf, "int8_t", "float"),
            "qkv_coop": _contracts.h3_qkv("h3_qkv_rope_bf16_coop", 3, 7, 10, False, bf),
            "qkv_simd": _contracts.h3_qkv("h3_qkv_rope_bf16_simd", 3, 7, 16, True, bf),
            "moe": _contracts.moe_swiglu_scaled((64, 1152), bf, True, vectorize=True),
            "moe_tail": _contracts.moe_swiglu_scaled((7, 38), "float", False, vectorize=False),
            "conv": _contracts.causal_depthwise_conv(17, 33, bf),
            "mix": _contracts.attn_res((1, 5, 2304), 3, 2, True, "float"),
            "sample": sample, "argmax": argmax,
            "wide": proj.wide_gemv(3, 512, 19, bf, 4, 2),
            "router": proj.multirow_gemv(3, 512, 19, "float", router16=True),
            "routed": proj.multirow_gemv(5, 128, 32, bf, cuts=(4, 16, 28)),
            "uneven": proj.multirow_gemv(5, 128, 32, "float", cuts=(4, 13, 28)),
            "gdn": proj.gdn_input_gemv(2048, 16, 32, bf),
            "swiglu": proj.swiglu_gemv((3, 2048), 512, bf, proj.swiglu_tm(512, 2048)),
            "mpp": proj.mpp_swiglu_gemm((1024, 4096), 12288, bf, proj.swiglu_stripe(1024, 12288, 4096)),
            "pack": proj.lossless_pack(24, 256, False, "uint"),
            "pair": proj.lossless_pack(24, 256, True, "uint"),
            "shared_pack": proj.lossless_pack(24, 256, True, "uint", "uint8_t"),
            "compact": proj.lossless_compact(256, 96, True, 13, "uint", bf),
            "shared": proj.lossless_gemv((3, 2048), 512, bf, True, *proj.lossless_geometry(512, 2048, True), shared=True),
            "lossless": proj.lossless_gemv((5, 128), 65536, bf, False, *proj.lossless_geometry(65536, 128, False)),
        }
        for n, k in ((1, 1), (15, 64), (13, 65), (8, 128), (4095, 256), (4096, 256)):
            cases[f"dense_{n}_{k}"] = proj.multirow_gemv(4, k, n, bf)
        self.assertEqual(cases.keys(), native["cases"].keys())
        for name, plan in cases.items():
            with self.subTest(name=name):
                compare(plan, native["cases"][name])
        for args, passes in native["paged"]:
            with self.subTest(args=args):
                plan = _contracts.paged_decode(*args, "float")
                self.assertEqual(len(plan), len(passes))
                for stage, descriptor in zip(plan, passes, strict=True):
                    compare(stage, descriptor)

    def test_paged_auto_requires_a_paired_win(self):
        for arch, chip, policy, files in (
            (device.G17D, "Apple M5 Ultra", device._PAGED_SPLITS_G17D, ("paged-g17d", "paged-lengths-g17d")),
            (device.G16G, "Apple M4", device._PAGED_SPLITS_G16G, ("paged-g16g",)),
        ):
            qualified = {}
            for stem in files:
                profile = json.loads((ROOT / "evidence" / "receipts" / (stem + ".json")).read_bytes())
                for row in profile["results"]:
                    if (row["architecture"] == arch and row["device"] == chip
                            and row["mlx_version"] == device.MLX_VERSION and row["recommendation"] == "candidate"
                            and row["baseline"] == "metalinfer.paged_attention_decode (splits=1)"
                            and "block_size=16" in row["shape"] and "BF16" in row["shape"]):
                        qualified[row["kernel"]] = row["candidate"]
            with patch.object(device, "architecture", return_value=arch), patch.object(device, "device_name", return_value=chip):
                for (b, hq, hk, d, length), splits in policy.items():
                    name = f"paged_b{b}_h{hq}_kv{hk}_d{d}_l{length}_s{splits}_vs_single"
                    self.assertEqual(qualified.get(name), f"metalinfer.paged_attention_decode (splits={splits})", name)
                    self.assertEqual(device.paged_splits((b, hq, d), (1, 16, hk, d), length // 16,
                                                         device.MLX_VERSION), splits)

    def test_paged_auto_fallback(self):
        for arch, version, page_size, capacity in (
            ("", "0.32.5", 16, 8192),
            ("applegpu_g14g", "0.32.5", 16, 8192),
            ("applegpu_g17d", "other", 16, 8192),
            ("applegpu_g17d", "0.32.5", 8, 8192),
            ("applegpu_g17d", "0.32.5", 16, 128),
        ):
            with self.subTest(arch=arch, version=version, page_size=page_size, capacity=capacity), \
                    patch("metalinfer.device.architecture", return_value=arch):
                self.assertEqual(device.paged_splits((1, 8, 256), (4, page_size, 2, 256),
                                                     capacity // page_size, version), 1)
