"""Optional integration checks against stock MLX-LM. No downloaded weights."""
from importlib.util import find_spec
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch
import unittest

import mlx.core as mx

if find_spec("mlx_lm"):
    import mlx.nn as nn
    import mlx_lm
    from mlx.utils import tree_flatten
    from mlx_lm.models.cache import ArraysCache
    from mlx_lm.models.qwen3_5 import Model, ModelArgs
    from metalinfer import mlx_lm as adapter


@unittest.skipUnless(find_spec("mlx_lm"), "requires the optional mlx-lm package")
class TestMLXLM(unittest.TestCase):
    def setUp(self):
        if (mlx_lm.__version__, mx.__version__) != ("0.32.2", "0.32.5"):
            self.skipTest("requires the qualified MLX-LM and MLX versions")
        mx.random.seed(27)
        args = ModelArgs(model_type="qwen3_5", text_config=dict(
            model_type="qwen3_5_text", vocab_size=128, hidden_size=128, intermediate_size=256,
            num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1,
            full_attention_interval=2, head_dim=64, linear_num_key_heads=16,
            linear_num_value_heads=16, linear_key_head_dim=128, linear_value_head_dim=128,
            tie_word_embeddings=True,
        ))
        self.model = Model(args)
        self.model.set_dtype(mx.bfloat16)
        self.model.eval()
        self.gdn = self.model.layers[0].linear_attn

    def view(self, model=None, **options):
        with patch("metalinfer.device.architecture", return_value="applegpu_g17d"):
            return adapter.optimize(self.model if model is None else model, **options)

    def test_request_gate_can_be_repeated(self):
        tools = str(Path(__file__).resolve().parents[2] / "tools")
        with patch.object(sys, "path", [tools, *sys.path]):
            import bench_mlx_lm

        candidate, reference, gate, *_ = bench_mlx_lm._request_case(
            self.model, self.view(), mx.arange(4), 3, sampled=False)
        self.assertEqual(gate(), gate())
        self.assertEqual(candidate(), reference())
        with patch.object(bench_mlx_lm, "generate_step", return_value=[(-1, None)] * 3):
            with self.assertRaisesRegex(ValueError, "generated IDs"):
                gate()

    def test_request_probes_without_layer_substitutions(self):
        from types import SimpleNamespace

        tools = str(Path(__file__).resolve().parents[2] / "tools")
        with patch.object(sys, "path", [tools, *sys.path]):
            import bench_mlx_lm

        args = SimpleNamespace(case="generate", model=None, text_backbone=None, only=None,
                               prompt=4, prefix_length=3, top_k=20, top_p=0.95)
        with patch("metalinfer.device.architecture", return_value="applegpu_g16g"), \
                patch("metalinfer.device.device_name", return_value="Apple M4"), \
                patch.object(bench_mlx_lm, "_fingerprint", return_value={}), \
                patch.object(bench_mlx_lm, "_local_config", return_value=({}, None)), \
                patch.object(bench_mlx_lm, "_load", return_value=self.model):
            with self.assertRaisesRegex(ValueError, "applegpu_g16g"):
                bench_mlx_lm._prepare(args)
            args.case = "sampled"
            with self.assertRaisesRegex(ValueError, "no qualified sampler"):
                bench_mlx_lm._prepare(args)
            self.model.model.embed_tokens.weight = mx.zeros((151936, 128), mx.bfloat16)
            for args.case in ("sampled", "prefix", "prefix_extend"):
                with self.subTest(case=args.case):
                    self.assertTrue(callable(bench_mlx_lm._prepare(args)))
            with patch.object(mx, "default_device", return_value=mx.cpu):
                with self.assertRaisesRegex(ValueError, "GPU"):
                    bench_mlx_lm._prepare(args)
            with patch.object(mlx_lm, "__version__", "other"):
                with self.assertRaisesRegex(ValueError, "mlx-lm=="):
                    bench_mlx_lm._prepare(args)

    def test_text_request_clocks_exclude_warmup_and_gate(self):
        from tokenizers import Tokenizer, models

        tools = str(Path(__file__).resolve().parents[2] / "tools")
        with patch.object(sys, "path", [tools, *sys.path]):
            import bench_mlx_lm

        tokenizer = Tokenizer(models.WordLevel({"hello": 0, "world": 1}))
        phases = {}
        candidate, reference, gate, *_ = bench_mlx_lm._request_case(
            self.model, self.model, mx.array([0]), 3, sampled=False, text=(tokenizer, "hello"), phases=phases)
        self.assertEqual(candidate(), reference())
        self.assertIn("identical decoded text", gate())
        with patch.object(bench_mlx_lm, "perf_counter_ns", side_effect=(0, 1000, 4000, 5000, 7000, 11000)):
            self.assertEqual(candidate(), reference())
        self.assertEqual(phases["first_id_us"], {"candidate": [1.], "baseline": [2.]})
        self.assertEqual(phases["emission_us"], {"candidate": [3.], "baseline": [4.]})

    def test_nucleus_requests(self):
        tools = str(Path(__file__).resolve().parents[2] / "tools")
        with patch.object(sys, "path", [tools, *sys.path]):
            import bench_mlx_lm

        for case in ("nucleus", "nucleus_request"):
            candidate, reference, gate, *_ = bench_mlx_lm._cases(
                self.model, self.view(), mx.arange(4), case, 3)
            self.assertTrue(gate())
            if case == "nucleus":
                self.assertEqual(candidate().item(), reference().item())
            else:
                self.assertEqual(candidate(), reference())

    def test_bounded_request_uses_the_same_sampling_settings(self):
        tools = str(Path(__file__).resolve().parents[2] / "tools")
        with patch.object(sys, "path", [tools, *sys.path]):
            import bench_mlx_lm

        candidate, reference, gate, *_ = bench_mlx_lm._cases(
            self.model, self.view(), mx.arange(4), "sampled", 3, top_k=64, top_p=0.9)
        with patch.object(bench_mlx_lm, "make_sampler", wraps=adapter.make_sampler) as sampler:
            self.assertTrue(gate())
            self.assertEqual(candidate(), reference())
            self.assertEqual({c.kwargs["selection"] for c in sampler.call_args_list}, {"full", "auto"})
            for call in sampler.call_args_list:
                self.assertEqual((call.kwargs["top_k"], call.kwargs["top_p"]), (64, 0.9))

    def test_inspect_model(self):
        with patch("metalinfer.device.architecture", return_value="applegpu_g17d"):
            with patch.object(mx, "eval", side_effect=AssertionError):
                plan = adapter.inspect_model(self.model)
            self.assertEqual(plan, adapter.InferencePlan(2, (0,), ()))
            self.assertIs(self.model.layers[0].linear_attn, self.gdn)
            self.assertIn("disabled", adapter.inspect_model(self.model, gdn=False, swiglu=False).reason)
            self.assertIn("already", adapter.inspect_model(self.view()).reason)
            self.assertIn("unsupported", adapter.inspect_model(self.gdn).reason)
            self.model.train()
            self.assertIn("eval", adapter.inspect_model(self.model).reason)
            self.model.eval()
            with patch.dict("os.environ", MLX_GDN_PACKED="0"):
                self.assertIn("MLX_GDN_PACKED", adapter.inspect_model(self.model).reason)
        with patch("metalinfer.device.architecture", return_value="other"):
            self.assertIn("other", adapter.inspect_model(self.model).reason)

    def test_inference_view(self):
        original = self.model.layers[0]
        n = self.view()
        self.assertIsNot(self.model, n)
        self.assertIs(n, self.view(n))
        self.assertIs(self.model.layers[0], original)
        self.assertIs(self.gdn, original.linear_attn)
        self.assertIsNot(n.layers[0], original)
        self.assertIs(n.layers[1], self.model.layers[1])
        before = tree_flatten(self.model.parameters())
        after = tree_flatten(n.parameters())
        self.assertEqual(len(before), len(after))
        for (a, x), (b, y) in zip(before, after):
            self.assertEqual(a, b)
            self.assertIs(x, y)
        cache = self.model.make_cache()
        fast_cache = n.make_cache()
        with patch.object(adapter, "gdn_decode_step", wraps=adapter.gdn_decode_step) as step, \
             patch.object(adapter, "gdn_prefill_inputs", wraps=adapter.gdn_prefill_inputs) as prep, \
             patch.object(adapter, "gdn_output", wraps=adapter.gdn_output) as output:
            for length in (1, 2, 19, 1, 1):
                ids = mx.arange(length)[None]
                ref = self.model(ids, cache=cache)
                y = n(ids, cache=fast_cache)
                self.assertTrue(mx.array_equal(ref, y).item())
                for i in range(2):
                    self.assertTrue(mx.array_equal(cache[0][i], fast_cache[0][i]).item())
            self.assertEqual(step.call_count, 3)
            self.assertEqual(prep.call_count, 2)
            self.assertEqual(output.call_count, 2)

    def test_quantized_grouped_gdn_keeps_projections_and_exact_caches(self):
        args = ModelArgs(model_type="qwen3_5", text_config=dict(
            model_type="qwen3_5_text", vocab_size=128, hidden_size=128, intermediate_size=256,
            num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1,
            full_attention_interval=2, head_dim=64, linear_num_key_heads=16,
            linear_num_value_heads=32, linear_key_head_dim=128, linear_value_head_dim=128,
            tie_word_embeddings=True,
        ))
        model = Model(args)
        model.set_dtype(mx.bfloat16)
        model.eval()
        self.assertIs(self.view(model), model)
        nn.quantize(model, bits=4, group_size=64)
        model.eval()
        view = self.view(model, pack=True)
        before, after = model.layers[0].linear_attn, view.layers[0].linear_attn
        self.assertIsNot(before, after)
        for name in ("in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj"):
            self.assertIs(getattr(before, name), getattr(after, name))
        self.assertEqual(adapter.packed_nbytes(view), 0)
        stock, fast = model.make_cache(), view.make_cache()
        for length in (1, 19, 2, 1, 1):
            x = mx.arange(length)[None]
            ref, actual = model(x, cache=stock), view(x, cache=fast)
            self.assertTrue(mx.array_equal(ref, actual).item())
            for i in range(2):
                self.assertTrue(mx.array_equal(stock[0][i], fast[0][i]).item())
        before.in_proj_z = nn.QuantizedLinear(128, 4096, bits=8)
        self.assertIs(self.view(model), model)

    def test_grouped_fp32_recurrence(self):
        from mlx_lm.models.gated_delta import gated_delta_kernel
        from metalinfer import gated_delta_prefill
        for n in (1, 17, 128, 1024, 2048):
            q, k = (mx.random.normal((1, n, 16, 128)) * 0.05 for _ in range(2))
            v = mx.random.normal((1, n, 32, 128)).astype(mx.bfloat16)
            g = mx.random.uniform(0.8, 1.0, shape=(1, n, 32))
            beta = mx.random.uniform(shape=g.shape).astype(mx.bfloat16)
            state = mx.random.normal((1, 32, 128, 128))
            ref, final = gated_delta_kernel(q, k, v, g, beta, state)
            for lanes in (None, 8):
                got, end = gated_delta_prefill(q, k, v, g, beta, state, lanes=lanes)
                self.assertTrue(mx.array_equal(got, ref.astype(mx.bfloat16)).item())
                self.assertTrue(mx.array_equal(end, final).item())

    def test_stock_fallback(self):
        n = self.view(self.model.language_model)
        fast = n.layers[0].linear_attn
        with patch.object(adapter, "gdn_decode_step", side_effect=AssertionError), \
             patch.object(adapter, "gdn_prefill_inputs", side_effect=AssertionError):
            for batch, mask, padding, lengths in ((2, None, None, None),
                                                   (1, mx.array([[False, True]]), None, None),
                                                   (1, None, [1], None),
                                                   (1, None, None, [1])):
                x = mx.random.normal((batch, 2, 128)).astype(mx.bfloat16)
                a, b = ArraysCache(2, padding), ArraysCache(2, padding)
                if lengths:
                    a.prepare(lengths)
                    b.prepare(lengths)
                y, z = self.gdn(x, mask, a), fast(x, mask, b)
                self.assertTrue(mx.array_equal(y, z).item())
                for (_, s), (_, t) in zip(tree_flatten(a.state), tree_flatten(b.state)):
                    if s is not None:
                        self.assertTrue(mx.array_equal(s, t).item())
            self.assertTrue(mx.array_equal(fast(x), self.gdn(x)).item())

    def test_unsupported(self):
        self.assertIs(self.view(gdn=False), self.model)
        with patch("metalinfer.device.architecture", return_value="unqualified"):
            self.assertIs(adapter.optimize(self.model), self.model)
        with patch.dict("os.environ", MLX_GDN_PACKED="0"):
            self.assertIs(self.view(), self.model)
        self.model.train()
        self.assertIs(self.view(), self.model)
        self.model.eval()
        self.gdn.sharding_group = object()
        self.assertIs(self.view(), self.model)
        self.gdn.sharding_group = None
        self.gdn.in_proj_z.weight = self.gdn.in_proj_z.weight.astype(mx.float16)
        self.assertIs(self.view(), self.model)

    def test_dense_projection_view(self):
        for cls, width, size in ((adapter.qwen3.MLP, 1024, 3072), (adapter.qwen3_5.MLP, 1024, 3584),
                                 (adapter.qwen3.MLP, 2048, 6144)):
            with self.subTest(size=size):
                stock = cls(width, size)
                stock.set_dtype(mx.bfloat16)
                stock.eval()
                fast = adapter._dense_type(stock)(stock)
                self.assertIsNotNone(fast)
                self.assertIs(fast.gate_proj, stock.gate_proj)
                self.assertIs(fast.down_proj, stock.down_proj)
                self.assertIsNone(adapter._dense_type(fast))
                with patch.object(adapter, "swiglu_gemv", wraps=adapter.swiglu_gemv) as project:
                    for shape in ((1, 1, width), (1, 3, width), (2, 1, width), (1, width)):
                        x = mx.random.normal(shape).astype(mx.bfloat16)
                        self.assertTrue(mx.array_equal(fast(x), stock(x)).item())
                    self.assertEqual(project.call_count, 1)
                stock.up_proj.weight = stock.up_proj.weight.astype(mx.float16)
                self.assertIsNone(adapter._dense_type(stock))

    def test_greedy_head_follows_the_saved_output_projection(self):
        import mlx.nn as nn

        ids = mx.array([[1, 2, 3]])
        text = self.model.language_model
        for tied in (True, False):
            if not tied:
                text.args.tie_word_embeddings = False
                text.lm_head = nn.Linear(128, 128, bias=False)
                text.lm_head.set_dtype(mx.bfloat16)
                self.model.eval()
            head = adapter.make_greedy_head(self.model)
            hidden = self.model.model(ids)[:, -1:]
            expected = mx.argmax(self.model(ids)[:, -1:], axis=-1)
            self.assertTrue(mx.array_equal(head(hidden), expected).item())
        text.lm_head = nn.Linear(128, 128, bias=True)
        with self.assertRaisesRegex(ValueError, "bias-free"):
            adapter.make_greedy_head(self.model)
        self.model.train()
        with self.assertRaisesRegex(ValueError, "eval"):
            adapter.make_greedy_head(self.model)

    def test_greedy_head_preserves_explicit_selection(self):
        weight = self.model.model.embed_tokens.weight
        with patch.object(adapter, "GreedyHead") as prepare:
            adapter.make_greedy_head(self.model, implementation="full")
        prepare.assert_called_once_with(weight, implementation="full")

    def test_packed_view_is_opt_in_and_preserves_parameters(self):
        import mlx.nn as nn

        text = self.model.language_model
        self.assertEqual(adapter.packed_nbytes(self.view(pack=True)), 0)
        for tied in (True, False):
            if not tied:
                text.args.tie_word_embeddings = False
                text.lm_head = nn.Linear(128, 128, bias=False)
                text.lm_head.set_dtype(mx.bfloat16)
                self.model.eval()
            direct = self.view()
            with patch.object(adapter, "_can_pack", return_value=True):
                with patch("metalinfer.device.architecture", return_value="applegpu_g17d"), \
                     patch.object(mx, "eval", side_effect=AssertionError):
                    plan = adapter.inspect_model(direct, pack=True)
                self.assertTrue(plan.pack)
                packed = self.view(direct, pack=True)
                with patch("metalinfer.device.architecture", return_value="applegpu_g17d"), \
                     patch.object(mx, "eval", side_effect=AssertionError):
                    shared_plan = adapter.inspect_model(direct, pack="shared")
                shared = self.view(direct, pack="shared")
                self.assertEqual(shared_plan.pack_min_nbytes, shared_plan.pack_max_nbytes)
                self.assertEqual(adapter.packed_nbytes(shared), shared_plan.pack_min_nbytes)
                self.assertLess(adapter.packed_nbytes(shared), adapter.packed_nbytes(packed))
                self.assertIs(shared, self.view(shared, pack="shared"))
                self.assertIs(packed, self.view(packed, pack=True))
                head_only = self.view(gdn=False, swiglu=False, pack=True)
            self.assertIs(head_only.layers[0].linear_attn, self.gdn)
            self.assertEqual(adapter.packed_nbytes(direct), 0)
            self.assertGreater(adapter.packed_nbytes(head_only), 0)
            self.assertGreater(adapter.packed_nbytes(packed), adapter.packed_nbytes(head_only))
            self.assertLessEqual(plan.pack_min_nbytes, adapter.packed_nbytes(packed))
            self.assertGreaterEqual(plan.pack_max_nbytes, adapter.packed_nbytes(packed))
            self.assertIs(adapter._output_weight(self.model), adapter._output_weight(packed))
            for (a, x), (b, y) in zip(tree_flatten(self.model.parameters()),
                                      tree_flatten(packed.parameters()), strict=True):
                self.assertEqual(a, b)
                self.assertIs(x, y)
            ref, cache, shared_cache = self.model.make_cache(), packed.make_cache(), shared.make_cache()
            for length in (7, 1, 1):
                ids = mx.arange(length)[None]
                expected = self.model(ids, cache=ref)
                self.assertTrue(mx.array_equal(packed(ids, cache=cache), expected).item())
                self.assertTrue(mx.array_equal(shared(ids, cache=shared_cache), expected).item())
                for i in range(2):
                    self.assertTrue(mx.array_equal(ref[0][i], cache[0][i]).item())
                    self.assertTrue(mx.array_equal(ref[0][i], shared_cache[0][i]).item())

    def test_invalid_packing_mode(self):
        with self.assertRaisesRegex(ValueError, "pack must be"):
            self.view(pack="other")

    def test_m4_requires_the_complete_opt_in_qwen3_layout(self):
        args = adapter.qwen3.ModelArgs(
            model_type="qwen3", hidden_size=1024, intermediate_size=3072, num_hidden_layers=28,
            num_attention_heads=16, num_key_value_heads=8, head_dim=128, rms_norm_eps=1e-6,
            vocab_size=151936, max_position_embeddings=40960, tie_word_embeddings=True, rope_theta=1e6)
        model = adapter.qwen3.Model(args)
        model.set_dtype(mx.bfloat16)
        model.eval()
        with patch("metalinfer.device.architecture", return_value="applegpu_g16g"), \
                patch("metalinfer.device.device_name", return_value="Apple M4") as name, \
                patch.object(mx, "eval", side_effect=AssertionError):
            plan = adapter.inspect_model(model, pack=True)
            self.assertTrue(plan.pack)
            self.assertEqual(plan.swiglu_layers, tuple(range(28)))
            self.assertGreater(plan.pack_min_nbytes, 0)
            self.assertIs(adapter.optimize(model), model)
            self.assertIs(adapter.optimize(model, pack="shared"), model)
            self.assertIs(adapter.optimize(model, pack=True, swiglu=False), model)
            self.assertIs(adapter.optimize(self.model, pack=True), self.model)
            name.return_value = "Apple M4 Pro"
            self.assertIs(adapter.optimize(model, pack=True), model)
            name.return_value = "Apple M4"
            model.layers[-1].mlp.gate_proj.set_dtype(mx.float16)
            self.assertIs(adapter.optimize(model, pack=True), model)

    def test_load_local_text_and_asr(self):
        cfg = dict(model_type="qwen3", hidden_size=128, num_hidden_layers=1,
                   intermediate_size=256, num_attention_heads=2, num_key_value_heads=1,
                   rms_norm_eps=1e-6, vocab_size=128, max_position_embeddings=2048,
                   head_dim=64, tie_word_embeddings=True, rope_theta=10000.0)
        model = adapter.qwen3.Model(adapter.qwen3.ModelArgs(**cfg))
        model.set_dtype(mx.bfloat16)
        model.eval()
        weights = dict(tree_flatten(model.parameters()))
        ids = mx.array([[4, 2, 27]])
        with TemporaryDirectory() as directory:
            path = Path(directory)
            config, shard = path / "config.json", path / "model.safetensors"
            config.write_text(json.dumps(cfg))
            mx.save_safetensors(str(shard), weights)
            loaded = adapter.load_text_model(path)
            self.assertFalse(loaded.training)
            self.assertTrue(mx.array_equal(loaded(ids), model(ids)).item())
            report = adapter.inspect_local(str(path))
            self.assertEqual(report["total_layers"], 1)
            self.assertEqual(report["pack_min_nbytes"], 0)
            self.assertEqual(report["pack_shared_nbytes"], 0)
            self.assertFalse(report["pack_eligible"])
            self.assertEqual(report["selection_k40_p095"], "full")
            self.assertEqual(report["selection_uncapped_p095_bf16"], "full")
            self.assertEqual(report["selection_uncapped_p095_f32"], "full")
            with self.assertRaises(ValueError):
                adapter.load_text_model(path, backbone="d3")
            with self.assertRaises(ValueError):
                adapter.load_text_model(path, backbone="unknown")
            with self.assertRaisesRegex(ValueError, "local checkpoint"):
                adapter.load_text_model(path / "missing")
            config.write_text(json.dumps(dict(cfg, model_file="untrusted.py")))
            with self.assertRaises(ValueError):
                adapter.load_text_model(path)
            config.write_text(json.dumps(dict(model_type="qwen3_asr", thinker_config={"text_config": cfg})))
            asr = {"thinker." + k: v for k, v in weights.items()}
            asr["thinker.audio.weight"] = mx.ones((1,))
            asr["thinker.lm_head.weight"] = weights["model.embed_tokens.weight"]
            mx.save_safetensors(str(shard), asr)
            loaded = adapter.load_text_model(path)
            self.assertTrue(mx.array_equal(loaded(ids), model(ids)).item())
            self.assertEqual(adapter.inspect_local(path)["text_backbone"], "qwen3-asr")
            asr["thinker.lm_head.weight"] = asr["thinker.lm_head.weight"] + 1
            mx.save_safetensors(str(shard), asr)
            with self.assertRaisesRegex(ValueError, "weights differ"):
                adapter.load_text_model(path, lazy=True)

    def test_substitutions_are_independent(self):
        stock = adapter.qwen3_5.MLP(1024, 3584)
        stock.set_dtype(mx.bfloat16)
        stock.eval()
        self.model.layers[0].mlp = stock
        self.assertIs(self.view(gdn=False, swiglu=False), self.model)
        self.assertIs(self.view(swiglu=False).layers[0].mlp, stock)
        dense = self.view(gdn=False)
        self.assertIs(dense.layers[0].linear_attn, self.gdn)
        self.assertIsNot(dense.layers[0].mlp, stock)
        both = self.view(dense)
        self.assertIsNot(both.layers[0].linear_attn, self.gdn)
        self.assertIs(both.layers[0].mlp, dense.layers[0].mlp)
        self.assertIs(self.view(both), both)
        with patch.object(adapter, "_can_pack", return_value=True):
            upgraded = self.view(both, pack=True)
        self.assertGreater(adapter.packed_nbytes(upgraded), 0)
        mlp = upgraded.layers[0].mlp
        for length in (1, 3):
            x = mx.random.normal((1, length, 1024)).astype(mx.bfloat16)
            self.assertTrue(mx.array_equal(mlp(x), stock(x)).item())
        mlp.train()
        x = x[:, :1]
        with patch.object(adapter.LosslessBF16, "__call__", side_effect=AssertionError):
            self.assertTrue(mx.array_equal(mlp(x), stock(x)).item())

    def test_llama_width_2048(self):
        llama = adapter.llama
        args = llama.ModelArgs(model_type="llama", hidden_size=2048, num_hidden_layers=1,
                               intermediate_size=6144, num_attention_heads=16, head_dim=128,
                               num_key_value_heads=2, rms_norm_eps=1e-6, vocab_size=128)
        m = llama.Model(args)
        m.set_dtype(mx.bfloat16)
        m.eval()
        v = self.view(m)
        self.assertIsNot(m, v)
        self.assertIs(v, self.view(v))
        self.assertIs(v.layers[0].self_attn, m.layers[0].self_attn)
        self.assertIs(m.layers[0].mlp.gate_proj, v.layers[0].mlp.gate_proj)
        with patch.object(adapter, "swiglu_gemv", wraps=adapter.swiglu_gemv) as project:
            for length in (4, 1, 1):
                ids = mx.arange(length)[None]
                self.assertTrue(mx.array_equal(m(ids), v(ids)).item())
            self.assertEqual(project.call_count, 2)
        m.layers[0].mlp.up_proj.bias = mx.zeros((6144,), mx.bfloat16)
        self.assertIs(self.view(m), m)

    def test_prefix_forks_are_independent(self):
        model = self.view()
        ids = mx.arange(17)
        snapshot = adapter.PromptPrefix(model, ids, prefill_step_size=8)
        self.assertEqual(snapshot.length, 17)
        self.assertGreater(snapshot.nbytes, 0)
        left, right = snapshot.fork(), snapshot.fork()
        first = model(mx.array([[23]]), cache=left)
        second = model(mx.array([[31]]), cache=right)
        mx.eval(first, second, [c.state for c in left + right])
        self.assertFalse(mx.array_equal(first, second).item())
        for token, candidate, result in ((23, left, first), (31, right, second)):
            ref = self.model.make_cache()
            for start in range(0, 17, 8):
                self.model(ids[None, start:start + 8], cache=ref)
            expected = self.model(mx.array([[token]]), cache=ref)
            self.assertTrue(mx.array_equal(result, expected).item())
            for a, b in zip(candidate, ref):
                for (name, x), (other, y) in zip(tree_flatten(a.state), tree_flatten(b.state), strict=True):
                    self.assertEqual(name, other)
                    if isinstance(x, mx.array):
                        self.assertTrue(mx.array_equal(x, y).item())
                    else:
                        self.assertEqual(x, y)
        again = snapshot.fork()
        self.assertEqual(again[1].offset, 17)
        self.assertTrue(mx.array_equal(model(mx.array([[23]]), cache=again), first).item())

    def test_prefix_forks_at_capacity(self):
        model = self.view()
        ids = mx.arange(255) % 128
        snapshot = adapter.PromptPrefix(model, ids)
        left, right = snapshot.fork(), snapshot.fork()
        for c, other in zip(left, right):
            for (_, x), (_, y) in zip(tree_flatten(c.state), tree_flatten(other.state), strict=True):
                if isinstance(x, mx.array):
                    self.assertIsNot(x, y)
                    x[:] = 0
                    self.assertTrue(mx.any(y != 0).item())
        left[0][0] = None
        self.assertIsNotNone(right[0][0])
        suffix = mx.array([[17, 36]])
        result = model(suffix, cache=right)
        self.assertEqual(right[1].offset, 257)
        reference = self.model.make_cache()
        self.model(ids[None], cache=reference)
        expected = self.model(suffix, cache=reference)
        self.assertTrue(mx.array_equal(result, expected).item())
        repeat = snapshot.fork()
        self.assertEqual(repeat[1].offset, 255)
        self.assertTrue(mx.array_equal(model(suffix, cache=repeat), expected).item())

    def test_prefix_extension_branches_across_capacity(self):
        model = self.view()
        base = mx.arange(255) % 128
        parent = adapter.PromptPrefix(model, base, prefill_step_size=255)
        left = parent.extend(mx.array([1, 2, 3]), prefill_step_size=2)
        right = parent.extend(mx.array([4]))
        child = left.extend(mx.array([6, 7, 8]))
        for snap, chunks in ((parent, []), (left, [[1, 2], [3]]), (right, [[4]]),
                             (child, [[1, 2], [3], [6, 7], [8]])):
            fresh = self.model.make_cache()
            self.model(base[None], cache=fresh)
            for chunk in chunks:
                self.model(mx.array([chunk]), cache=fresh)
            self.assertEqual(snap.length, fresh[1].offset)
            self.assertEqual(snap.nbytes, sum(c.nbytes for c in fresh))
            fork = snap.fork()
            for a, b in zip(fresh, fork, strict=True):
                for (_, x), (_, y) in zip(tree_flatten(a.state), tree_flatten(b.state), strict=True):
                    if isinstance(x, mx.array):
                        self.assertTrue(mx.array_equal(x, y).item())
            x = mx.array([[19]])
            self.assertTrue(mx.array_equal(model(x, cache=fork), self.model(x, cache=fresh)).item())

    def test_prefix_extension_validation(self):
        import gc

        model = self.view()
        base = adapter.PromptPrefix(model, mx.arange(2))
        for bad in (mx.array([]), mx.array([128]), mx.array([-1]), mx.ones(1), mx.array([[1]])):
            with self.assertRaises(ValueError):
                base.extend(bad)
        with self.assertRaises(ValueError):
            base.extend(mx.arange(3), prefill_step_size=0)
        model.train()
        with self.assertRaisesRegex(ValueError, "eval"):
            base.extend(mx.arange(2))
        del model
        gc.collect()
        with self.assertRaisesRegex(ValueError, "released"):
            base.extend(mx.arange(2))
        self.assertEqual(base.fork()[1].offset, 2)

    def test_prefix_validation(self):
        for bad in (mx.array([]), mx.array([128]), mx.array([-1]), mx.ones(4), mx.array([[1]])):
            with self.assertRaises(ValueError):
                adapter.PromptPrefix(self.model, bad)
        with self.assertRaises(ValueError):
            adapter.PromptPrefix(self.model, mx.arange(3), prefill_step_size=0)
        self.model.train()
        with self.assertRaises(ValueError):
            adapter.PromptPrefix(self.model, mx.arange(3))

    def test_sampler_positions_and_replay(self):
        scores = mx.random.normal((1, 2051)).astype(mx.bfloat16)
        options = dict(seed=173, base_pos=0xFFFF_FFFE, temperature=0.6, top_k=20, top_p=0.95)
        a = adapter.make_sampler(**options, selection="parallel")
        b = adapter.make_sampler(**options, selection="full")
        with self.assertRaises(ValueError):
            a(mx.broadcast_to(scores, (2, 2051)))
        for i in range(6):
            expected = adapter.sample_topkp_gpu(scores.astype(mx.float32), 173,
                                                0xFFFF_FFFE + i, 0.6, 20, 0.95, selection="full")
            self.assertTrue(mx.array_equal(a(scores), expected).item())
            self.assertTrue(mx.array_equal(b(scores), expected).item())

    def test_sampler_with_generate_step(self):
        from mlx_lm.generate import generate_step

        def tokens(model, mode):
            sampler = adapter.make_sampler(seed=5, temperature=0.7, top_k=20,
                                           top_p=0.95, selection=mode)
            return [t for t, _ in generate_step(mx.arange(8), model, sampler=sampler,
                                                max_tokens=8, stream=mx.default_stream(mx.gpu))]
        self.assertEqual(tokens(self.model, "full"), tokens(self.view(), "auto"))
