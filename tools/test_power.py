#!/usr/bin/env python3
"""Hermetic tests for the power integration math in `tools/power.py`.

No sampler, no GPU. Feeds synthetic samples and intervals to `integrate` and
checks the prorating, coverage, and baseline arithmetic. Run:

    python3 tools/test_power.py
"""
from __future__ import annotations

from pathlib import Path

import importlib
import os
import sys
import unittest
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import power  # noqa: E402


def sample(t_arrive_ms: float, elapsed_ms: float, cpu_mw: float, gpu_mw: float, ane_mw: float = 0.0):
    return {
        "t_arrive_ns": int(t_arrive_ms * 1e6),
        "elapsed_ns": int(elapsed_ms * 1e6),
        "cpu_mw": cpu_mw,
        "gpu_mw": gpu_mw,
        "ane_mw": ane_mw,
        "cpu_mj": cpu_mw * elapsed_ms * 1e-3,
        "gpu_mj": gpu_mw * elapsed_ms * 1e-3,
        "ane_mj": 0.0,
        "combined_mw": cpu_mw + gpu_mw + ane_mw,
    }


def interval(label, t0_ms, t1_ms, rc=0):
    return {"label": label, "t0_ns": int(t0_ms * 1e6), "t1_ns": int(t1_ms * 1e6), "rc": rc}


class IntegrateTest(unittest.TestCase):
    def test_prorates_power_over_the_interval(self):
        samples = [
            sample(100, 100, 1000, 2000),
            sample(200, 100, 3000, 1000),
        ]
        result = power.integrate(samples, [interval("load", 0, 200)])
        load = result["load"][0]
        # 2 W for 0.1 s, then 1 W for 0.1 s -> 0.3 J on the GPU rail.
        self.assertAlmostEqual(load["joules"]["gpu"], 0.3, places=9)
        self.assertAlmostEqual(load["joules"]["cpu"], 0.4, places=9)
        self.assertAlmostEqual(load["mean_w"]["gpu"], 1.5, places=9)
        self.assertEqual(load["coverage"], 1.0)
        self.assertTrue(load["coverage_ok"])

    def test_gap_between_samples_lowers_coverage(self):
        samples = [
            sample(100, 100, 1000, 0),
            sample(500, 100, 1000, 0),  # a 300 ms gap: the sampler stalled
        ]
        result = power.integrate(samples, [interval("load", 0, 600)])
        load = result["load"][0]
        self.assertAlmostEqual(load["coverage"], 0.2 / 0.6, places=9)
        self.assertFalse(load["coverage_ok"])

    def test_baseline_subtraction(self):
        samples = [
            sample(100, 100, 500, 1000),   # idle window, 1 W gpu
            sample(200, 100, 500, 1000),   # idle window, 1 W gpu
            sample(300, 100, 500, 3000),   # load window, 3 W gpu
            sample(400, 100, 500, 3000),
        ]
        intervals = [interval("idle", 0, 200), interval("load", 200, 400)]
        by_label = power.integrate(samples, intervals)
        watts = power.apply_baseline(by_label, "idle")
        self.assertAlmostEqual(watts["gpu"], 1.0, places=9)
        load = by_label["load"][0]
        self.assertAlmostEqual(load["joules_above_baseline"]["gpu"], 0.6 - 0.2, places=9)


class ReceiptTest(unittest.TestCase):
    def setUp(self):
        self.bench = importlib.import_module("power_bench")

    def window(self, label, coverage=1.0, gpu_w=1.0, above=0.0):
        return {
            "label": label,
            "coverage": coverage,
            "mean_w": {"cpu": 2.0, "gpu": gpu_w, "ane": 0.0},
            "joules_above_baseline": {"cpu": above, "gpu": above, "ane": 0.0},
        }

    def test_parse_loop_reads_the_load_line(self):
        loop = self.bench.parse_loop("warm\nLOOP kernel=qkv iterations=16113 calls=16113 elapsed_s=3.000\n")
        self.assertEqual(loop, {"iterations": 16113, "calls": 16113, "elapsed_s": 3.0})
        self.assertIsNone(self.bench.parse_loop("no load line here\n"))

    def test_receipt_computes_per_call_and_gates_on_coverage(self):
        data = {"intervals": {
            "idle_before": [self.window("idle_before")],
            "load": [self.window("load", coverage=0.5, above=4.0)],
            "idle_after": [self.window("idle_after")],
        }}
        args = SimpleNamespace(kernel="qkv", interval_ms=100, load_seconds=3.0, idle_seconds=1.0)
        loop = {"iterations": 2000, "calls": 2000, "elapsed_s": 2.0}
        receipt = self.bench.build_receipt(args, loop, data, {"hw_model": "Mac17,15", "macos": "27.2.1"}, [])
        self.assertFalse(receipt["valid"])
        self.assertFalse(receipt["gates"]["coverage_ok"])
        self.assertAlmostEqual(receipt["ms_per_call"], 1.0, places=9)
        self.assertAlmostEqual(receipt["j_per_call"]["gpu"], 0.002, places=9)
        self.assertAlmostEqual(receipt["edp_gpu_j_s"], 0.002 * 1e-3, places=12)

    def test_receipt_refuses_a_foreign_process(self):
        data = {"intervals": {label: [self.window(label)] for label in ("idle_before", "load", "idle_after")}}
        args = SimpleNamespace(kernel="qkv", interval_ms=100, load_seconds=3.0, idle_seconds=1.0)
        loop = {"iterations": 10, "calls": 10, "elapsed_s": 1.0}
        receipt = self.bench.build_receipt(args, loop, data, {}, ["powermetrics"])
        self.assertFalse(receipt["valid"])
        self.assertFalse(receipt["gates"]["no_foreign"])


    def test_mark_captures_stdout_and_writes_load_interval(self):
        import sys, tempfile
        import power_bench
        with tempfile.TemporaryDirectory() as tmp:
            intervals = Path(tmp) / "intervals.jsonl"
            power_py = [sys.executable, str(Path(__file__).with_name("power.py"))]
            res = power_bench.mark(
                power_py,
                intervals,
                "load",
                [sys.executable, "-c", "print('LOOP kernel=k iterations=2 calls=32 elapsed_s=0.100')"],
                check=False,
            )
            self.assertEqual(res.returncode, 0)
            parsed = power_bench.parse_loop(res.stdout)
            self.assertEqual(parsed["calls"], 32)
            rows = power.load_jsonl(intervals)
            self.assertEqual([r["label"] for r in rows], ["load"])

    def test_build_paired_receipt_math(self):
        import types
        import power_bench_mlx
        args = types.SimpleNamespace(op="demo", load_seconds=10.0, idle_seconds=5.0, interval_ms=100)
        cand_loop = {"iterations": 100, "calls": 1000, "elapsed_s": 10.0}
        base_loop = {"iterations": 20, "calls": 200, "elapsed_s": 10.0}
        data = {
            "intervals": {
                "idle_before": [{"coverage": 1.0, "mean_w": {"cpu": 1.0, "gpu": 0.01, "ane": 0.0}}],
                "idle_after": [{"coverage": 1.0, "mean_w": {"cpu": 1.0, "gpu": 0.01, "ane": 0.0}}],
                "candidate": [{"coverage": 1.0, "mean_w": {"cpu": 3.0, "gpu": 20.0, "ane": 0.0},
                               "joules_above_baseline": {"cpu": 20.0, "gpu": 200.0, "ane": 0.0}}],
                "baseline": [{"coverage": 1.0, "mean_w": {"cpu": 3.0, "gpu": 20.0, "ane": 0.0},
                              "joules_above_baseline": {"cpu": 20.0, "gpu": 200.0, "ane": 0.0}}],
            }
        }
        r = power_bench_mlx.build_paired_receipt(args, "demo", "0.32.5", cand_loop, base_loop, data, {"hw_model": "Mac17,15", "macos": "27.2.1"}, [])
        self.assertTrue(r["valid"])
        self.assertAlmostEqual(r["comparison"]["latency_speedup"], 5.0, places=5)
        self.assertAlmostEqual(r["comparison"]["gpu_energy_reduction_x"], 5.0, places=5)
        self.assertAlmostEqual(r["comparison"]["edp_total_speedup"], 25.0, places=5)

if __name__ == "__main__":
    unittest.main()
