"""Backend-free checks for parity, pairing, locking and receipt math."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import unittest
from unittest.mock import Mock, patch

from metalinfer import _measurement as m


class TestMeasurement(unittest.TestCase):
    def test_request_phases_share_the_total_clock(self):
        phases = {key: {arm: [4., 4.] for arm in ("baseline", "candidate")}
                  for key in ("first_id_us", "emission_us")}
        row = dict(generated_ids=3, phases=phases, blocks=2, candidate_us=[9., 9.], baseline_us=[10., 10.])
        m.check_request_phases(row)
        with self.assertRaisesRegex(ValueError, "exceed total"):
            m.check_request_phases(dict(row, candidate_us=[7., 9.]))
        phases["emission_us"]["baseline"].pop()
        with self.assertRaisesRegex(RuntimeError, "missing samples"):
            m.check_request_phases(row)

    def test_relative_benchmark_workload(self):
        commands = " 81 ./after\n 182 ../before\n  91 /path/to/editor with spaces"
        with patch.object(m.subprocess, "check_output", return_value=commands), \
             patch.object(m.subprocess, "run") as cwd:
            cwd.return_value.stdout = "p81\nn/some/project\np182\nn/work/apxel/runs/day/plan"
            with self.assertRaisesRegex(RuntimeError, "active workload"):
                m._check_workloads()
            self.assertIn("81,182", cwd.call_args.args[0])
            cwd.return_value.stdout = "p81\nn/some/project"
            m._check_workloads()

    def test_gate_runs_before_alternating_pairs(self):
        for backend in ("mlx", "torch_mps"):
            events = []
            def gate():
                events.append("gate")
                return "equal"

            with patch.object(m.device, "architecture", return_value="test"), \
                 patch.object(m.device, "device_name", return_value="test"), \
                 patch.object(m.time, "perf_counter_ns", side_effect=[
                     0, 4000, 4000, 12000, 12000, 20000, 20000, 24000,
                 ]):
                result = m.paired_abba(
                    "example", "shape", "a", "b", lambda: events.append("a"), lambda: events.append("b"),
                    gate, blocks=2, warmup=1, inner=1, backend=backend, version="test", evaluate=Mock(),
                )
            self.assertEqual(events, ["a", "b", "gate", "a", "b", "b", "a"])
            self.assertEqual(result["candidate_us"], [4.0, 4.0])
            self.assertEqual(result["baseline_us"], [8.0, 8.0])
            self.assertEqual(result["wins"], 2)
            self.assertIsNone(result["paired_t"])
            self.assertEqual(result["median_delta_pct"], -50.0)
            json.dumps(result, allow_nan=False)

    def test_gate_failure_has_no_timing(self):
        fail = Mock(side_effect=ValueError("different results"))
        with patch.object(m.time, "perf_counter_ns", side_effect=AssertionError):
            with self.assertRaisesRegex(ValueError, "different results"):
                m.paired_abba("a", "b", "a", "b", Mock(), Mock(), fail,
                              backend="mlx", version="test", evaluate=Mock())

    def test_invalid_sample_set(self):
        for times in ([], [3], [0, 3], [float("nan"), 3], [3, float("inf")]):
            with self.assertRaises(RuntimeError):
                m.check_samples({"blocks": 2, "candidate_us": times, "baseline_us": [3, 3]})

    def test_one_stalled_clock_invalidates_all_clocks(self):
        fast = m.summarize([6] * 40, [10] * 40)
        stalled = m.summarize([5] * 39 + [12], [7] * 40)
        with patch.object(m, "check_idle"):
            with self.assertRaisesRegex(RuntimeError, "unstable latency"):
                m.checked_series(lambda: [fast, stalled], "revision")
            self.assertNotIn("recommendation", fast)
            with self.assertRaisesRegex(RuntimeError, "no timing"):
                m.checked_series(lambda: [], "revision")

    def test_source_change_or_busy_gpu_discards_results(self):
        result = m.summarize([6] * 40, [10] * 40)
        with patch.object(m, "gpu_utilization", return_value=[0]), patch.object(m.time, "sleep"), \
             patch.object(m, "source_digest", return_value="changed"), patch.object(m, "check_idle") as check:
            with self.assertRaisesRegex(RuntimeError, "source changed"):
                m.checked_run(lambda: result, "earlier")
            check.side_effect = (None, RuntimeError("foreign workload"))
            with self.assertRaisesRegex(RuntimeError, "foreign workload"):
                m.checked_run(lambda: result, "changed")

    def test_wait_for_idle_only_before_sampling(self):
        busy = RuntimeError("cannot confirm idle GPU")
        measure = Mock(return_value=m.summarize([6] * 40, [10] * 40))
        with patch.object(m, "gpu_utilization", return_value=[0]), patch.object(m.time, "sleep"), \
                patch.object(m, "check_idle", side_effect=[busy, None, busy]) as check:
            with self.assertRaisesRegex(RuntimeError, "idle GPU"):
                m.checked_run(measure, "revision")
        measure.assert_called_once()
        self.assertEqual(check.call_count, 3)

    def test_transient_workload_invalidates_whole_python_series(self):
        detected = Event()
        sample = m.summarize([6] * 40, [10] * 40)

        def foreign_process():
            detected.set()
            raise RuntimeError("active workload")

        def measure():
            self.assertTrue(detected.wait(5))
            return sample

        with patch.object(m, "check_idle"), patch.object(m, "_check_workloads", foreign_process):
            with self.assertRaisesRegex(RuntimeError, "active workload"):
                m.checked_run(measure, "revision")
        self.assertNotIn("recommendation", sample)

    def test_busy_second_lock_releases_first_before_retry(self):
        with TemporaryDirectory() as tmp, patch.dict("os.environ", HOME=tmp):
            shared = Path(tmp) / "shared.lock"
            private = Path(tmp) / ".cache/enginetailor/metal-measure.lock"
            private.parent.mkdir(parents=True)
            with private.open("a+") as competitor:
                m.fcntl.flock(competitor, m.fcntl.LOCK_EX)

                def release_private(_):
                    with m.exclusive_lock(shared):
                        m.fcntl.flock(competitor, m.fcntl.LOCK_UN)

                with patch.object(m.time, "sleep", side_effect=release_private) as wait:
                    with m.metal_locks(shared) as held:
                        self.assertEqual(len(held), 2)
                        for path in (shared, private):
                            with self.assertRaises(BlockingIOError), m.exclusive_lock(path):
                                self.fail("measurement lock was not held")
                    wait.assert_called_once()

    def test_lock_deduplication_and_private_paths(self):
        with TemporaryDirectory() as tmp, patch.dict("os.environ", HOME=tmp):
            same = Path(tmp) / ".cache/enginetailor/metal-measure.lock"
            with patch.object(m, "exclusive_lock") as lock:
                with m.metal_locks(same) as paths:
                    self.assertEqual(paths, ["~/.cache/enginetailor/metal-measure.lock"])
                lock.assert_called_once_with(same.resolve())
