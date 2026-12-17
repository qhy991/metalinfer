"""Package startup and CLI tests that also work without MLX or PyTorch."""
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

from metalinfer import __main__ as cli


class TestPackage(unittest.TestCase):
    def test_catalog_import_does_not_load_backends(self):
        subprocess.run([sys.executable, "-c", """
import sys
import metalinfer as mi
assert "paged_attention_decode" in mi.list_gpu_kernels()
assert "mlx.core" not in sys.modules and "torch" not in sys.modules
assert "metalinfer.ops" not in sys.modules
"""], check=True)

    def test_source_only_install(self):
        # Ignore site-packages even on the developer machine.
        root = Path(__file__).resolve().parents[1]
        result = subprocess.run(
            [sys.executable, "-ES", "-m", "metalinfer", "list", "paged"],
            cwd=root, check=True, capture_output=True, text=True,
        )
        names = result.stdout.splitlines()
        self.assertIn("paged_attention_decode", names)
        self.assertIn("paged_kv_write", names)
        self.assertTrue(all("paged" in name for name in names))
        subprocess.run([sys.executable, "-ES", "-c", """
from metalinfer import *
import metalinfer as mi
assert callable(device_name)
try:
    mi.sample_gumbel
except AttributeError as exc:
    assert 'metalinfer[mlx]' in str(exc)
else:
    raise AssertionError('expected missing MLX')
"""], cwd=root, check=True)

    def test_doctor_status(self):
        with patch.object(cli, "find_spec", side_effect=lambda name: name == "mlx" or None), \
             patch.object(cli, "_check_mlx", return_value="test"), \
             patch.object(cli, "_check_torch") as torch_check, patch("builtins.print"):
            self.assertEqual(cli.doctor(None), 0)
            self.assertEqual(cli.doctor("torch"), 1)
            self.assertEqual(cli.doctor("mlx-lm"), 1)
            torch_check.assert_not_called()
