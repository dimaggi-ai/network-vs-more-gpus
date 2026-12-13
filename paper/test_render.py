"""Unit tests for the cached renderer. The real render is checked separately."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from paper import render


class RenderTests(unittest.TestCase):
    def test_pinned_clock_and_offline_engine(self):
        def fake_compiler(command, *, cwd, env, check, timeout):
            self.assertIn("--only-cached", command)
            self.assertEqual(env["TZ"], "UTC")
            self.assertEqual(env["SOURCE_DATE_EPOCH"], "1797120000")
            self.assertTrue(check)
            self.assertEqual(cwd, render.PAPER)
            out = Path(command[command.index("--outdir") + 1])
            self.assertNotEqual(out, render.PAPER)
            (out / "main.pdf").write_bytes(b"fixture")

        with patch.object(render.subprocess, "check_output", return_value="Tectonic 0.17.0\n"), \
                patch.object(render.subprocess, "run", side_effect=fake_compiler):
            self.assertEqual(render.compile_pdf(), b"fixture")

    def test_wrong_engine_fails_before_build(self):
        with patch.object(render.subprocess, "check_output", return_value="different"), \
                patch.object(render.subprocess, "run") as process:
            with self.assertRaises(RuntimeError):
                render.compile_pdf()
            process.assert_not_called()

    def test_check_refuses_missing_or_changed_bytes_and_write_recovers(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(render, "PAPER", Path(tmp)), \
                patch.object(render, "compile_pdf", return_value=b"rendered"):
            target = Path(tmp, "main.pdf")
            self.assertEqual(render.main(["--check"]), 1)
            self.assertFalse(target.exists())
            target.write_bytes(b"stale")
            self.assertEqual(render.main(["--check"]), 1)
            self.assertEqual(target.read_bytes(), b"stale")
            self.assertEqual(render.main(["--write"]), 0)
            self.assertEqual(render.main(["--check"]), 0)
