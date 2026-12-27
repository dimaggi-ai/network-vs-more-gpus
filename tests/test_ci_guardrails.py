"""Repository CI guardrail self-check and anti-regression tests (DG001-DG011)."""

from __future__ import annotations

import pathlib
import sys
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools import ci_guardrails as cg  # noqa: E402


class TestCIGuardrails(unittest.TestCase):
    def test_live_repository_has_zero_guardrail_violations(self) -> None:
        violations = cg.check_repository(
            ROOT,
            source_dirs=('src', 'tools'),
            typed_dirs=(),
        )
        self.assertEqual(violations, [], f"Guardrail violations: {violations}")

    def test_guardrails_reject_core_anti_patterns_and_accept_clean_fixes(self) -> None:
        cases = [
            (
                "DG001",
                "src/m.py",
                'import json\ndef f(d: dict) -> str:\n    return json.dumps(d)\n',
                'import json\ndef f(d: dict) -> str:\n    return json.dumps(d, allow_nan=False)\n',
            ),
            (
                "DG002",
                "src/m.py",
                'def f(x: object) -> bool:\n    return isinstance(x, int)\n',
                'def f(x: object) -> bool:\n    return isinstance(x, int) and not isinstance(x, bool)\n',
            ),
            (
                "DG003",
                "src/m.py",
                'from datetime import date\ndef f(s: str) -> date:\n    return date.fromisoformat(s)\n',
                'import re\nfrom datetime import date\nISO_DATE_RE = re.compile(r"^\\d{4}-\\d{2}-\\d{2}$")\ndef f(s: str) -> date:\n    return date.fromisoformat(s)\n',
            ),
            (
                "DG004",
                "src/m.py",
                'def f(pnl: float, limit: float) -> bool:\n    return abs(pnl) > limit\n',
                'import math\ndef f(pnl: float, limit: float) -> bool:\n    return (not math.isfinite(pnl)) or abs(pnl) > limit\n',
            ),
            (
                "DG005",
                "src/m.py",
                'SHARED = [{"a": 1}]\ndef f() -> dict:\n    return {"x": SHARED}\n',
                'import copy\nSHARED = [{"a": 1}]\ndef f() -> dict:\n    return {"x": copy.deepcopy(SHARED)}\n',
            ),
            (
                "DG006",
                "src/m.py",
                'DENY = ["".join(["a", "b"])]\n',
                'def clean(s: str) -> bool:\n    return bool(s)\n',
            ),
            (
                "DG007",
                "src/m.py",
                'def f() -> dict:\n    return {"evidence": "PRODUCTION_QUALIFIED"}\n',
                'def f(e: str) -> dict:\n    if e == "PRODUCTION_QUALIFIED":\n        raise ValueError("refuse")\n    return {"evidence": "SIMULATED"}\n',
            ),
            (
                "DG010",
                "src/m.py",
                'import os, signal\ndef pause(pid: int) -> None:\n    os.kill(pid, signal.SIGSTOP)\n',
                'import os, signal\ndef pause(pid: int) -> None:\n    """Never use SIGSTOP."""\n    os.kill(pid, signal.SIGINT)\n',
            ),
        ]
        for rule, rel, buggy, clean in cases:
            with self.subTest(rule=rule):
                self.assertIn(rule, {v.rule for v in cg.check_python_source(rel, buggy)})
                self.assertEqual(cg.check_python_source(rel, clean), [])


if __name__ == "__main__":
    unittest.main()
