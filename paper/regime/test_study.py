import importlib.util
from pathlib import Path
import unittest
from xml.etree import ElementTree

spec = importlib.util.spec_from_file_location("study", Path(__file__).with_name("run.py"))
study = importlib.util.module_from_spec(spec)
spec.loader.exec_module(study)


class Reproduction(unittest.TestCase):
    def test_reference_and_units(self):
        rows = study.analyze(study.INPUT.read_text())
        expected = [23.3333, 0, 22.2222, 13.8889]
        self.assertEqual(len(rows), len(expected))
        for (_, value), ref in zip(rows, expected):
            self.assertAlmostEqual(value, ref, delta=0.001)

    def test_refuse_drift_and_recover(self):
        raw = study.INPUT.read_bytes()
        with self.assertRaisesRegex(ValueError, "source drift"):
            study.outputs(raw + b" ")
        result = study.outputs(raw)
        ElementTree.fromstring(result["plot.svg"])
        for name, content in result.items():
            self.assertEqual((study.HERE / name).read_text(), content)
