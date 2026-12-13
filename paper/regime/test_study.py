import hashlib
import importlib.util
import json
from pathlib import Path
import unittest
from xml.etree import ElementTree

spec = importlib.util.spec_from_file_location("study", Path(__file__).with_name("run.py"))
study = importlib.util.module_from_spec(spec)
spec.loader.exec_module(study)


class Reproduction(unittest.TestCase):
    def test_reference_and_units(self):
        expected = [
            ("16,384 pair  (14/60)", 100 * 14 / 60),
            ("16,384 full  (0/60)", 0.0),
            ("65,536 pair  (8/36)", 100 * 8 / 36),
            ("65,536 full  (5/36)", 100 * 5 / 36),
        ]
        raw = study.INPUT.read_bytes()
        self.assertEqual(study.analyze(raw.decode("utf-8")), expected)
        digest = "4d3cde281cd16f67acb55d23f7c1185e2a6e38bd969d56e61407e08261f11d5a"
        self.assertEqual(hashlib.sha256(raw).hexdigest(), digest)
        result = study.outputs(raw)
        evidence = "SIMULATED · decision grid"
        unit = "Share of eligible cells (%)"
        self.assertEqual(json.loads(result["values.json"]), {
            "evidence": evidence, "unit": unit, "source_sha256": digest,
            "as_of": "2026-12-13", "results": dict(expected),
        })
        svg = ElementTree.fromstring(result["plot.svg"])
        text = [node.text for node in svg.findall(".//{*}text")]
        self.assertEqual(text[1], f"{evidence}  /  {unit}")
        labels = [cell for name, value in expected for cell in (name, f"{value:.3f}")]
        self.assertEqual(text[2:], labels + ["0", "25"])

    def test_refuse_drift_and_recover(self):
        raw = study.INPUT.read_bytes()
        with self.assertRaisesRegex(ValueError, "source drift"):
            study.outputs(raw + b" ")
        result = study.outputs(raw)
        for name, content in result.items():
            self.assertEqual((study.HERE / name).read_text(), content)

    def test_printed_bars_share_a_left_edge_and_scale(self):
        manuscript = (study.HERE.parent / "main.tex").read_text()
        self.assertEqual(manuscript.count(r"\input{regime/bars.tex}"), 1)
        figure = manuscript.split(r"\input{regime/bars.tex}")[0].rsplit(r"\begin{figure}", 1)[-1]
        self.assertIn(r"\begin{tabular}{llr}", figure)
        lines = (study.HERE / "bars.tex").read_text().splitlines()
        rows = study.analyze(study.INPUT.read_text())
        self.assertEqual(len(lines), len(rows) + 1)
        for (name, value), line in zip(rows, lines):
            self.assertEqual(line.split(" & "), [
                name, rf"\rule{{{4 * value / 25:.3f}cm}}{{1.4ex}}", f"{value:.2f}" + r"\% \\",
            ])
