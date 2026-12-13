# Bandwidth wins under two comparison sets

[J] Capacity planners can use this offline study to check the comparison in the accompanying manuscript. The figure uses a zero baseline and a 25 percent ceiling. Both the manuscript bars and the SVG use the same strict comparison.

[S] **SIMULATED · decision grid.** Input checked 2026-12-13. [Input at the original revision](https://github.com/dimaggi-ai/network-vs-more-gpus/blob/59b1d716343d537f26d2ef9a2308e6374bb02e8b/results/raw/e3_decision_map.csv) · [MIT](https://github.com/dimaggi-ai/network-vs-more-gpus/blob/59b1d716343d537f26d2ef9a2308e6374bb02e8b/LICENSE)

[S] Input `results/raw/e3_decision_map.csv` has SHA-256 `4d3cde281cd16f67acb55d23f7c1185e2a6e38bd969d56e61407e08261f11d5a`. Reproduce from the repository root with Python 3.10+ and the standard library.

```sh
python3 paper/regime/run.py
python3 paper/regime/run.py --check
python3 -m unittest discover -s paper/regime
```

[S] The first command regenerates the local figure and values. The second checks the committed outputs without rewriting them. The tests verify the reference values, reject a changed input and check recovery. No admission or infrastructure action is performed.
