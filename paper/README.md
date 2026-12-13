# Reproducing the network paper PDF

[S] The [paper renderer](render.py) uses Tectonic 0.17.0 and its local
resource cache. From the repository root, use the following commands to
check the [regime data](regime/README.md), the renderer and the published PDF.

```sh
python3 paper/regime/run.py --check
python3 -m unittest paper.test_render
python3 paper/render.py --check
```

[S] The PDF check recompiles [main.tex](main.tex) into a temporary directory
and compares every byte against [main.pdf](main.pdf). Compilation uses
`--only-cached`. A missing resource or a different Tectonic version fails
the check. To regenerate the tracked PDF explicitly, run
`python3 paper/render.py --write`. The ordinary `make paper` target does
not set the reproducible clock.

[S] The renderer fixes `SOURCE_DATE_EPOCH=1797120000` and `TZ=UTC`.
The PDF creation date is 2026-12-13 00:00 UTC, a build convention independent
of the research date. Inspect the embedded date with `pdfinfo -rawdates
paper/main.pdf`. A viewer can present the same timestamp in its local zone.

[J] Keep the same cached TeX resources, input figures and engine for byte
comparisons. A byte mismatch warrants inspection even if the pages look alike.
