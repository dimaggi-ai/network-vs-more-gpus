"""Offline reproduction. No network, credentials or capacity admissions."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
INPUT = HERE.parents[1] / 'results/raw/e3_decision_map.csv'
DIGEST = '4d3cde281cd16f67acb55d23f7c1185e2a6e38bd969d56e61407e08261f11d5a'
TITLE = 'Bandwidth wins under two comparison sets'
LABEL = 'SIMULATED · decision grid'
UNIT = 'Share of eligible cells (%)'
LIMIT = 25


def analyze(data):
    rows = list(csv.DictReader(data.splitlines()))
    results = []
    for n in ("16384", "65536"):
        valid = [r for r in rows if r["n_accelerators"] == n
                 and r["within_validity_envelope"] == "True"]
        if not valid:
            raise ValueError("no eligible cells")
        pair = full = 0
        for row in valid:
            sea = {k[4:]: float(v) for k, v in row.items() if k.startswith("sea_")}
            if not all(map(math.isfinite, sea.values())):
                raise ValueError("non-finite alternative")
            if sea[row["winner"]] != max(sea.values()):
                raise ValueError("inconsistent winner")
            pair += sea["bandwidth_4x"] > sea["reliability_2x"]
            full += sea["bandwidth_4x"] > max(v for k, v in sea.items() if k != "bandwidth_4x")
        for group, count in (("pair", pair), ("full", full)):
            results.append((f"{int(n):,} {group}  ({count}/{len(valid)})", 100 * count / len(valid)))
    return results


def figure(rows):
    height = 139 + 42 * len(rows)
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 860 {height}" role="img">',
        f'<title>{TITLE}</title><rect width="860" height="{height}" fill="#f5f8fb"/>',
        '<g fill="#142d44" font-family="sans-serif">',
        f'<text x="22" y="35" font-size="24" font-weight="bold">{TITLE}</text>',
        f'<text x="22" y="65" font-size="16">{LABEL}  /  {UNIT}</text>',
    ]
    for i, (name, value) in enumerate(rows):
        if not 0 <= value <= LIMIT:
            raise ValueError("figure scale exceeded")
        y = 88 + i * 42
        color = "#096b68" if i < len(rows) // 2 else "#335997"
        parts.extend([
            f'<text x="22" y="{y+17}" font-size="17">{name}</text>',
            f'<rect x="320" y="{y}" width="407" height="23" fill="#e1e8ef"/>',
            f'<rect x="320" y="{y}" width="{407*value/LIMIT:.3f}" height="23" fill="{color}"/>',
            f'<text x="831" y="{y+17}" text-anchor="end" font-size="17">{value:.3f}</text>',
        ])
    parts.append(f'<text x="320" y="{height-19}" font-size="15">0</text>'
                 f'<text x="727" y="{height-19}" text-anchor="end" font-size="15">{LIMIT}</text></g></svg>')
    return chr(10).join(parts) + chr(10)


def outputs(raw):
    if hashlib.sha256(raw).hexdigest() != DIGEST:
        raise ValueError("source drift: check provenance before refreshing")
    rows = analyze(raw.decode("utf-8"))
    record = dict(evidence=LABEL, unit=UNIT, source_sha256=DIGEST, as_of="2026-12-13",
                  results=dict(rows))
    result = {"plot.svg": figure(rows),
              "values.json": json.dumps(record, indent=2, allow_nan=False) + chr(10)}
    result["bars.tex"] = "".join(
        f"{name} & "+r"\rule{"+f"{4.0*value/LIMIT:.3f}"+r"cm}{1.4ex} & "+f"{value:.2f}"+r"\% \\"+"\n"
        for name, value in rows) + r"\bottomrule" + "\n"
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    for name, content in outputs(INPUT.read_bytes()).items():
        target = HERE / name
        if args.check:
            if not target.is_file() or target.read_text() != content:
                raise SystemExit("missing or stale " + name)
        else:
            target.write_text(content)
    print(LABEL, "verified", len(analyze(INPUT.read_text())), "rows")
