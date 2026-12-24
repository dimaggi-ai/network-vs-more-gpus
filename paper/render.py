"""Rebuild the network paper deterministically with cached Tectonic resources."""

import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile

PAPER = Path(__file__).resolve().parent
ENGINE = "Tectonic 0.17.0"
BUILD_EPOCH = "1797120000"  # 2026-12-13 00:00:00 UTC, fixed build metadata


def compile_pdf():
    installed = subprocess.check_output(["tectonic", "--version"], text=True).strip()
    if installed != ENGINE:
        raise RuntimeError(f"Expected {ENGINE}, found {installed}")
    # A fresh output directory avoids accidentally reusing a stale PDF or auxiliary file.
    with tempfile.TemporaryDirectory() as out:
        subprocess.run(
            ["tectonic", "-X", "compile", "main.tex", "--only-cached", "--outdir", out],
            cwd=PAPER,
            env={**os.environ, "TZ": "UTC", "SOURCE_DATE_EPOCH": BUILD_EPOCH},
            check=True,
            timeout=120,
        )
        return (Path(out) / "main.pdf").read_bytes()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--check", action="store_true", help="Compare all PDF bytes without writing to the checkout.")
    choice.add_argument("--write", action="store_true", help="Replace paper/main.pdf after a successful build.")
    args = parser.parse_args(argv)
    pdf = compile_pdf()
    target = PAPER / "main.pdf"
    print("Rebuilt main.pdf SHA-256", hashlib.sha256(pdf).hexdigest())
    if args.check:
        if not target.is_file() or target.read_bytes() != pdf:
            print("Missing or stale paper/main.pdf", file=sys.stderr)
            return 1
    else:
        target.write_bytes(pdf)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
