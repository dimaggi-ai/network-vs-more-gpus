"""Fabric-generation rerun (tracker #143): does useful capacity move with the fabric?

Holds the accelerator's compute and memory, the model, the parallel plan and
every reliability parameter at the study baseline (reference_405b_16k, H100)
and swaps only the fabric:
- the scale-up domain and its bandwidth;
- the per-accelerator scale-out bandwidth;
- the cross-pod oversubscription.

That isolates the fabric's contribution. It is a counterfactual, not a
prediction for a GB300 or Vera Rubin deployment: those accelerators also
change compute, memory and power, which this rerun deliberately leaves out.

Every fabric profile is dated and sourced. Every output row carries a
fabric-qualification/v1 block. Results are SIMULATED.

Usage: python experiments/fabric_generations.py
Writes results/fabric_generations/{fabric_generations.json,.csv}.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from netcap import build_ledger, load_scenario  # noqa: E402
from netcap.config import replace_nested  # noqa: E402
from netcap.fabric import fabric_qualification  # noqa: E402
from netcap.performance import model_flops_utilization, step_breakdown  # noqa: E402

BASELINE = ROOT / "configs" / "scenarios" / "reference_405b_16k.yaml"
OUT = ROOT / "results" / "fabric_generations"
RETRIEVED = "2026-12-07"

# Per-accelerator figures; NVIDIA quotes NVLink bandwidth bidirectional, netcap
# uses unidirectional Gbit/s, so X GB/s bidirectional = X/2 * 8 Gbit/s.
PROFILES = {
    "hgx-h100-8gpu-400g": {
        "topology.scaleup_domain": (8, "SOURCES.md S3, arXiv:2407.21783 (8 GPUs per NVLink server)", "2024-07-31", None),
        "accelerator.scaleup_bw_gbps": (3600.0, "NVIDIA H100 page: NVLink 900 GB/s bidirectional (SXM)", RETRIEVED, "retrieval date"),
        "accelerator.nic_bw_gbps": (400.0, "SOURCES.md S3, arXiv:2407.21783 (400 Gbps RoCE per GPU)", "2024-07-31", None),
    },
    "gb300-nvl72-800g": {
        "topology.scaleup_domain": (72, "NVIDIA GB300 NVL72 product page: 72-GPU NVLink domain", RETRIEVED, "retrieval date"),
        "accelerator.scaleup_bw_gbps": (7200.0, "NVIDIA NVL72 AI Factory reference architecture: fifth-generation NVLink up to 1800 GB/s per GPU", RETRIEVED, "retrieval date"),
        "accelerator.nic_bw_gbps": (800.0, "NVIDIA GB300 NVL72 product page: ConnectX-8 SuperNIC, 800 Gb/s per GPU", RETRIEVED, "retrieval date"),
    },
    "vera-rubin-nvl72-1600g": {
        "topology.scaleup_domain": (72, "NVIDIA Vera Rubin NVL72 product page: 72-GPU NVLink 6 domain", RETRIEVED, "retrieval date"),
        "accelerator.scaleup_bw_gbps": (14400.0, "NVIDIA Vera Rubin NVL72 product page: NVLink 6, 3.6 TB/s per GPU", RETRIEVED, "retrieval date"),
        "accelerator.nic_bw_gbps": (1600.0, "NVIDIA Vera Rubin NVL72 product page: ConnectX-9, 1.6 Tb/s per GPU", RETRIEVED, "retrieval date"),
    },
}
# Compute sensitivity: per-accelerator dense BF16 throughput as a multiple of
# H100. This is NOT a specification of any accelerator. It shows how a fixed
# fabric becomes the binding constraint as compute per accelerator grows.
COMPUTE_MULTIPLIERS = (1.0, 2.5)

OVERSUB = {
    "1:7 (Llama 3 published)": (7.0, "SOURCES.md S3, arXiv:2407.21783", "2024-07-31", None),
    "1:1 non-blocking": (1.0, "design point: non-blocking spine (scenario, not a measured deployment)", RETRIEVED, "scenario assumption"),
}


def _prov(source, as_of, basis):
    entry = {"source": source, "as_of": as_of}
    if basis:
        entry["basis"] = basis
    return entry


def run():
    base = load_scenario(BASELINE)
    rows = []
    for mult in COMPUTE_MULTIPLIERS:
      for profile, fields in PROFILES.items():
        for os_name, (ratio, os_src, os_date, os_basis) in OVERSUB.items():
            overrides = {k: v[0] for k, v in fields.items()}
            overrides["accelerator.peak_flops_bf16"] = base.accelerator.peak_flops_bf16 * mult
            overrides["topology.oversubscription"] = ratio
            prov = dict(base.fabric_provenance)
            prov.update({k: _prov(v[1], v[2], v[3]) for k, v in fields.items()})
            prov["topology.oversubscription"] = _prov(os_src, os_date, os_basis)
            s = replace_nested(base, fabric_provenance=prov, name=f"{base.name}|{profile}|{os_name}|x{mult}", **overrides)
            step = step_breakdown(s)
            ledger = build_ledger(s)
            exposed = step.t_tp_exposed + step.t_cp_exposed + step.t_pp_exposed + step.t_dp_exposed
            rows.append({
                "compute_multiplier_vs_h100": mult, "fabric_profile": profile, "oversubscription": os_name,
                "accelerators": s.parallelism.world_size, "accelerator_compute": f"{base.accelerator.name} x{mult} (sensitivity)",
                "step_time_s": round(step.t_step, 4), "exposed_comm_s": round(exposed, 4),
                "exposed_comm_share": round(exposed / step.t_step, 4),
                "mfu": round(model_flops_utilization(s, step), 4),
                "productive_accelerators": round(ledger.productive_accelerators, 1),
                "fabric_qualification": fabric_qualification(s),
            })
    for r in rows:
        ref = next(x for x in rows if x["compute_multiplier_vs_h100"] == r["compute_multiplier_vs_h100"]
                   and x["fabric_profile"] == "hgx-h100-8gpu-400g" and x["oversubscription"] == r["oversubscription"])
        r["productive_vs_h100_fabric_same_compute"] = round(r["productive_accelerators"] / ref["productive_accelerators"], 4)
    return rows


def main():
    rows = run()
    OUT.mkdir(parents=True, exist_ok=True)
    doc = {"experiment": "fabric_generations", "tracker": "internal tracker #143",
           "evidence_class": "simulated", "baseline_scenario": "reference_405b_16k",
           "held_fixed": "accelerator memory (H100), model, parallel plan (tp8 pp16 dp128), reliability",
           "varied": "compute per accelerator (x1.0 and x2.5 of H100, sensitivity only), scale-up domain size and bandwidth, scale-out bandwidth per accelerator, cross-pod oversubscription",
           "caveat": "Fabric-isolation counterfactual; not a prediction for GB300 or Vera Rubin deployments.",
           "rows": rows}
    (OUT / "fabric_generations.json").write_text(json.dumps(doc, indent=1) + "\n")
    cols = [k for k in rows[0] if k != "fabric_qualification"]
    with open(OUT / "fabric_generations.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({k: r[k] for k in cols})
    for r in rows:
        print(f"x{r['compute_multiplier_vs_h100']} {r['fabric_profile']:24} {r['oversubscription']:24} step {r['step_time_s']:8.3f}s exposed {r['exposed_comm_share']:.3f} "
              f"MFU {r['mfu']:.3f} productive {r['productive_accelerators']:8.1f} ({r['productive_vs_h100_fabric_same_compute']:.3f}x vs H100 fabric)")


if __name__ == "__main__":
    main()
