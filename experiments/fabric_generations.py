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
netcap-fabric-simulation/v1 block. Results are SIMULATED.

Usage: python experiments/fabric_generations.py
Writes results/fabric_generations/{fabric_generations.json,.csv}.
"""

from __future__ import annotations

import csv
from dataclasses import asdict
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
PROFILES = {
    "hgx-h100-8gpu-400g": BASELINE,
    "gb300-nvl72-800g": BASELINE.with_name("reference_405b_16k_gb300_nvl72.yaml"),
    "vera-rubin-nvl72-1600g": BASELINE.with_name("reference_405b_16k_vera_rubin_nvl72.yaml"),
}
COMPUTE_MULTIPLIERS = (1.0, 2.5)


def _non_blocking(scenario):
    """Cite the new design assumption after invalidating the baseline ratio."""
    changed = replace_nested(scenario, **{"topology.oversubscription": 1.0})
    sources = dict(changed.fabric_provenance)
    sources["topology.oversubscription"] = {
        "source": "Design assumption of a non-blocking spine.",
        "as_of": "2026-12-07",
        "basis": "scenario assumption",
    }
    return replace_nested(changed, fabric_provenance=sources)


def _fixed_inputs(scenario):
    """Only fabric rates and the scale-up domain may vary between input files."""
    fixed = asdict(scenario)
    for key in ("name", "notes", "fabric_provenance"):
        del fixed[key]
    del fixed["accelerator"]["nic_bw_gbps"]
    del fixed["accelerator"]["scaleup_bw_gbps"]
    del fixed["topology"]["scaleup_domain"]
    return fixed


def run():
    profiles = {pid: load_scenario(path) for pid, path in PROFILES.items()}
    baseline = _fixed_inputs(profiles["hgx-h100-8gpu-400g"])
    for profile, scenario in profiles.items():
        if _fixed_inputs(scenario) != baseline:
            raise ValueError(f"{profile} changes the fixed baseline")
    rows = []
    for mult in COMPUTE_MULTIPLIERS:
        for profile, base in profiles.items():
            variants = (("1:7 baseline", base), ("1:1 non-blocking", _non_blocking(base)))
            for os_name, variant in variants:
                compute = base.accelerator.peak_flops_bf16 * mult
                s = replace_nested(variant, name=f"{base.name}|{profile}|{os_name}|x{mult}",
                                   **{"accelerator.peak_flops_bf16": compute})
                step = step_breakdown(s)
                ledger = build_ledger(s)
                exposed = step.t_tp_exposed + step.t_cp_exposed + step.t_pp_exposed + step.t_dp_exposed
                qualification = fabric_qualification(s)
                if qualification["status"] != "QUALIFIED":
                    raise ValueError(f"{profile}: incomplete fabric inputs")
                rows.append({
                    "scenario": base.name,
                    "geometry": "H100 plan counterfactual with partial NVL72 domains" if s.topology.scaleup_domain == 72 else "H100 study geometry",
                    "evidence_class": "simulated",
                    "compute_multiplier_vs_h100": mult, "fabric_profile": profile, "oversubscription": os_name,
                    "accelerators": s.parallelism.world_size, "accelerator_compute": f"{base.accelerator.name} x{mult} (sensitivity)",
                    "step_time_s": round(step.t_step, 4), "exposed_comm_s": round(exposed, 4),
                    "exposed_comm_share": round(exposed / step.t_step, 4),
                    "mfu": round(model_flops_utilization(s, step), 4),
                    "productive_accelerators": round(ledger.productive_accelerators, 1),
                    "fabric_qualification": qualification,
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
           "caveat": "Fabric-isolation counterfactual. A pod of 3072 and a world size of 16384 both leave partial NVL72 domains.",
           "rows": rows}
    (OUT / "fabric_generations.json").write_text(json.dumps(doc, indent=1) + "\n")
    cols = [k for k in rows[0] if k != "fabric_qualification"]
    cols += ["fabric_schema", "fabric_status"]
    with open(OUT / "fabric_generations.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, lineterminator="\n")
        w.writeheader()
        for r in rows:
            q = r["fabric_qualification"]
            values = {k: v for k, v in r.items() if k != "fabric_qualification"}
            w.writerow(dict(values, fabric_schema=q["schema"], fabric_status=q["status"]))
    for r in rows:
        print(f"x{r['compute_multiplier_vs_h100']} {r['fabric_profile']:24} {r['oversubscription']:24} step {r['step_time_s']:8.3f}s exposed {r['exposed_comm_share']:.3f} "
              f"MFU {r['mfu']:.3f} productive {r['productive_accelerators']:8.1f} ({r['productive_vs_h100_fabric_same_compute']:.3f}x vs H100 fabric)")


if __name__ == "__main__":
    main()
