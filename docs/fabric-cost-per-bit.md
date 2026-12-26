# Per-Flow Fabric Cost-per-Bit & Congestion-Tail Economics

**Evidence label:** `SIMULATED` (analytical scenario model; not live-fabric measurements or vendor qualification).

## What this is

`netcap.fabric_cost_per_bit` (`src/netcap/fabric_cost_per_bit.py`) extends `netcap` with a pure-stdlib model that compares coherent single-site scale-out fabrics at identical accelerator counts and workload flow mixes:

- **InfiniBand NDR 400G** (`infiniband_ndr`) — credit-based link-level flow control with optional hardware adaptive routing.
- **RoCEv2 400G PFC/ECN** (`rocev2_pfc_ecn`) — Ethernet RDMA where untuned PFC/ECN causes pause-storm head-of-line blocking under bursty All-to-All MoE and checkpoint traffic.
- **Ultra Ethernet 400G Packet Spraying** (`ultra_ethernet_spray`) — packet-level multipath spraying with out-of-order delivery to suppress ECMP hash collisions.

## Who uses it

- Infrastructure architects and capacity planners weighing fabric transport choices, oversubscription ratios, and tuning risk against buying more raw accelerators.
- Automated evaluation pipelines that need deterministic, JSON-strict (`allow_nan=False`), SHA-256-digested fabric comparisons with explicit dated assumptions.

## Coherent-cluster gate (evaluated first)

Capacity is counted only inside a single coherent fabric:

1. Every scalar fabric and economic assumption is wrapped in `DatedParam(value, source, as_of, evidence_class)` with canonical `YYYY-MM-DD` dates and explicit evidence classes (`EXTERNAL`, `ASSUMPTION`, `SIMULATED`, `EMULATED-MEASURED`).
2. Parameters newer than `reference_date` are rejected by default unless `allow_retrospective_assumptions=True` is explicitly passed and recorded (and future dates past an explicit `clock_date` are always rejected).
3. Multi-site inventories (`single_coherent_site=False`), requests exceeding `max_accelerators_per_fabric`, insufficient scale-up/scale-out/checkpoint bandwidth, or excessive oversubscription are refused cleanly with `coherent_fabric_qualified=False`, `cost_per_useful_petabit_usd=None`, `cost_per_useful_accelerator_hour_usd=None`, and explicit `refusal_reasons`.
4. Zero-useful-output boundaries (for example, 100% stall or zero offered utilization) return `None` cost metrics with `zero_useful_output_reason` instead of `Infinity` or `NaN`.

## How to run from a clean clone

Pure standard library (Python 3.10+, verified on 3.11, 3.12, and 3.14):

```bash
# Run the test suite without installing third-party dependencies:
PYTHONDONTWRITEBYTECODE=1 python3 -B -W error -m unittest tests/test_fabric_cost_per_bit.py -v

# Or, after installing the package with dev extras:
pip install -e ".[dev]"
PYTHONPATH=src pytest tests/test_fabric_cost_per_bit.py -q
```

Example comparison snippet:

```python
import json
from netcap.fabric_cost_per_bit import (
    WorkloadFabricRequirements,
    WorkloadFlowProfile,
    build_reference_400g_candidates,
    compare_transport_fabrics,
)

candidates = build_reference_400g_candidates(
    accelerators=1024, as_of="2026-06-01", oversubscription=1.0
)
workload = WorkloadFlowProfile(
    workload_id="moe-1k-400g",
    allreduce_share=0.45,
    alltoall_moe_share=0.45,
    checkpoint_burst_share=0.10,
    adaptive_routing_enabled=True,
    cnp_ecn_tuned=False,
    requirements=WorkloadFabricRequirements(
        min_scale_up_domain_size=8,
        min_scale_up_bw_gbps_unidir=2400.0,
        min_scale_out_bw_gbps=400.0,
        max_oversubscription=2.0,
        min_checkpoint_bw_gbps_per_accel=8.0,
    ),
)
report = compare_transport_fabrics(candidates, workload, reference_date="2026-06-01")
print(json.dumps(report["ranking_table"], indent=2, allow_nan=False))
```

## Key metrics reported

| Metric | Meaning |
| --- | --- |
| `effective_scale_out_bw_gbps` | Per-accelerator effective scale-out bandwidth after protocol, oversubscription, ECMP collision, PFC pause-storm, and checkpoint contention losses. |
| `congestion_tail_latency_multiplier` | Simulated tail-latency inflation factor relative to an uncongested non-blocking fabric. |
| `effective_goodput_ratio` | Fraction of raw accelerator-hours converted to useful training compute. |
| `cost_per_useful_petabit_usd` | Amortized network port + fabric energy cost divided by useful petabits delivered (`None` if zero useful bits). |
| `cost_per_useful_accelerator_hour_usd` | Total cluster (raw accelerator + fabric) cost divided by useful accelerator-hours (`None` if zero useful hours). |
| `network_power_mw` | Fabric power draw including PUE, in megawatts. |
| `equivalent_extra_raw_gpus_to_match_nonblocking` | Extra raw accelerators required to match the useful compute of a lossless non-blocking fabric. |

## Limitations

- All results are `SIMULATED` analytical estimates derived from declared assumptions, not empirical cluster telemetry.
- `cnp_ecn_tuned` applies only to RoCEv2; InfiniBand NDR and Ultra Ethernet report `cnp_ecn_tuning_applicable=False` and are unaffected by that flag.
- Returned reports are deep-copied snapshots with `input_digest` (SHA-256) and `assumptions_snapshot` so callers cannot mutate shared state.
