"""Per-flow fabric cost-per-bit and congestion-tail economics on coherent clusters.

Pure-stdlib SIMULATED analytical model comparing coherent single-site scale-out
fabrics (InfiniBand NDR 400G, RoCEv2 400G PFC/ECN, and Ultra Ethernet 400G
Packet Spraying) under identical accelerator counts and workload flow mixes.

Capacity is counted only inside a qualified single-site coherent fabric with
dated scale-up, scale-out, oversubscription, and checkpoint parameters.
Unqualified fabrics are refused cleanly with explicit reasons and ``None``
cost metrics; no ``Infinity`` or ``NaN`` value is ever emitted.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from datetime import date
import hashlib
import json
import math
import re
from typing import Any, Sequence

SCHEMA_VERSION = "fabric-cost-per-bit:v1"
MODEL_EVIDENCE_CLASS = "SIMULATED"
EVIDENCE_CLASSES = frozenset({"EXTERNAL", "ASSUMPTION", "SIMULATED", "EMULATED-MEASURED"})
FABRIC_TRANSPORTS = frozenset({"infiniband_ndr", "rocev2_pfc_ecn", "ultra_ethernet_spray"})

_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_MIN_YEAR, _MAX_YEAR = 2000, 2100
_MIN_NONZERO_MAGNITUDE, _MAX_FINITE_MAGNITUDE, _MAX_STR_LEN = 1e-9, 1e12, 512

_TRANSPORT_CONSTANTS: dict[str, dict[str, Any]] = {
    "infiniband_ndr": {
        "display_name": "InfiniBand NDR 400G",
        "protocol_efficiency": 0.94,
        "ecmp_residual_ar_on": 0.18,
        "ecmp_residual_ar_off": 0.85,
        "cnp_ecn_tuning_applicable": False,
        "flow_control_mechanism": "credit_based_link_level",
    },
    "rocev2_pfc_ecn": {
        "display_name": "RoCEv2 400G PFC/ECN",
        "protocol_efficiency": 0.90,
        "ecmp_residual_ar_on": 0.55,
        "ecmp_residual_ar_off": 1.00,
        "cnp_ecn_tuning_applicable": True,
        "flow_control_mechanism": "pfc_and_dcqcn_ecn",
    },
    "ultra_ethernet_spray": {
        "display_name": "Ultra Ethernet 400G Packet Spraying",
        "protocol_efficiency": 0.91,
        "ecmp_residual_ar_on": 0.06,
        "ecmp_residual_ar_off": 0.75,
        "cnp_ecn_tuning_applicable": False,
        "flow_control_mechanism": "packet_spraying_with_ooo_delivery",
    },
}

_MODEL_CONSTANTS: dict[str, float] = {
    "cross_spine_weight_allreduce": 0.50,
    "cross_spine_weight_alltoall": 1.00,
    "cross_spine_weight_checkpoint": 0.85,
    "burstiness_weight_allreduce": 0.35,
    "burstiness_weight_alltoall": 1.00,
    "burstiness_weight_checkpoint": 0.65,
    "ecmp_base_collision_scale": 0.32,
    "ecmp_tail_latency_weight": 2.20,
    "checkpoint_tail_latency_weight": 1.50,
    "straggler_log_scale": 0.04,
}

LIMITATIONS: tuple[str, ...] = (
    "All outputs are SIMULATED analytical estimates, not live-fabric measurements.",
    "Fabric qualification checks declared parameters; it does not certify hardware or vendor SLAs.",
    "Regional or multi-site inventories are refused as a single coherent fabric.",
    "Cost-per-useful-petabit reflects amortized fabric port plus fabric energy cost only.",
    "Cost-per-useful-accelerator-hour reflects raw accelerator plus fabric cost over useful hours.",
)


def _validate_trimmed_str(value: object, field_name: str, *, allow_empty: bool = False) -> str:
    if type(value) is not str:
        raise ValueError(f"{field_name} must be a str")
    if len(value) > _MAX_STR_LEN or value != value.strip():
        raise ValueError(f"{field_name} must be trimmed and <= {_MAX_STR_LEN} chars")
    if not allow_empty and not value:
        raise ValueError(f"{field_name} must be a non-empty trimmed str")
    return value


def _validate_strict_bool(value: object, field_name: str) -> bool:
    if type(value) is not bool:
        raise ValueError(f"{field_name} must be a strict bool")
    return value


def _validate_strict_positive_int(
    value: object, field_name: str, *, max_value: int = 10_000_000
) -> int:
    if type(value) is not int or value < 1 or value > max_value:
        raise ValueError(f"{field_name} must be a strict positive int in [1, {max_value}]")
    return value


def _validate_bounded_float(
    value: object,
    field_name: str,
    *,
    min_value: float,
    max_value: float,
    allow_zero: bool = False,
) -> float:
    if type(value) not in (int, float):
        raise ValueError(f"{field_name} must be a finite int or float (bool rejected)")
    numeric = float(value)
    if not math.isfinite(numeric):
        raise ValueError(f"{field_name} must be finite (NaN/Inf rejected)")
    if allow_zero and numeric == 0.0:
        return 0.0
    floor = max(min_value, _MIN_NONZERO_MAGNITUDE)
    if numeric < floor or numeric > max_value:
        raise ValueError(f"{field_name}={numeric!r} outside realistic bounds [{floor}, {max_value}]")
    return numeric


def _parse_canonical_date(raw: object, field_name: str) -> date:
    if type(raw) is not str or not _ISO_DATE_RE.match(raw):
        raise ValueError(f"{field_name} must match canonical YYYY-MM-DD, got {raw!r}")
    try:
        parsed = date.fromisoformat(raw)
    except ValueError as exc:
        raise ValueError(f"{field_name} is not a valid calendar date: {raw!r}") from exc
    if parsed.year < _MIN_YEAR or parsed.year > _MAX_YEAR:
        raise ValueError(f"{field_name} year must be in [{_MIN_YEAR}, {_MAX_YEAR}], got {raw!r}")
    return parsed


@dataclass(frozen=True)
class DatedParam:
    """Explicitly dated, sourced, and evidence-classified scalar parameter."""

    value: float
    source: str
    as_of: str
    evidence_class: str
    notes: str = ""

    def __post_init__(self) -> None:
        if type(self.value) not in (int, float):
            raise ValueError("DatedParam.value must be a finite int or float")
        numeric = float(self.value)
        if not math.isfinite(numeric) or (
            numeric != 0.0
            and (abs(numeric) < _MIN_NONZERO_MAGNITUDE or abs(numeric) > _MAX_FINITE_MAGNITUDE)
        ):
            raise ValueError(f"DatedParam.value={numeric!r} outside realistic finite bounds")
        object.__setattr__(self, "value", numeric)
        _validate_trimmed_str(self.source, "DatedParam.source")
        _parse_canonical_date(self.as_of, "DatedParam.as_of")
        if type(self.evidence_class) is not str or self.evidence_class not in EVIDENCE_CLASSES:
            raise ValueError(f"DatedParam.evidence_class invalid: {self.evidence_class!r}")
        _validate_trimmed_str(self.notes, "DatedParam.notes", allow_empty=True)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "value": self.value,
            "source": self.source,
            "as_of": self.as_of,
            "evidence_class": self.evidence_class,
        }
        if self.notes:
            out["notes"] = self.notes
        return out


def _validate_dated_param_bounds(
    param: object, field_name: str, *, min_value: float, max_value: float, allow_zero: bool = False
) -> DatedParam:
    if not isinstance(param, DatedParam):
        raise ValueError(f"{field_name} must be a DatedParam instance")
    _validate_bounded_float(
        param.value, f"{field_name}.value", min_value=min_value, max_value=max_value, allow_zero=allow_zero
    )
    return param


@dataclass(frozen=True)
class CoherentFabricSpec:
    """Single-site coherent fabric declaration with dated bandwidth parameters."""

    fabric_id: str
    fabric_transport: str
    single_coherent_site: bool
    accelerators: int
    max_accelerators_per_fabric: int
    scale_up_domain_size: int
    failure_domains: tuple[str, ...]
    scale_up_bw_gbps_unidir: DatedParam
    scale_out_bw_gbps: DatedParam
    scale_out_oversubscription: DatedParam
    checkpoint_bw_gbps: DatedParam | None = None
    checkpoint_bw_note: str = ""

    def __post_init__(self) -> None:
        _validate_trimmed_str(self.fabric_id, "fabric_id")
        if type(self.fabric_transport) is not str or self.fabric_transport not in FABRIC_TRANSPORTS:
            raise ValueError(f"fabric_transport invalid: {self.fabric_transport!r}")
        _validate_strict_bool(self.single_coherent_site, "single_coherent_site")
        _validate_strict_positive_int(self.accelerators, "accelerators")
        _validate_strict_positive_int(self.max_accelerators_per_fabric, "max_accelerators_per_fabric")
        _validate_strict_positive_int(self.scale_up_domain_size, "scale_up_domain_size")
        if self.scale_up_domain_size > self.max_accelerators_per_fabric:
            raise ValueError("scale_up_domain_size cannot exceed max_accelerators_per_fabric")
        if type(self.failure_domains) is not tuple or len(self.failure_domains) == 0:
            raise ValueError("failure_domains must be a non-empty tuple of non-empty trimmed strs")
        for idx, domain in enumerate(self.failure_domains):
            _validate_trimmed_str(domain, f"failure_domains[{idx}]")

        _validate_dated_param_bounds(self.scale_up_bw_gbps_unidir, "scale_up_bw_gbps_unidir", min_value=1.0, max_value=1e6)
        _validate_dated_param_bounds(self.scale_out_bw_gbps, "scale_out_bw_gbps", min_value=1.0, max_value=1e6)
        _validate_dated_param_bounds(self.scale_out_oversubscription, "scale_out_oversubscription", min_value=1.0, max_value=64.0)
        if self.checkpoint_bw_gbps is None:
            _validate_trimmed_str(self.checkpoint_bw_note, "checkpoint_bw_note (required when checkpoint_bw_gbps is None)")
        else:
            _validate_dated_param_bounds(self.checkpoint_bw_gbps, "checkpoint_bw_gbps", min_value=0.1, max_value=1e8)
            _validate_trimmed_str(self.checkpoint_bw_note, "checkpoint_bw_note", allow_empty=True)

    def dated_params(self) -> dict[str, DatedParam]:
        params: dict[str, DatedParam] = {
            "scale_up_bw_gbps_unidir": self.scale_up_bw_gbps_unidir,
            "scale_out_bw_gbps": self.scale_out_bw_gbps,
            "scale_out_oversubscription": self.scale_out_oversubscription,
        }
        if self.checkpoint_bw_gbps is not None:
            params["checkpoint_bw_gbps"] = self.checkpoint_bw_gbps
        return params


@dataclass(frozen=True)
class WorkloadFabricRequirements:
    """Minimum coherent-fabric capability thresholds required by a workload."""

    min_scale_up_domain_size: int
    min_scale_up_bw_gbps_unidir: float
    min_scale_out_bw_gbps: float
    max_oversubscription: float
    min_checkpoint_bw_gbps_per_accel: float = 0.0

    def __post_init__(self) -> None:
        _validate_strict_positive_int(self.min_scale_up_domain_size, "min_scale_up_domain_size")
        bounds = (
            ("min_scale_up_bw_gbps_unidir", 1.0, 1e6, False),
            ("min_scale_out_bw_gbps", 1.0, 1e6, False),
            ("max_oversubscription", 1.0, 64.0, False),
            ("min_checkpoint_bw_gbps_per_accel", 1e-3, 1e5, True),
        )
        for name, lo, hi, allow_zero in bounds:
            val = _validate_bounded_float(getattr(self, name), name, min_value=lo, max_value=hi, allow_zero=allow_zero)
            object.__setattr__(self, name, val)


@dataclass(frozen=True)
class WorkloadFlowProfile:
    """Traffic mix, transport control flags, and fabric qualification gates."""

    workload_id: str
    allreduce_share: float
    alltoall_moe_share: float
    checkpoint_burst_share: float
    adaptive_routing_enabled: bool
    cnp_ecn_tuned: bool
    requirements: WorkloadFabricRequirements
    base_compute_goodput_ratio: float = 0.85
    communication_exposure_fraction: float = 0.40
    mean_active_flows_per_nic: int = 8
    horizon_hours: float = 720.0
    target_offered_link_utilization: float = 0.65
    degradation_stall_fraction: float = 0.0

    def __post_init__(self) -> None:
        _validate_trimmed_str(self.workload_id, "workload_id")
        if not isinstance(self.requirements, WorkloadFabricRequirements):
            raise ValueError("requirements must be a WorkloadFabricRequirements")
        _validate_strict_bool(self.adaptive_routing_enabled, "adaptive_routing_enabled")
        _validate_strict_bool(self.cnp_ecn_tuned, "cnp_ecn_tuned")
        _validate_strict_positive_int(self.mean_active_flows_per_nic, "mean_active_flows_per_nic", max_value=4096)

        float_specs = (
            ("allreduce_share", 1e-6, 1.0, True),
            ("alltoall_moe_share", 1e-6, 1.0, True),
            ("checkpoint_burst_share", 1e-6, 1.0, True),
            ("base_compute_goodput_ratio", 1e-3, 1.0, True),
            ("communication_exposure_fraction", 1e-6, 1.0, True),
            ("horizon_hours", 1e-3, 87600.0, False),
            ("target_offered_link_utilization", 1e-6, 1.0, True),
            ("degradation_stall_fraction", 1e-6, 1.0, True),
        )
        for name, lo, hi, allow_zero in float_specs:
            val = _validate_bounded_float(getattr(self, name), name, min_value=lo, max_value=hi, allow_zero=allow_zero)
            object.__setattr__(self, name, val)

        share_total = self.allreduce_share + self.alltoall_moe_share + self.checkpoint_burst_share
        if abs(share_total - 1.0) > 1e-6:
            raise ValueError(f"traffic shares must sum to 1.0 within 1e-6, got {share_total:.9f}")


@dataclass(frozen=True)
class FabricEconomicsSpec:
    """Dated per-accelerator cost and fabric power parameters."""

    accelerator_hour_cost_usd: DatedParam
    network_port_capex_amortized_usd_per_accel_hour: DatedParam
    network_power_watts_per_accel: DatedParam
    energy_price_usd_per_kwh: DatedParam
    pue: DatedParam

    def __post_init__(self) -> None:
        specs = (
            ("accelerator_hour_cost_usd", 1e-2, 1000.0),
            ("network_port_capex_amortized_usd_per_accel_hour", 1e-4, 500.0),
            ("network_power_watts_per_accel", 0.1, 10000.0),
            ("energy_price_usd_per_kwh", 1e-3, 10.0),
            ("pue", 1.0, 3.0),
        )
        for name, lo, hi in specs:
            _validate_dated_param_bounds(getattr(self, name), name, min_value=lo, max_value=hi)

    def dated_params(self) -> dict[str, DatedParam]:
        return {
            "accelerator_hour_cost_usd": self.accelerator_hour_cost_usd,
            "network_port_capex_amortized_usd_per_accel_hour": self.network_port_capex_amortized_usd_per_accel_hour,
            "network_power_watts_per_accel": self.network_power_watts_per_accel,
            "energy_price_usd_per_kwh": self.energy_price_usd_per_kwh,
            "pue": self.pue,
        }


def _check_dated_params_freshness(
    params: dict[str, DatedParam],
    *,
    reference_date: str,
    allow_retrospective_assumptions: bool,
    clock_date: str | None,
) -> list[str]:
    ref = _parse_canonical_date(reference_date, "reference_date")
    _validate_strict_bool(allow_retrospective_assumptions, "allow_retrospective_assumptions")
    ceiling = _parse_canonical_date(clock_date, "clock_date") if clock_date is not None else None
    if ceiling is not None and ref > ceiling:
        raise ValueError(f"reference_date {reference_date!r} exceeds clock_date {clock_date!r}")

    retrospective: list[str] = []
    for name in sorted(params):
        param = params[name]
        param_date = _parse_canonical_date(param.as_of, f"{name}.as_of")
        if ceiling is not None and param_date > ceiling:
            raise ValueError(f"{name}.as_of={param.as_of!r} is a future date past clock_date={clock_date!r}")
        if param_date > ref:
            if not allow_retrospective_assumptions:
                raise ValueError(
                    f"{name}.as_of={param.as_of!r} is newer than reference_date={reference_date!r}; "
                    "pass allow_retrospective_assumptions=True to record retrospective inputs"
                )
            retrospective.append(f"{name}:{param.as_of}")
    return retrospective


def qualify_coherent_fabric(
    fabric: CoherentFabricSpec,
    workload: WorkloadFlowProfile,
    *,
    reference_date: str,
    allow_retrospective_assumptions: bool = False,
    clock_date: str | None = None,
) -> dict[str, Any]:
    """Run the Coherent-Cluster & Contract v1 Gate prior to economic modeling."""
    if not isinstance(fabric, CoherentFabricSpec):
        raise ValueError("fabric must be a CoherentFabricSpec")
    if not isinstance(workload, WorkloadFlowProfile):
        raise ValueError("workload must be a WorkloadFlowProfile")

    retrospective = _check_dated_params_freshness(
        fabric.dated_params(),
        reference_date=reference_date,
        allow_retrospective_assumptions=allow_retrospective_assumptions,
        clock_date=clock_date,
    )
    req = workload.requirements
    reasons: list[str] = []

    if not fabric.single_coherent_site:
        reasons.append("multi_site_inventory_refused: multi-site capacity is not one coherent fabric")
    if fabric.accelerators > fabric.max_accelerators_per_fabric:
        reasons.append(
            f"accelerators_exceed_coherent_fabric_cap: {fabric.accelerators} > {fabric.max_accelerators_per_fabric}"
        )
    if fabric.scale_up_domain_size < req.min_scale_up_domain_size:
        reasons.append(
            f"scale_up_domain_too_small: {fabric.scale_up_domain_size} < {req.min_scale_up_domain_size}"
        )
    if fabric.scale_up_bw_gbps_unidir.value < req.min_scale_up_bw_gbps_unidir:
        reasons.append(
            f"scale_up_bw_insufficient: {fabric.scale_up_bw_gbps_unidir.value:.3f} < {req.min_scale_up_bw_gbps_unidir:.3f} Gbps"
        )
    if fabric.scale_out_bw_gbps.value < req.min_scale_out_bw_gbps:
        reasons.append(
            f"scale_out_bw_insufficient: {fabric.scale_out_bw_gbps.value:.3f} < {req.min_scale_out_bw_gbps:.3f} Gbps"
        )
    if fabric.scale_out_oversubscription.value > req.max_oversubscription:
        reasons.append(
            f"scale_out_oversubscription_exceeds_limit: {fabric.scale_out_oversubscription.value:.3f} > {req.max_oversubscription:.3f}"
        )

    checkpoint_required = req.min_checkpoint_bw_gbps_per_accel > 0.0 or workload.checkpoint_burst_share > 0.0
    checkpoint_bw_per_accel: float | None = None
    if fabric.checkpoint_bw_gbps is None:
        if checkpoint_required:
            reasons.append(
                f"checkpoint_bw_missing_for_checkpoint_workload: checkpoint_bw_gbps is None ({fabric.checkpoint_bw_note})"
            )
    else:
        checkpoint_bw_per_accel = fabric.checkpoint_bw_gbps.value / fabric.accelerators
        if checkpoint_bw_per_accel < req.min_checkpoint_bw_gbps_per_accel:
            reasons.append(
                f"checkpoint_bw_per_accel_insufficient: {checkpoint_bw_per_accel:.3f} < {req.min_checkpoint_bw_gbps_per_accel:.3f} Gbps/accel"
            )

    return copy.deepcopy({
        "fabric_id": fabric.fabric_id,
        "coherent_fabric_qualified": len(reasons) == 0,
        "refusal_reasons": tuple(reasons),
        "checkpoint_bw_gbps_per_accel": checkpoint_bw_per_accel,
        "reference_date": reference_date,
        "allow_retrospective_assumptions": allow_retrospective_assumptions,
        "retrospective_params": tuple(retrospective),
    })


def _canonical_input_snapshot(
    fabric: CoherentFabricSpec,
    workload: WorkloadFlowProfile,
    economics: FabricEconomicsSpec,
    *,
    reference_date: str,
    allow_retrospective_assumptions: bool,
    clock_date: str | None,
) -> dict[str, Any]:
    req = workload.requirements
    return {
        "schema_version": SCHEMA_VERSION,
        "evidence_class": MODEL_EVIDENCE_CLASS,
        "reference_date": reference_date,
        "clock_date": clock_date,
        "allow_retrospective_assumptions": allow_retrospective_assumptions,
        "fabric": {
            "fabric_id": fabric.fabric_id,
            "fabric_transport": fabric.fabric_transport,
            "single_coherent_site": fabric.single_coherent_site,
            "accelerators": fabric.accelerators,
            "max_accelerators_per_fabric": fabric.max_accelerators_per_fabric,
            "scale_up_domain_size": fabric.scale_up_domain_size,
            "failure_domains": list(fabric.failure_domains),
            "scale_up_bw_gbps_unidir": fabric.scale_up_bw_gbps_unidir.to_dict(),
            "scale_out_bw_gbps": fabric.scale_out_bw_gbps.to_dict(),
            "scale_out_oversubscription": fabric.scale_out_oversubscription.to_dict(),
            "checkpoint_bw_gbps": None if fabric.checkpoint_bw_gbps is None else fabric.checkpoint_bw_gbps.to_dict(),
            "checkpoint_bw_note": fabric.checkpoint_bw_note,
        },
        "workload": {
            "workload_id": workload.workload_id,
            "allreduce_share": workload.allreduce_share,
            "alltoall_moe_share": workload.alltoall_moe_share,
            "checkpoint_burst_share": workload.checkpoint_burst_share,
            "adaptive_routing_enabled": workload.adaptive_routing_enabled,
            "cnp_ecn_tuned": workload.cnp_ecn_tuned,
            "base_compute_goodput_ratio": workload.base_compute_goodput_ratio,
            "communication_exposure_fraction": workload.communication_exposure_fraction,
            "mean_active_flows_per_nic": workload.mean_active_flows_per_nic,
            "horizon_hours": workload.horizon_hours,
            "target_offered_link_utilization": workload.target_offered_link_utilization,
            "degradation_stall_fraction": workload.degradation_stall_fraction,
            "requirements": {
                "min_scale_up_domain_size": req.min_scale_up_domain_size,
                "min_scale_up_bw_gbps_unidir": req.min_scale_up_bw_gbps_unidir,
                "min_scale_out_bw_gbps": req.min_scale_out_bw_gbps,
                "max_oversubscription": req.max_oversubscription,
                "min_checkpoint_bw_gbps_per_accel": req.min_checkpoint_bw_gbps_per_accel,
            },
        },
        "economics": {k: v.to_dict() for k, v in economics.dated_params().items()},
        "transport_model_constants": copy.deepcopy(_TRANSPORT_CONSTANTS[fabric.fabric_transport]),
        "model_constants": copy.deepcopy(_MODEL_CONSTANTS),
    }


def _digest_payload(payload: dict[str, Any]) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def evaluate_fabric_cost_per_bit(
    fabric: CoherentFabricSpec,
    workload: WorkloadFlowProfile,
    economics: FabricEconomicsSpec,
    *,
    reference_date: str,
    allow_retrospective_assumptions: bool = False,
    clock_date: str | None = None,
) -> dict[str, Any]:
    """Evaluate per-flow fabric cost-per-bit and congestion-tail economics."""
    if not isinstance(economics, FabricEconomicsSpec):
        raise ValueError("economics must be a FabricEconomicsSpec")

    gate = qualify_coherent_fabric(
        fabric,
        workload,
        reference_date=reference_date,
        allow_retrospective_assumptions=allow_retrospective_assumptions,
        clock_date=clock_date,
    )
    econ_retro = _check_dated_params_freshness(
        economics.dated_params(),
        reference_date=reference_date,
        allow_retrospective_assumptions=allow_retrospective_assumptions,
        clock_date=clock_date,
    )
    all_retro = sorted(set(gate["retrospective_params"]).union(econ_retro))
    snapshot = _canonical_input_snapshot(
        fabric, workload, economics,
        reference_date=reference_date,
        allow_retrospective_assumptions=allow_retrospective_assumptions,
        clock_date=clock_date,
    )
    transport_cfg = _TRANSPORT_CONSTANTS[fabric.fabric_transport]
    network_power_mw = (
        fabric.accelerators * economics.network_power_watts_per_accel.value * economics.pue.value / 1e6
    )

    report: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "evidence_class": MODEL_EVIDENCE_CLASS,
        "fabric_id": fabric.fabric_id,
        "fabric_transport": fabric.fabric_transport,
        "transport_display_name": transport_cfg["display_name"],
        "workload_id": workload.workload_id,
        "reference_date": reference_date,
        "allow_retrospective_assumptions": allow_retrospective_assumptions,
        "retrospective_params": all_retro,
        "input_digest": _digest_payload(snapshot),
        "coherent_fabric_qualified": bool(gate["coherent_fabric_qualified"]),
        "refusal_reasons": list(gate["refusal_reasons"]),
        "raw_accelerators": fabric.accelerators,
        "effective_scale_out_bw_gbps": None,
        "oversubscription_efficiency": None,
        "ecmp_collision_loss": None,
        "packet_spraying_gain_pct": None,
        "cnp_ecn_tuning_applicable": bool(transport_cfg["cnp_ecn_tuning_applicable"]),
        "pfc_pause_storm_loss": None,
        "checkpoint_contention_loss": None,
        "congestion_tail_latency_multiplier": None,
        "effective_goodput_ratio": None,
        "useful_accelerator_hours": None,
        "useful_petabits_delivered": None,
        "cost_per_useful_petabit_usd": None,
        "cost_per_useful_accelerator_hour_usd": None,
        "zero_useful_output_reason": None,
        "network_power_mw": network_power_mw,
        "equivalent_extra_raw_gpus_to_match_nonblocking": None,
        "assumptions_snapshot": snapshot,
        "limitations": list(LIMITATIONS),
    }
    if not gate["coherent_fabric_qualified"]:
        isolated = copy.deepcopy(report)
        json.dumps(isolated, allow_nan=False)
        return isolated

    raw_bw = fabric.scale_out_bw_gbps.value
    os_ratio = fabric.scale_out_oversubscription.value
    c = _MODEL_CONSTANTS

    cross_spine = (
        c["cross_spine_weight_allreduce"] * workload.allreduce_share
        + c["cross_spine_weight_alltoall"] * workload.alltoall_moe_share
        + c["cross_spine_weight_checkpoint"] * workload.checkpoint_burst_share
    )
    os_eff = 1.0 / (1.0 + cross_spine * (os_ratio - 1.0))

    burstiness = (
        c["burstiness_weight_allreduce"] * workload.allreduce_share
        + c["burstiness_weight_alltoall"] * workload.alltoall_moe_share
        + c["burstiness_weight_checkpoint"] * workload.checkpoint_burst_share
    )
    flow_dispersion = 1.0 / math.sqrt(float(workload.mean_active_flows_per_nic))
    raw_ecmp = c["ecmp_base_collision_scale"] * burstiness * (0.4 + 0.6 * flow_dispersion)
    residual = (
        transport_cfg["ecmp_residual_ar_on"]
        if workload.adaptive_routing_enabled
        else transport_cfg["ecmp_residual_ar_off"]
    )
    ecmp_loss = min(0.60, raw_ecmp * residual)
    spray_gain_pct = 100.0 * (raw_ecmp - ecmp_loss)

    if not report["cnp_ecn_tuning_applicable"]:
        pfc_loss, pfc_tail = 0.0, 1.0
    elif workload.cnp_ecn_tuned:
        pfc_loss = min(0.12, 0.03 * burstiness * math.sqrt(os_ratio))
        pfc_tail = 1.0 + 0.25 * burstiness * math.sqrt(os_ratio)
    else:
        pfc_loss = min(0.55, (0.22 + 0.14 * (os_ratio - 1.0)) * (0.5 + 0.7 * burstiness))
        pfc_tail = 1.0 + (1.40 + 0.85 * (os_ratio - 1.0)) * (0.5 + 0.7 * burstiness)

    ckpt_loss = 0.0
    if workload.checkpoint_burst_share > 0.0 and fabric.checkpoint_bw_gbps is not None:
        ckpt_bw_per_accel = fabric.checkpoint_bw_gbps.value / fabric.accelerators
        ckpt_demand = max(
            workload.requirements.min_checkpoint_bw_gbps_per_accel,
            raw_bw * workload.checkpoint_burst_share * 0.20,
        )
        if ckpt_demand > 0.0:
            headroom = ckpt_bw_per_accel / ckpt_demand
            if headroom >= 1.0:
                ckpt_loss = min(0.08, 0.04 * workload.checkpoint_burst_share / headroom)
            else:
                ckpt_loss = min(
                    0.45,
                    workload.checkpoint_burst_share * (1.0 - headroom) + 0.04 * workload.checkpoint_burst_share,
                )

    proto_eff = float(transport_cfg["protocol_efficiency"])
    rail_eff = os_eff * (1.0 - ecmp_loss) * (1.0 - pfc_loss) * (1.0 - ckpt_loss)
    tail_mult = (
        (1.0 / max(1e-6, os_eff))
        * (1.0 + c["ecmp_tail_latency_weight"] * ecmp_loss)
        * pfc_tail
        * (1.0 + c["checkpoint_tail_latency_weight"] * ckpt_loss)
    )
    inter_domains = max(1.0, fabric.accelerators / float(fabric.scale_up_domain_size))
    straggler = 1.0 + c["straggler_log_scale"] * math.log2(inter_domains) * (tail_mult - 1.0)
    comm_exp = workload.communication_exposure_fraction
    step_mult = (1.0 - comm_exp) + comm_exp * (1.0 / max(1e-6, rail_eff)) * straggler

    stall_survival = 1.0 - workload.degradation_stall_fraction
    goodput = min(1.0, max(0.0, (workload.base_compute_goodput_ratio / step_mult) * stall_survival))
    payload_eff = max(0.0, proto_eff * rail_eff * stall_survival)

    raw_accel_hours = fabric.accelerators * workload.horizon_hours
    useful_accel_hours = raw_accel_hours * goodput
    useful_petabits = (
        fabric.accelerators * raw_bw * workload.target_offered_link_utilization
        * payload_eff * workload.horizon_hours * 3600.0
    ) / 1e6

    net_energy_per_hr = (
        economics.network_power_watts_per_accel.value * economics.pue.value / 1000.0
    ) * economics.energy_price_usd_per_kwh.value
    net_total_per_hr = economics.network_port_capex_amortized_usd_per_accel_hour.value + net_energy_per_hr
    total_net_cost = raw_accel_hours * net_total_per_hr
    total_cluster_cost = raw_accel_hours * (economics.accelerator_hour_cost_usd.value + net_total_per_hr)

    zero_reasons: list[str] = []
    cost_per_pb: float | None = None
    if useful_petabits <= 0.0:
        zero_reasons.append("useful_petabits_delivered is zero")
    else:
        cost_per_pb = total_net_cost / useful_petabits

    cost_per_accel_hr: float | None = None
    extra_gpus: float | None = None
    if useful_accel_hours <= 0.0:
        zero_reasons.append("useful_accelerator_hours is zero")
    else:
        cost_per_accel_hr = total_cluster_cost / useful_accel_hours
        ideal_goodput = workload.base_compute_goodput_ratio
        extra_gpus = (
            0.0 if ideal_goodput <= 0.0
            else max(0.0, fabric.accelerators * (ideal_goodput / goodput) - fabric.accelerators)
        )

    report.update({
        "effective_scale_out_bw_gbps": raw_bw * proto_eff * rail_eff,
        "oversubscription_efficiency": os_eff,
        "ecmp_collision_loss": ecmp_loss,
        "packet_spraying_gain_pct": spray_gain_pct,
        "pfc_pause_storm_loss": pfc_loss,
        "checkpoint_contention_loss": ckpt_loss,
        "congestion_tail_latency_multiplier": tail_mult,
        "effective_goodput_ratio": goodput,
        "useful_accelerator_hours": useful_accel_hours,
        "useful_petabits_delivered": useful_petabits,
        "cost_per_useful_petabit_usd": cost_per_pb,
        "cost_per_useful_accelerator_hour_usd": cost_per_accel_hr,
        "zero_useful_output_reason": "; ".join(zero_reasons) if zero_reasons else None,
        "equivalent_extra_raw_gpus_to_match_nonblocking": extra_gpus,
    })
    isolated = copy.deepcopy(report)
    json.dumps(isolated, allow_nan=False)
    return isolated


def compare_transport_fabrics(
    candidates: Sequence[tuple[CoherentFabricSpec, FabricEconomicsSpec]],
    workload: WorkloadFlowProfile,
    *,
    reference_date: str,
    allow_retrospective_assumptions: bool = False,
    clock_date: str | None = None,
) -> dict[str, Any]:
    """Evaluate and rank candidate coherent fabrics under identical workload mix."""
    if not candidates:
        raise ValueError("candidates must be a non-empty sequence")

    seen_ids: set[str] = set()
    evaluations: list[dict[str, Any]] = []
    for item in candidates:
        if not isinstance(item, tuple) or len(item) != 2:
            raise ValueError("each candidate must be a (CoherentFabricSpec, FabricEconomicsSpec) pair")
        fabric, economics = item
        if not isinstance(fabric, CoherentFabricSpec):
            raise ValueError("candidate[0] must be a CoherentFabricSpec")
        if fabric.fabric_id in seen_ids:
            raise ValueError(f"duplicate fabric_id in candidates: {fabric.fabric_id!r}")
        seen_ids.add(fabric.fabric_id)
        evaluations.append(
            evaluate_fabric_cost_per_bit(
                fabric, workload, economics,
                reference_date=reference_date,
                allow_retrospective_assumptions=allow_retrospective_assumptions,
                clock_date=clock_date,
            )
        )

    qualified = [e for e in evaluations if e["coherent_fabric_qualified"]]
    refused = [e for e in evaluations if not e["coherent_fabric_qualified"]]

    def _rank_key(entry: dict[str, Any]) -> tuple[int, float, int, float, str]:
        ac, pc = entry["cost_per_useful_accelerator_hour_usd"], entry["cost_per_useful_petabit_usd"]
        return (1 if ac is None else 0, 0.0 if ac is None else float(ac), 1 if pc is None else 0, 0.0 if pc is None else float(pc), str(entry["fabric_id"]))

    ranking_table = [
        {
            "rank": idx + 1,
            "fabric_id": e["fabric_id"],
            "fabric_transport": e["fabric_transport"],
            "transport_display_name": e["transport_display_name"],
            "raw_accelerators": e["raw_accelerators"],
            "effective_goodput_ratio": e["effective_goodput_ratio"],
            "congestion_tail_latency_multiplier": e["congestion_tail_latency_multiplier"],
            "cost_per_useful_accelerator_hour_usd": e["cost_per_useful_accelerator_hour_usd"],
            "cost_per_useful_petabit_usd": e["cost_per_useful_petabit_usd"],
            "network_power_mw": e["network_power_mw"],
            "equivalent_extra_raw_gpus_to_match_nonblocking": e["equivalent_extra_raw_gpus_to_match_nonblocking"],
            "zero_useful_output_reason": e["zero_useful_output_reason"],
        }
        for idx, e in enumerate(sorted(qualified, key=_rank_key))
    ]
    best_fabric_id = next(
        (str(r["fabric_id"]) for r in ranking_table if r["cost_per_useful_accelerator_hour_usd"] is not None),
        None,
    )
    aggregate_digest = _digest_payload({
        "schema_version": SCHEMA_VERSION,
        "reference_date": reference_date,
        "allow_retrospective_assumptions": allow_retrospective_assumptions,
        "candidate_digests": [e["input_digest"] for e in evaluations],
    })

    comparison = {
        "schema_version": SCHEMA_VERSION,
        "evidence_class": MODEL_EVIDENCE_CLASS,
        "workload_id": workload.workload_id,
        "reference_date": reference_date,
        "allow_retrospective_assumptions": allow_retrospective_assumptions,
        "input_digest": aggregate_digest,
        "best_fabric_id": best_fabric_id,
        "qualified_count": len(qualified),
        "refused_count": len(refused),
        "ranking_table": ranking_table,
        "refused_fabrics": [
            {"fabric_id": e["fabric_id"], "fabric_transport": e["fabric_transport"], "refusal_reasons": e["refusal_reasons"]}
            for e in refused
        ],
        "evaluations": evaluations,
        "assumptions_snapshot": {e["fabric_id"]: e["assumptions_snapshot"] for e in evaluations},
        "limitations": list(LIMITATIONS),
    }
    isolated = copy.deepcopy(comparison)
    json.dumps(isolated, allow_nan=False)
    return isolated


def build_reference_400g_candidates(
    *, accelerators: int = 1024, as_of: str = "2026-06-01", oversubscription: float = 1.0
) -> list[tuple[CoherentFabricSpec, FabricEconomicsSpec]]:
    """Build dated synthetic 400G candidate triplets at identical accelerator count."""
    _validate_strict_positive_int(accelerators, "accelerators")
    _parse_canonical_date(as_of, "as_of")
    _validate_bounded_float(oversubscription, "oversubscription", min_value=1.0, max_value=64.0)

    src = "synthetic-400g-reference-profile"
    accel_cost = DatedParam(2.50, src, as_of, "ASSUMPTION")
    energy = DatedParam(0.08, src, as_of, "ASSUMPTION")
    pue = DatedParam(1.20, src, as_of, "ASSUMPTION")
    max_cap = max(2048, accelerators)

    profiles = (
        ("ib-ndr-400g", "infiniband_ndr", 0.38, 95.0),
        ("rocev2-400g-pfc-ecn", "rocev2_pfc_ecn", 0.26, 78.0),
        ("uec-400g-spray", "ultra_ethernet_spray", 0.30, 84.0),
    )
    out: list[tuple[CoherentFabricSpec, FabricEconomicsSpec]] = []
    for fid, transport, port_usd, watts in profiles:
        fabric = CoherentFabricSpec(
            fabric_id=fid,
            fabric_transport=transport,
            single_coherent_site=True,
            accelerators=accelerators,
            max_accelerators_per_fabric=max_cap,
            scale_up_domain_size=8,
            failure_domains=("pod-a-spine-1", "pod-a-spine-2"),
            scale_up_bw_gbps_unidir=DatedParam(3600.0, src, as_of, "ASSUMPTION"),
            scale_out_bw_gbps=DatedParam(400.0, src, as_of, "ASSUMPTION"),
            scale_out_oversubscription=DatedParam(oversubscription, src, as_of, "ASSUMPTION"),
            checkpoint_bw_gbps=DatedParam(float(accelerators) * 16.0, src, as_of, "ASSUMPTION"),
        )
        econ = FabricEconomicsSpec(
            accelerator_hour_cost_usd=accel_cost,
            network_port_capex_amortized_usd_per_accel_hour=DatedParam(port_usd, src, as_of, "ASSUMPTION"),
            network_power_watts_per_accel=DatedParam(watts, src, as_of, "ASSUMPTION"),
            energy_price_usd_per_kwh=energy,
            pue=pue,
        )
        out.append((fabric, econ))
    return out
