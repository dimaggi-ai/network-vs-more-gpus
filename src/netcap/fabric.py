"""Fabric qualification: capacity means coherent clusters, not raw accelerators.

A scenario's useful capacity depends on the fabric that joins its accelerators:
the scale-up domain, the per-accelerator scale-out injection bandwidth, the
full-bisection pod and the cross-pod oversubscription. This module makes those
inputs explicit and dated.

* Every scenario loaded from a file must carry a ``fabric_provenance`` block
  that gives, for each fabric parameter, a non-empty ``source`` and an ISO
  ``as_of`` date. A file without one is refused (:class:`FabricQualificationError`).
  This closes the gap where a capacity figure could change with the accelerator
  count while the fabric behind it was undated or unstated.
* :func:`fabric_qualification` emits a ``netcap-fabric-simulation/v1`` block
  describing the model inputs and their provenance. This output has its own
  schema because it does not assert workload fit or checkpoint capacity.

Qualification describes the modelled fabric. It is SIMULATED evidence about a
configuration, never a measurement of a deployed cluster.
"""

from __future__ import annotations

import datetime as _dt
import math
from typing import Any, Dict, Mapping

SCHEMA = "netcap-fabric-simulation/v1"
MAX_MAGNITUDE = 10**15

#: Fabric parameters that every scenario file must source and date, as
#: ``section.field`` paths into the scenario.
FABRIC_FIELDS = (
    "accelerator.scaleup_bw_gbps",
    "accelerator.nic_bw_gbps",
    "topology.scaleup_domain",
    "topology.pod_size",
    "topology.oversubscription",
)


class FabricQualificationError(ValueError):
    """A capacity scenario lacks a qualifying, dated fabric description."""


def _iso_date(value: Any, where: str) -> str:
    # PyYAML parses a bare calendar date to date and a timestamp to its subclass datetime.
    if type(value) is _dt.date:
        value = value.isoformat()
    error = f"{where}: as_of must be YYYY-MM-DD on or before today (UTC)"
    if not isinstance(value, str):
        raise FabricQualificationError(error)
    try:
        day = _dt.date.fromisoformat(value)
    except ValueError as exc:
        raise FabricQualificationError(error) from exc
    if value != day.isoformat() or day > _dt.datetime.now(_dt.timezone.utc).date():
        raise FabricQualificationError(error)
    return value


def _section_value(data: Mapping[str, Any], path: str) -> Any:
    section, attr = path.split(".", 1)
    block = data.get(section)
    if not isinstance(block, Mapping) or attr not in block:
        raise FabricQualificationError(f"{path} is missing from the scenario")
    return block[attr]


def _check_value(path: str, value: Any) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise FabricQualificationError(f"{path} must be a number")
    if abs(value) > MAX_MAGNITUDE:
        raise FabricQualificationError(f"{path} must be finite with magnitude at most 1e15")
    if not math.isfinite(value):
        raise FabricQualificationError(f"{path} must be finite")
    if path in ("topology.scaleup_domain", "topology.pod_size") and not isinstance(value, int):
        raise FabricQualificationError(f"{path} must be a positive integer")
    if path == "topology.net_efficiency" and value > 1:
        raise FabricQualificationError(f"{path} must be a fraction of line rate at most 1")
    if path == "topology.oversubscription":
        if value < 1:
            raise FabricQualificationError(f"{path} must be >= 1 (1:N oversubscription), got {value!r}")
    elif value <= 0:
        raise FabricQualificationError(f"{path} must be > 0, got {value!r}")


def validate_fabric_provenance(data: Mapping[str, Any]) -> Dict[str, Dict[str, str]]:
    """Refuse a raw scenario mapping whose fabric is not sourced and dated.

    Returns the normalised provenance (``as_of`` as an ISO string).
    """
    if not isinstance(data, Mapping):
        raise FabricQualificationError("the scenario must be a mapping")
    provenance = _validated_provenance(data.get("fabric_provenance"))
    for path in FABRIC_FIELDS:
        _check_value(path, _section_value(data, path))
    # The efficiency derate is optional and defaults in TopologySpec. It is
    # shown in simulation output, but is not another sourced line rate.
    if "net_efficiency" in data["topology"]:
        _check_value("topology.net_efficiency", data["topology"]["net_efficiency"])
    return provenance


def _validated_provenance(prov: Any) -> Dict[str, Dict[str, str]]:
    """Check provenance both at file load and before emitting a qualification."""
    if not isinstance(prov, Mapping) or not prov:
        raise FabricQualificationError(
            "scenario has no fabric_provenance block: capacity must be qualified by a dated fabric "
            f"(required: {', '.join(FABRIC_FIELDS)})"
        )
    out: Dict[str, Dict[str, str]] = {}
    for path in FABRIC_FIELDS:
        entry = prov.get(path)
        if not isinstance(entry, Mapping):
            raise FabricQualificationError(f"fabric_provenance[{path!r}] is missing")
        source = entry.get("source")
        if not isinstance(source, str) or not source.strip():
            raise FabricQualificationError(f"fabric_provenance[{path!r}].source must be a non-empty string")
        out[path] = {"source": source.strip(), "as_of": _iso_date(entry.get("as_of"), f"fabric_provenance[{path!r}]")}
        if "basis" in entry:
            out[path]["basis"] = str(entry["basis"])
    if any(not isinstance(key, str) for key in prov):
        raise FabricQualificationError("fabric_provenance has unknown keys: paths must be strings")
    unknown = sorted(set(prov) - set(FABRIC_FIELDS))
    if unknown:
        raise FabricQualificationError(f"fabric_provenance has unknown keys: {unknown}")
    return out


def fabric_qualification(scenario: Any) -> Dict[str, Any]:
    """Return the ``netcap-fabric-simulation/v1`` block for a loaded scenario.

    A scenario built in code without provenance is reported as UNQUALIFIED
    rather than refused, so library callers and sweeps keep working; files are
    refused at load time by :func:`validate_fabric_provenance`.
    """
    acc, top = scenario.accelerator, scenario.topology
    for path in FABRIC_FIELDS:
        section, field = path.split(".")
        _check_value(path, getattr(getattr(scenario, section), field))
    _check_value("topology.net_efficiency", top.net_efficiency)
    params = {
        "scale_up": {"domain_size": int(top.scaleup_domain), "bandwidth_gbps_per_accelerator_unidirectional": float(acc.scaleup_bw_gbps)},
        "scale_out": {"bandwidth_gbps_per_accelerator": float(acc.nic_bw_gbps), "full_bisection_pod_size": int(top.pod_size),
                      "oversubscription": float(top.oversubscription), "net_efficiency": float(top.net_efficiency)},
        "sites": int(top.halls),
    }
    diagnostic = {}
    try:
        prov = _validated_provenance(getattr(scenario, "fabric_provenance", None))
    except FabricQualificationError as exc:
        # Programmatically changed inputs keep the existing UNQUALIFIED path.
        diagnostic = {"reason": str(exc)}
        prov = {}
    if top.halls > 1 and not diagnostic:
        diagnostic = {"reason": "A multi-hall scenario requires per-site qualification."}
    return {
        "schema": SCHEMA,
        "status": "QUALIFIED" if prov and top.halls == 1 else "UNQUALIFIED",
        **diagnostic,
        "evidence_class": "simulated",
        "accelerator": acc.name,
        "accelerators": int(scenario.parallelism.world_size),
        "fabric": params,
        "single_fabric": int(top.halls) == 1,
        "provenance": dict(prov),
        "oldest_as_of": min((entry["as_of"] for entry in prov.values()), default=None),
        "note": "SIMULATED. Qualification checks declared fabric inputs only. Workload placement and checkpoint capacity are unverified.",
    }
