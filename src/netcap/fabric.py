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
* :func:`fabric_qualification` emits a ``fabric-qualification/v1`` block that
  travels with results. The portfolio-wide validator in ``usable-compute``
  (``fabric/validate_fabric.py``) checks the same shape.

Qualification describes the modelled fabric. It is SIMULATED evidence about a
configuration, never a measurement of a deployed cluster.
"""

from __future__ import annotations

import datetime as _dt
import math
from typing import Any, Dict, Mapping

SCHEMA = "fabric-qualification/v1"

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
    if isinstance(value, _dt.date):  # PyYAML parses bare ISO dates to date objects
        return value.isoformat()
    if not isinstance(value, str):
        raise FabricQualificationError(f"{where}: as_of must be an ISO date (YYYY-MM-DD)")
    try:
        return _dt.date.fromisoformat(value).isoformat()
    except ValueError as exc:
        raise FabricQualificationError(f"{where}: as_of {value!r} is not an ISO date") from exc


def _section_value(data: Mapping[str, Any], path: str) -> Any:
    section, attr = path.split(".", 1)
    block = data.get(section)
    if not isinstance(block, Mapping) or attr not in block:
        raise FabricQualificationError(f"{path} is missing from the scenario")
    return block[attr]


def _check_value(path: str, value: Any) -> None:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise FabricQualificationError(f"{path} must be a number, got {value!r}") from exc
    if isinstance(value, bool) or not math.isfinite(number):
        raise FabricQualificationError(f"{path} must be a finite number, got {value!r}")
    if path == "topology.oversubscription":
        if number < 1.0:
            raise FabricQualificationError(f"{path} must be >= 1 (1:N oversubscription), got {value!r}")
    elif number <= 0.0:
        raise FabricQualificationError(f"{path} must be > 0, got {value!r}")


def validate_fabric_provenance(data: Mapping[str, Any]) -> Dict[str, Dict[str, str]]:
    """Refuse a raw scenario mapping whose fabric is not sourced and dated.

    Returns the normalised provenance (``as_of`` as an ISO string).
    """
    prov = data.get("fabric_provenance")
    if not isinstance(prov, Mapping) or not prov:
        raise FabricQualificationError(
            "scenario has no fabric_provenance block: capacity must be qualified by a dated fabric "
            f"(required: {', '.join(FABRIC_FIELDS)})"
        )
    out: Dict[str, Dict[str, str]] = {}
    for path in FABRIC_FIELDS:
        _check_value(path, _section_value(data, path))
        entry = prov.get(path)
        if not isinstance(entry, Mapping):
            raise FabricQualificationError(f"fabric_provenance[{path!r}] is missing")
        source = entry.get("source")
        if not isinstance(source, str) or not source.strip():
            raise FabricQualificationError(f"fabric_provenance[{path!r}].source must be a non-empty string")
        out[path] = {"source": source.strip(), "as_of": _iso_date(entry.get("as_of"), f"fabric_provenance[{path!r}]")}
        if "basis" in entry:
            out[path]["basis"] = str(entry["basis"])
    unknown = sorted(set(prov) - set(FABRIC_FIELDS))
    if unknown:
        raise FabricQualificationError(f"fabric_provenance has unknown keys: {unknown}")
    return out


def fabric_qualification(scenario: Any) -> Dict[str, Any]:
    """Return the ``fabric-qualification/v1`` block for a loaded scenario.

    A scenario built in code without provenance is reported as UNQUALIFIED
    rather than refused, so library callers and sweeps keep working; files are
    refused at load time by :func:`validate_fabric_provenance`.
    """
    acc, top = scenario.accelerator, scenario.topology
    prov = getattr(scenario, "fabric_provenance", None) or {}
    params = {
        "scale_up": {"domain_size": int(top.scaleup_domain), "bandwidth_gbps_per_accelerator_unidirectional": float(acc.scaleup_bw_gbps)},
        "scale_out": {"bandwidth_gbps_per_accelerator": float(acc.nic_bw_gbps), "full_bisection_pod_size": int(top.pod_size),
                      "oversubscription": float(top.oversubscription), "net_efficiency": float(top.net_efficiency)},
        "sites": int(top.halls),
    }
    qualified = all(p in prov for p in FABRIC_FIELDS)
    dates = sorted({str(v.get("as_of")) for v in prov.values() if isinstance(v, Mapping) and v.get("as_of")})
    return {
        "schema": SCHEMA,
        "status": "QUALIFIED" if qualified else "UNQUALIFIED",
        "evidence_class": "simulated",
        "accelerator": acc.name,
        "accelerators": int(scenario.parallelism.world_size),
        "fabric": params,
        "single_fabric": int(top.halls) == 1,
        "provenance": dict(prov),
        "oldest_as_of": dates[0] if dates else None,
        "note": "Modelled fabric of a scenario configuration; not a measurement of a deployed cluster.",
    }
