"""Fabric qualification: refusal, recovery and the qualification block (tracker #143)."""

import copy
import math
from pathlib import Path

import pytest
import yaml

from netcap.config import load_scenario, replace_nested
from netcap.fabric import FABRIC_FIELDS, FabricQualificationError, fabric_qualification, validate_fabric_provenance

ROOT = Path(__file__).resolve().parent.parent
SCENARIOS = sorted((ROOT / "configs" / "scenarios").glob("*.yaml"))


def _raw(name="llama3_405b_16k"):
    return yaml.safe_load((ROOT / "configs" / "scenarios" / f"{name}.yaml").read_text())


def _write(tmp_path, data):
    p = tmp_path / "s.yaml"
    p.write_text(yaml.safe_dump(data, sort_keys=False))
    return p


@pytest.mark.parametrize("path", SCENARIOS, ids=lambda p: p.stem)
def test_every_shipped_scenario_is_fabric_qualified(path):
    s = load_scenario(path)
    q = fabric_qualification(s)
    assert q["schema"] == "fabric-qualification/v1"
    assert q["status"] == "QUALIFIED"
    assert set(q["provenance"]) == set(FABRIC_FIELDS)
    assert q["oldest_as_of"] is not None


def test_missing_provenance_block_is_refused(tmp_path):
    data = _raw()
    del data["fabric_provenance"]
    with pytest.raises(FabricQualificationError, match="no fabric_provenance"):
        load_scenario(_write(tmp_path, data))


@pytest.mark.parametrize("field", FABRIC_FIELDS)
def test_each_undated_or_unsourced_field_is_refused(tmp_path, field):
    for mutation in ("drop", "no_source", "no_date", "bad_date"):
        data = _raw()
        entry = data["fabric_provenance"][field]
        if mutation == "drop":
            del data["fabric_provenance"][field]
        elif mutation == "no_source":
            entry["source"] = "  "
        elif mutation == "no_date":
            del entry["as_of"]
        else:
            entry["as_of"] = "Q3 2024"
        with pytest.raises(FabricQualificationError):
            load_scenario(_write(tmp_path, data))


@pytest.mark.parametrize("field,bad", [
    ("accelerator.nic_bw_gbps", float("nan")), ("accelerator.nic_bw_gbps", -400.0), ("accelerator.nic_bw_gbps", 0.0),
    ("accelerator.scaleup_bw_gbps", float("inf")), ("topology.scaleup_domain", 0),
    ("topology.pod_size", -1), ("topology.oversubscription", 0.5), ("topology.oversubscription", float("nan")),
    ("accelerator.nic_bw_gbps", True),
])
def test_non_finite_or_out_of_domain_fabric_values_are_refused(field, bad):
    data = _raw()
    section, attr = field.split(".")
    data[section][attr] = bad
    with pytest.raises(FabricQualificationError):
        validate_fabric_provenance(data)


def test_unknown_provenance_key_is_refused():
    data = _raw()
    data["fabric_provenance"]["accelerator.peak_flops_bf16"] = {"source": "x", "as_of": "2024-01-01"}
    with pytest.raises(FabricQualificationError, match="unknown keys"):
        validate_fabric_provenance(data)


def test_corrected_input_recovers_original_scenario(tmp_path):
    good = load_scenario(ROOT / "configs" / "scenarios" / "llama3_405b_16k.yaml")
    data = _raw()
    broken = copy.deepcopy(data)
    del broken["fabric_provenance"]["topology.pod_size"]
    with pytest.raises(FabricQualificationError):
        load_scenario(_write(tmp_path, broken))
    assert load_scenario(_write(tmp_path, data)) == good


def test_code_built_scenario_without_provenance_is_reported_unqualified():
    s = replace_nested(load_scenario(ROOT / "configs" / "scenarios" / "llama3_405b_16k.yaml"), fabric_provenance=None)
    q = fabric_qualification(s)
    assert q["status"] == "UNQUALIFIED"
    assert q["provenance"] == {}


def test_multi_hall_scenario_is_not_reported_as_one_fabric():
    s = load_scenario(ROOT / "configs" / "scenarios" / "llama3_405b_16k.yaml")
    spanned = replace_nested(s, **{"topology.halls": 2, "topology.span_dimension": "dp",
                                   "topology.span_bw_gbps": 3200.0, "topology.alpha_span_us": 500.0})
    q = fabric_qualification(spanned)
    assert q["single_fabric"] is False and q["fabric"]["sites"] == 2


def test_qualification_values_match_the_scenario():
    s = load_scenario(ROOT / "configs" / "scenarios" / "llama3_405b_16k.yaml")
    q = fabric_qualification(s)
    assert q["fabric"]["scale_up"]["domain_size"] == s.topology.scaleup_domain
    assert q["fabric"]["scale_out"]["bandwidth_gbps_per_accelerator"] == s.accelerator.nic_bw_gbps
    assert math.isclose(q["fabric"]["scale_out"]["oversubscription"], s.topology.oversubscription)
    assert q["accelerators"] == s.parallelism.world_size
