"""Fabric qualification: refusal, recovery and the qualification block (tracker #143)."""

import copy
from importlib import import_module
from dataclasses import replace
import json
import datetime as dt
import math
from pathlib import Path

import pandas as pd
import pytest
import yaml

from netcap.accounting import build_ledger
from netcap.cli import main
from netcap.config import load_scenario, replace_nested, scenario_from_dict
from netcap.metrics import rescale_pool
from netcap.fabric import FABRIC_FIELDS, FabricQualificationError, fabric_qualification, validate_fabric_provenance

ROOT = Path(__file__).resolve().parent.parent
SCENARIOS = sorted((ROOT / "configs" / "scenarios").glob("*.yaml"))

# Strict provenance fixtures shared with the other fabric-qualification consumers.
INVALID_DATES = (
    "2099-01-01", "20261207", "2024-W01-1", "2023-02-29", "2024-2-9",
    " 2024-02-29", "2024-02-29 ", "2024-02-29T00:00:00Z", "late 2026",
    None, True, 20261207, dt.datetime(2024, 2, 29),
)


def _raw(name="llama3_405b_16k"):
    return yaml.safe_load((ROOT / "configs" / "scenarios" / f"{name}.yaml").read_text())


def _write(tmp_path, data):
    p = tmp_path / "s.yaml"
    p.write_text(yaml.safe_dump(data, sort_keys=False))
    return p


@pytest.mark.parametrize("original,replacement,key", [
    ("accelerator:", "accelerator: {}\naccelerator:", "accelerator"),
    ("  nic_bw_gbps: 400", "  nic_bw_gbps: 400\n  nic_bw_gbps: 1600", "nic_bw_gbps"),
    ("  pod_size: 3072", '  "pod_size": 3072\n  pod_size: 3072', "pod_size"),
    ("  accelerator.nic_bw_gbps:", "  accelerator.nic_bw_gbps: {}\n  accelerator.nic_bw_gbps:",
     "accelerator.nic_bw_gbps"),
    ("    source:", "    source: stale\n    source:", "source"),
    ("    as_of:", "    as_of: 2099-01-01\n    as_of:", "as_of"),
    ("  nic_bw_gbps: 400", "  <<: {nic_bw_gbps: 400}\n  nic_bw_gbps: 1600", "nic_bw_gbps"),
    ("  nic_bw_gbps: 400", "  <<: [{nic_bw_gbps: 1600}, {nic_bw_gbps: 400}]", "nic_bw_gbps"),
    ("  nic_bw_gbps: 400", "  <<: {}\n  <<: {nic_bw_gbps: 400}", "<<"),
])
def test_duplicate_scenario_keys_refused_before_accounting_then_recover(
    original, replacement, key, tmp_path, capsys
):
    baseline = ROOT / "configs/scenarios/reference_405b_16k.yaml"
    text = baseline.read_text(encoding="utf-8")
    path = tmp_path / "scenario.yaml"
    assert original in text
    path.write_text(text.replace(original, replacement, 1), encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate YAML key") as error:
        load_scenario(path)
    assert repr(key) in str(error.value)
    assert main([str(path)]) == 2
    refusal = capsys.readouterr()
    assert refusal.out == "" and refusal.err == f"netcap: {error.value}\n"

    path.write_text(text, encoding="utf-8")
    scenario = load_scenario(path)
    assert scenario == load_scenario(baseline)
    assert main([str(path)]) == 0
    output = json.loads(capsys.readouterr().out)
    block = output["fabric_qualification"]
    assert block == fabric_qualification(scenario)
    assert block["fabric"]["scale_out"]["bandwidth_gbps_per_accelerator"] == 400
    assert "400 Gbps" in block["provenance"]["accelerator.nic_bw_gbps"]["source"]
    assert output["useful_capacity_fraction"] == build_ledger(scenario).useful_capacity_fraction


def test_unambiguous_merge_and_alias_preserve_the_scenario(tmp_path):
    baseline = ROOT / "configs/scenarios/reference_405b_16k.yaml"
    text = baseline.read_text(encoding="utf-8")
    text = text.replace("  nic_bw_gbps: 400", "  <<: [{nic_bw_gbps: 400}, {accelerators_per_node: 8}]")
    text = text.replace("  accelerators_per_node: 8", "")
    text = text.replace("    as_of: 2024-07-31", "    as_of: &published 2024-07-31", 1)
    text = text.replace("    as_of: 2024-07-31", "    as_of: *published")
    path = tmp_path / "scenario.yaml"
    path.write_text(text, encoding="utf-8")
    assert load_scenario(path) == load_scenario(baseline)
    # Scenario restrictions are local to this loader.
    assert yaml.safe_load("a: 1\na: 2") == {"a": 2}


@pytest.mark.parametrize("text", [
    "model: [", "? [a, b]\n: value", "<<: 3", "name: !unknown value",
    "name: !!timestamp bad", "name: !!int ''", "[" * 2000 + "]" * 2000,
], ids=["syntax", "unhashable", "merge", "tag", "timestamp", "integer", "depth"])
def test_malformed_scenario_yaml_refused_without_output(text, tmp_path, capsys):
    path = tmp_path / "scenario.yaml"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match="invalid scenario YAML"):
        load_scenario(path)
    assert main([str(path)]) == 2
    refusal = capsys.readouterr()
    assert refusal.out == "" and refusal.err.startswith("netcap: invalid scenario YAML")


def test_non_mapping_section_refused_before_conversion(tmp_path, capsys):
    path = _write(tmp_path, dict(_raw(), model=None))
    with pytest.raises(ValueError, match="model must be a mapping"):
        load_scenario(path)
    assert main([str(path)]) == 2
    refusal = capsys.readouterr()
    assert refusal.out == "" and "model must be a mapping" in refusal.err


@pytest.mark.parametrize("path", SCENARIOS, ids=lambda p: p.stem)
def test_every_shipped_scenario_is_fabric_qualified(path):
    s = load_scenario(path)
    q = fabric_qualification(s)
    assert q["schema"] == "netcap-fabric-simulation/v1"
    assert q["status"] == "QUALIFIED"
    assert set(q["provenance"]) == set(FABRIC_FIELDS)
    assert q["oldest_as_of"] is not None


@pytest.mark.parametrize("path", SCENARIOS, ids=lambda p: p.stem)
@pytest.mark.parametrize("fidelity", ["analytical", "monte_carlo"])
def test_cli_reports_the_same_fabric_and_accounting(path, fidelity, capsys):
    scenario = load_scenario(path)
    ledger = build_ledger(scenario, fidelity, 7, 2)
    assert main([str(path), "--fidelity", fidelity, "--seed", "7", "--replicates", "2"]) == 0
    output = json.loads(capsys.readouterr().out)
    assert output["fabric_qualification"] == fabric_qualification(scenario)
    assert output["evidence_class"] == ("derived" if fidelity == "analytical" else "simulated")
    assert output["useful_capacity_fraction"] == ledger.useful_capacity_fraction
    assert output["productive_accelerator_seconds"] == ledger.productive
    assert output["nominal_accelerator_seconds"] == ledger.total


def test_cli_refuses_undated_input_then_reports_multi_hall_and_recovery(tmp_path, capsys):
    data = _raw()
    provenance = data.pop("fabric_provenance")
    path = _write(tmp_path, data)
    assert main([str(path)]) == 2
    refused = capsys.readouterr()
    assert refused.out == "" and "fabric_provenance" in refused.err
    data["fabric_provenance"] = provenance
    original = data["topology"].copy()
    data["topology"].update(halls=2, span_dimension="dp", span_bw_gbps=3200.0, alpha_span_us=500.0)
    for topology, status in ((data["topology"], "UNQUALIFIED"), (original, "QUALIFIED")):
        data["topology"] = topology
        path = _write(tmp_path, data)
        assert main([str(path)]) == 0
        block = json.loads(capsys.readouterr().out)["fabric_qualification"]
        assert block == fabric_qualification(load_scenario(path))
        assert block["status"] == status


@pytest.mark.parametrize("runner", ["run_experiments", "run_span_experiments"])
def test_sidecar_reports_exact_baseline_and_refuses_invalid_inputs_before_writing(
    runner, tmp_path, monkeypatch
):
    experiment = import_module("experiments." + runner)
    raw = tmp_path / "raw"
    monkeypatch.setattr(experiment, "ROOT", tmp_path)
    monkeypatch.setattr(experiment, "RAW", raw)
    monkeypatch.setattr(experiment, "git_commit", lambda: "synthetic")
    frame = pd.DataFrame([{"fixture": 1}])
    base = load_scenario(SCENARIOS[0])
    invalid = replace_nested(base, **{"topology.net_efficiency": 2})
    with pytest.raises(FabricQualificationError, match="net_efficiency"):
        experiment.write("example", frame, invalid, "synthetic metadata test")
    assert not raw.exists()
    sweep = replace_nested(base, **{"accelerator.nic_bw_gbps": 1600})
    multi = replace_nested(base, **{"topology.halls": 2, "topology.span_dimension": "dp",
                                   "topology.span_bw_gbps": 3200.0, "topology.alpha_span_us": 500.0})
    for scenario in [sweep, multi, *(load_scenario(path) for path in SCENARIOS)]:
        experiment.write("example", frame, scenario, "synthetic metadata test")
        sidecar = json.loads((raw / "example.meta.json").read_text())
        assert sidecar["fabric_qualification"] == fabric_qualification(scenario)
        assert sidecar["fabric_qualification_applies_to"] == "baseline_scenario"
        assert sidecar["row_qualification_status"] == "UNQUALIFIED"
        assert sidecar["baseline_scenario"] == scenario.name
        assert sidecar["baseline_digest"] == experiment.scenario_digest(scenario)
        assert sidecar["rows"] == len(frame)
        assert (raw / "example.csv").read_text() == frame.to_csv(index=False)


@pytest.mark.parametrize("runner,case,name", [
    ("run_experiments", "e2", "e2_sea_by_regime"),
    ("run_span_experiments", "s7", "s7_stitch_sea"),
])
def test_qualified_baseline_does_not_qualify_sweep_rows(runner, case, name, tmp_path, monkeypatch):
    experiment = import_module("experiments." + runner)
    raw = tmp_path / "raw"
    monkeypatch.setattr(experiment, "ROOT", tmp_path)
    monkeypatch.setattr(experiment, "RAW", raw)
    monkeypatch.setattr(experiment, "git_commit", lambda: "synthetic")
    assert experiment.main([case]) == 0
    frame = pd.read_csv(raw / f"{name}.csv")
    assert frame["regime"].nunique() > 1
    sidecar = json.loads((raw / f"{name}.meta.json").read_text())
    assert sidecar["rows"] == len(frame)
    assert sidecar["fabric_qualification"] == fabric_qualification(load_scenario(experiment.BASELINE))
    assert sidecar["fabric_qualification"]["status"] == "QUALIFIED"
    assert sidecar["fabric_qualification_applies_to"] == "baseline_scenario"
    assert sidecar["row_qualification_status"] == "UNQUALIFIED"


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
        with pytest.raises(FabricQualificationError) as error:
            load_scenario(_write(tmp_path, data))
        expected = {"drop": "is missing", "no_source": ".source", "no_date": "as_of", "bad_date": "as_of"}
        assert field in str(error.value) and expected[mutation] in str(error.value)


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
    with pytest.raises(FabricQualificationError) as error:
        validate_fabric_provenance(data)
    assert str(error.value).startswith(f"{field} must be")


@pytest.mark.parametrize("bad", INVALID_DATES)
def test_provenance_rejects_noncanonical_or_future_dates(bad):
    data = _raw()
    for field in FABRIC_FIELDS:
        entry = data["fabric_provenance"][field]
        entry["as_of"] = bad
        with pytest.raises(FabricQualificationError) as error:
            validate_fabric_provenance(data)
        assert f"fabric_provenance[{field!r}]" in str(error.value)
        assert "as_of" in str(error.value) and "YYYY-MM-DD" in str(error.value)
        entry["as_of"] = "2024-02-29"
        assert validate_fabric_provenance(data)[field]["as_of"] == "2024-02-29"


def test_dates_from_yaml_allow_today_utc_and_refuse_tomorrow(tmp_path):
    data = _raw()
    field = "topology.oversubscription"
    entry = data["fabric_provenance"][field]
    today = dt.datetime.now(dt.timezone.utc).date()
    tomorrow = today + dt.timedelta(days=1)
    for bad in (tomorrow, tomorrow.isoformat(), "20261207", dt.datetime(2024, 2, 29)):
        entry["as_of"] = bad
        with pytest.raises(FabricQualificationError, match="as_of"):
            load_scenario(_write(tmp_path, data))
    for good in (today, today.isoformat(), dt.date(2024, 2, 29)):
        entry["as_of"] = good
        scenario = load_scenario(_write(tmp_path, data))
        q = fabric_qualification(scenario)
        assert q["status"] == "QUALIFIED"
        assert q["provenance"][field]["as_of"] == str(good)


def test_mutated_scenario_cannot_retain_qualification_with_invalid_dates():
    scenario = load_scenario(ROOT / "configs" / "scenarios" / "llama3_405b_16k.yaml")
    prov = copy.deepcopy(scenario.fabric_provenance)
    field = "accelerator.nic_bw_gbps"
    for bad in ("2099-01-01", "20261207", None):
        prov[field]["as_of"] = bad
        q = fabric_qualification(replace_nested(scenario, fabric_provenance=prov))
        assert q["status"] == "UNQUALIFIED"
        assert q["oldest_as_of"] is None
        assert "as_of" in q["reason"] and field in q["reason"]
    assert fabric_qualification(scenario)["status"] == "QUALIFIED"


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
    with pytest.raises(FabricQualificationError) as error:
        load_scenario(_write(tmp_path, broken))
    assert str(error.value) == "fabric_provenance['topology.pod_size'] is missing"
    assert load_scenario(_write(tmp_path, data)) == good


def test_code_built_scenario_without_provenance_is_reported_unqualified():
    s = replace_nested(load_scenario(ROOT / "configs" / "scenarios" / "llama3_405b_16k.yaml"), fabric_provenance=None)
    q = fabric_qualification(s)
    assert q["status"] == "UNQUALIFIED"
    assert q["provenance"] == {}


@pytest.mark.parametrize("bad", [None, {}, [], 0, 123, "bad", ["x"]])
def test_invalid_programmatic_provenance_has_reason_and_can_recover(bad):
    base = load_scenario(ROOT / "configs/scenarios/reference_405b_16k.yaml")
    for change in ({}, {"accelerator.nic_bw_gbps": 1600}):
        varied = replace_nested(base, fabric_provenance=bad, **change)
        q = fabric_qualification(varied)
        assert q["status"] == "UNQUALIFIED" and q["provenance"] == {}
        assert "fabric_provenance" in q["reason"] and q["oldest_as_of"] is None
        supplied = copy.deepcopy(base.fabric_provenance)
        if change:
            supplied["accelerator.nic_bw_gbps"] = {"source": "test scenario", "as_of": "2024-02-29"}
        assert fabric_qualification(replace_nested(varied, fabric_provenance=supplied))["status"] == "QUALIFIED"
    assert fabric_qualification(base)["status"] == "QUALIFIED"


def test_provenance_pair_list_never_silently_becomes_a_mapping():
    base = load_scenario(ROOT / "configs/scenarios/reference_405b_16k.yaml")
    varied = replace_nested(base, fabric_provenance=list(base.fabric_provenance.items()))
    assert fabric_qualification(varied)["status"] == "UNQUALIFIED"


@pytest.mark.parametrize("raw", ["", "null", "[x]", "123", "bad"])
def test_non_mapping_yaml_is_a_fabric_refusal(tmp_path, raw):
    path = tmp_path / "scenario.yaml"
    path.write_text(raw)
    with pytest.raises(FabricQualificationError, match="mapping"):
        load_scenario(path)
    assert fabric_qualification(load_scenario(_write(tmp_path, _raw())))["status"] == "QUALIFIED"


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), 10**400, -0.1, 0, 1.1, True, "0.9", None])
def test_net_efficiency_is_a_finite_fraction_on_load_and_output(bad, tmp_path):
    raw = _raw()
    profile = load_scenario(_write(tmp_path, raw))
    varied = replace_nested(profile, **{"topology.net_efficiency": bad})
    with pytest.raises(FabricQualificationError, match="net_efficiency"):
        fabric_qualification(varied)
    raw["topology"]["net_efficiency"] = bad
    with pytest.raises(FabricQualificationError, match="net_efficiency"):
        fabric_qualification(scenario_from_dict(raw))
    with pytest.raises(FabricQualificationError, match="net_efficiency"):
        load_scenario(_write(tmp_path, raw))
    raw["topology"]["net_efficiency"] = 1
    assert fabric_qualification(load_scenario(_write(tmp_path, raw)))["status"] == "QUALIFIED"
    del raw["topology"]["net_efficiency"]
    assert fabric_qualification(load_scenario(_write(tmp_path, raw)))["status"] == "QUALIFIED"


def test_multi_hall_scenario_is_not_reported_as_one_fabric():
    s = load_scenario(ROOT / "configs" / "scenarios" / "llama3_405b_16k.yaml")
    spanned = replace_nested(s, **{"topology.halls": 2, "topology.span_dimension": "dp",
                                   "topology.span_bw_gbps": 3200.0, "topology.alpha_span_us": 500.0})
    q = fabric_qualification(spanned)
    assert q["single_fabric"] is False and q["fabric"]["sites"] == 2
    assert q["status"] == "UNQUALIFIED"
    assert "multi-hall" in q["reason"]


def test_qualification_values_match_the_scenario():
    s = load_scenario(ROOT / "configs" / "scenarios" / "llama3_405b_16k.yaml")
    q = fabric_qualification(s)
    assert q["fabric"]["scale_up"]["domain_size"] == s.topology.scaleup_domain
    assert q["fabric"]["scale_out"]["bandwidth_gbps_per_accelerator"] == s.accelerator.nic_bw_gbps
    assert math.isclose(q["fabric"]["scale_out"]["oversubscription"], s.topology.oversubscription)
    assert q["accelerators"] == s.parallelism.world_size


@pytest.mark.parametrize("path", FABRIC_FIELDS)
def test_unrepresentable_fabric_values_fail_before_conversion(path):
    data = _raw()
    section, field = path.split(".")
    for value in (10**400, 10**15 + 1, "8", None, False):
        data[section][field] = value
        with pytest.raises(FabricQualificationError) as failure:
            validate_fabric_provenance(data)
        assert path in str(failure.value)
    data[section][field] = 10**15
    assert validate_fabric_provenance(data)[path]["source"]


@pytest.mark.parametrize("field", ["scaleup_domain", "pod_size"])
def test_integral_sizes_cannot_be_truncated_while_loading_or_reporting(field, tmp_path):
    data = _raw()
    original = load_scenario(_write(tmp_path, data))
    for value in (8.5, 8.0, "8.5", True, 10**400):
        data["topology"][field] = value
        with pytest.raises(FabricQualificationError, match=field):
            load_scenario(_write(tmp_path, data))
        with pytest.raises(FabricQualificationError, match=field):
            fabric_qualification(replace_nested(original, **{"topology." + field: value}))


@pytest.mark.parametrize("path", FABRIC_FIELDS)
def test_sweep_clears_only_overridden_citations_and_recovers(path):
    base = load_scenario(ROOT / "configs/scenarios/reference_405b_16k.yaml")
    section, field = path.split(".")
    original = getattr(base, section)
    changed = getattr(original, field) * 2
    if path == "accelerator.nic_bw_gbps":
        changed = 1600
    before = copy.deepcopy(base.fabric_provenance)
    fresh = copy.deepcopy(before)
    fresh[path] = {"source": "alternate scenario", "as_of": "2024-02-29"}
    for varied in (replace_nested(base, **{path: changed}),
                   replace_nested(base, **{section: replace(original, **{field: changed})}),
                   replace_nested(base, fabric_provenance=before, **{path: changed}),
                   replace_nested(base, fabric_provenance=fresh, **{path: changed})):
        assert set(varied.fabric_provenance) == set(FABRIC_FIELDS) - {path}
        q = fabric_qualification(varied)
        assert q["status"] == "UNQUALIFIED" and path in q["reason"]
        scaled = rescale_pool(varied, base.n_pool)
        assert scaled is not None and fabric_qualification(scaled)["status"] == "UNQUALIFIED"
        corrected = dict(varied.fabric_provenance)
        corrected[path] = {"source": "synthetic sweep assumption", "as_of": "2024-02-29"}
        recovered = fabric_qualification(replace_nested(varied, fabric_provenance=corrected))
        assert recovered["status"] == "QUALIFIED"
        assert recovered["provenance"][path] == corrected[path]
    assert base.fabric_provenance == before
    unrelated = replace_nested(base, **{"kernel.kernel_efficiency": 0.5})
    assert fabric_qualification(unrelated)["status"] == "QUALIFIED"


def test_published_fabric_comparison_uses_checked_scenario_inputs(tmp_path, monkeypatch):
    from experiments import fabric_generations as experiment

    rows = experiment.run()
    assert len(rows) == 12
    published = json.loads((ROOT / "results/fabric_generations/fabric_generations.json").read_text())
    assert rows == published["rows"]
    for row in rows:
        q = row["fabric_qualification"]
        assert q["status"] == "QUALIFIED"
        assert q["schema"] == "netcap-fabric-simulation/v1"
        assert q["evidence_class"] == "simulated"
        if "nvl72" in row["fabric_profile"]:
            pod = q["provenance"]["topology.pod_size"]
            assert "assumption" in pod["basis"] and "3072" in pod["source"]
            assert "arXiv" not in pod["source"]
            assert "assumption" in q["provenance"]["topology.oversubscription"]["basis"]
            assert "counterfactual" in row["geometry"]
        if "rubin" in row["fabric_profile"]:
            for field in ("accelerator.scaleup_bw_gbps", "accelerator.nic_bw_gbps"):
                assert "developer.nvidia.com/blog/" in q["provenance"][field]["source"]

    for pid in ("gb300-nvl72-800g", "vera-rubin-nvl72-1600g"):
        with monkeypatch.context() as patch:
            path = experiment.PROFILES[pid]
            assert path.is_file() and path.suffix == ".yaml"
            raw = yaml.safe_load(path.read_text())
            del raw["fabric_provenance"]["topology.pod_size"]
            patch.setitem(experiment.PROFILES, pid, _write(tmp_path, raw))
            with pytest.raises(FabricQualificationError, match="topology.pod_size"):
                experiment.run()

    # Duplicating the baseline into YAML must not introduce another experimental factor.
    with monkeypatch.context() as patch:
        pid = "gb300-nvl72-800g"
        raw = yaml.safe_load(experiment.PROFILES[pid].read_text())
        raw["kernel"]["kernel_efficiency"] = 0.99
        patch.setitem(experiment.PROFILES, pid, _write(tmp_path, raw))
        with pytest.raises(ValueError, match="fixed baseline"):
            experiment.run()
