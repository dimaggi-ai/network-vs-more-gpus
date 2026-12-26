"""Unit and contract tests for netcap.fabric_cost_per_bit."""

from __future__ import annotations

from dataclasses import replace
import importlib.util
import json
import math
from pathlib import Path
import sys
import unittest

try:
    from netcap import fabric_cost_per_bit as fcb
except ModuleNotFoundError as exc:
    if exc.name not in {"netcap", "yaml", "numpy", "scipy", "pandas", "matplotlib"}:
        raise
    _MOD_PATH = Path(__file__).resolve().parents[1] / "src" / "netcap" / "fabric_cost_per_bit.py"
    _SPEC = importlib.util.spec_from_file_location("netcap.fabric_cost_per_bit", _MOD_PATH)
    assert _SPEC is not None and _SPEC.loader is not None
    fcb = importlib.util.module_from_spec(_SPEC)
    sys.modules[_SPEC.name] = fcb
    _SPEC.loader.exec_module(fcb)

REF_DATE = "2026-06-01"


def _make_workload(
    *,
    adaptive_routing_enabled: bool = True,
    cnp_ecn_tuned: bool = True,
    allreduce_share: float = 0.45,
    alltoall_moe_share: float = 0.45,
    checkpoint_burst_share: float = 0.10,
    min_checkpoint_bw_gbps_per_accel: float = 8.0,
    target_offered_link_utilization: float = 0.65,
    degradation_stall_fraction: float = 0.0,
    base_compute_goodput_ratio: float = 0.85,
) -> fcb.WorkloadFlowProfile:
    return fcb.WorkloadFlowProfile(
        workload_id="moe-training-1k-synthetic",
        allreduce_share=allreduce_share,
        alltoall_moe_share=alltoall_moe_share,
        checkpoint_burst_share=checkpoint_burst_share,
        adaptive_routing_enabled=adaptive_routing_enabled,
        cnp_ecn_tuned=cnp_ecn_tuned,
        requirements=fcb.WorkloadFabricRequirements(
            min_scale_up_domain_size=8,
            min_scale_up_bw_gbps_unidir=2400.0,
            min_scale_out_bw_gbps=400.0,
            max_oversubscription=2.0,
            min_checkpoint_bw_gbps_per_accel=min_checkpoint_bw_gbps_per_accel,
        ),
        base_compute_goodput_ratio=base_compute_goodput_ratio,
        target_offered_link_utilization=target_offered_link_utilization,
        degradation_stall_fraction=degradation_stall_fraction,
    )


class FabricCostPerBitTests(unittest.TestCase):
    def test_qualified_comparison_across_transports_and_pfc_tuning(self) -> None:
        candidates = fcb.build_reference_400g_candidates(accelerators=1024, as_of=REF_DATE)
        tuned = fcb.compare_transport_fabrics(candidates, _make_workload(cnp_ecn_tuned=True), reference_date=REF_DATE)
        untuned = fcb.compare_transport_fabrics(candidates, _make_workload(cnp_ecn_tuned=False), reference_date=REF_DATE)

        self.assertEqual(tuned["evidence_class"], "SIMULATED")
        self.assertEqual(tuned["qualified_count"], 3)
        self.assertEqual(tuned["refused_count"], 0)
        self.assertEqual(len(tuned["input_digest"]), 64)
        json.dumps(tuned, allow_nan=False)
        json.dumps(untuned, allow_nan=False)

        by_tuned = {e["fabric_id"]: e for e in tuned["evaluations"]}
        by_untuned = {e["fabric_id"]: e for e in untuned["evaluations"]}
        self.assertGreater(
            by_tuned["uec-400g-spray"]["packet_spraying_gain_pct"],
            by_tuned["rocev2-400g-pfc-ecn"]["packet_spraying_gain_pct"],
        )

        roce_good, roce_bad = by_tuned["rocev2-400g-pfc-ecn"], by_untuned["rocev2-400g-pfc-ecn"]
        self.assertTrue(roce_good["cnp_ecn_tuning_applicable"])
        self.assertLess(roce_bad["effective_goodput_ratio"], roce_good["effective_goodput_ratio"])
        self.assertGreater(roce_bad["congestion_tail_latency_multiplier"], roce_good["congestion_tail_latency_multiplier"])
        self.assertGreater(roce_bad["cost_per_useful_accelerator_hour_usd"], roce_good["cost_per_useful_accelerator_hour_usd"])
        self.assertGreater(roce_bad["cost_per_useful_petabit_usd"], roce_good["cost_per_useful_petabit_usd"])
        self.assertGreater(
            roce_bad["equivalent_extra_raw_gpus_to_match_nonblocking"],
            roce_good["equivalent_extra_raw_gpus_to_match_nonblocking"],
        )
        self.assertNotEqual(untuned["best_fabric_id"], "rocev2-400g-pfc-ecn")

    def test_inapplicable_pfc_flag_does_not_penalize_infiniband_or_uec(self) -> None:
        candidates = fcb.build_reference_400g_candidates(accelerators=1024, as_of=REF_DATE, oversubscription=1.5)
        for fabric, econ in candidates:
            if fabric.fabric_transport == "rocev2_pfc_ecn":
                continue
            with self.subTest(transport=fabric.fabric_transport):
                r_on = fcb.evaluate_fabric_cost_per_bit(fabric, _make_workload(cnp_ecn_tuned=True), econ, reference_date=REF_DATE)
                r_off = fcb.evaluate_fabric_cost_per_bit(fabric, _make_workload(cnp_ecn_tuned=False), econ, reference_date=REF_DATE)
                self.assertFalse(r_on["cnp_ecn_tuning_applicable"])
                self.assertEqual(r_on["pfc_pause_storm_loss"], 0.0)
                self.assertEqual(r_off["pfc_pause_storm_loss"], 0.0)
                for key in (
                    "effective_scale_out_bw_gbps",
                    "congestion_tail_latency_multiplier",
                    "effective_goodput_ratio",
                    "useful_accelerator_hours",
                    "useful_petabits_delivered",
                    "cost_per_useful_petabit_usd",
                    "cost_per_useful_accelerator_hour_usd",
                    "equivalent_extra_raw_gpus_to_match_nonblocking",
                ):
                    self.assertEqual(r_on[key], r_off[key])

    def test_multisite_and_over_cap_refused_cleanly_in_eval_and_compare(self) -> None:
        candidates = fcb.build_reference_400g_candidates(as_of=REF_DATE)
        fabric, econ = candidates[0]
        workload = _make_workload()

        multi = replace(fabric, fabric_id="multi-site-pool", single_coherent_site=False)
        over_cap = replace(fabric, fabric_id="over-cap-pool", accelerators=4096, max_accelerators_per_fabric=2048)

        for bad_fabric, token in ((multi, "multi_site"), (over_cap, "accelerators_exceed_coherent_fabric_cap")):
            res = fcb.evaluate_fabric_cost_per_bit(bad_fabric, workload, econ, reference_date=REF_DATE)
            self.assertFalse(res["coherent_fabric_qualified"])
            self.assertIsNone(res["cost_per_useful_petabit_usd"])
            self.assertIsNone(res["cost_per_useful_accelerator_hour_usd"])
            self.assertTrue(any(token in r for r in res["refusal_reasons"]))
            json.dumps(res, allow_nan=False)

        mixed = fcb.compare_transport_fabrics([candidates[0], (multi, econ), (over_cap, econ)], workload, reference_date=REF_DATE)
        self.assertEqual(mixed["qualified_count"], 1)
        self.assertEqual(mixed["refused_count"], 2)
        self.assertEqual(mixed["best_fabric_id"], candidates[0][0].fabric_id)

    def test_missing_checkpoint_bw_refused_for_checkpoint_workload_but_allowed_without(self) -> None:
        fabric, econ = fcb.build_reference_400g_candidates(as_of=REF_DATE)[0]
        no_ckpt = replace(fabric, checkpoint_bw_gbps=None, checkpoint_bw_note="no shared checkpoint filesystem")

        refused = fcb.evaluate_fabric_cost_per_bit(no_ckpt, _make_workload(checkpoint_burst_share=0.10), econ, reference_date=REF_DATE)
        self.assertFalse(refused["coherent_fabric_qualified"])
        self.assertTrue(any("checkpoint_bw_missing" in r for r in refused["refusal_reasons"]))

        no_ckpt_wl = _make_workload(allreduce_share=0.50, alltoall_moe_share=0.50, checkpoint_burst_share=0.0, min_checkpoint_bw_gbps_per_accel=0.0)
        ok = fcb.evaluate_fabric_cost_per_bit(no_ckpt, no_ckpt_wl, econ, reference_date=REF_DATE)
        self.assertTrue(ok["coherent_fabric_qualified"])
        self.assertEqual(ok["checkpoint_contention_loss"], 0.0)

        with self.assertRaises(ValueError):
            replace(fabric, checkpoint_bw_gbps=None, checkpoint_bw_note="")

    def test_structural_fabric_invariants_rejected(self) -> None:
        fabric, _ = fcb.build_reference_400g_candidates(as_of=REF_DATE)[0]
        with self.assertRaises(ValueError):
            replace(fabric, scale_up_domain_size=16, max_accelerators_per_fabric=8)
        with self.assertRaises(ValueError):
            replace(fabric, scale_up_domain_size=0.5)  # type: ignore[arg-type]
        for bad_domains in ((), (None,), (" ",), ("pod-a", ""), ["pod-a"]):
            with self.subTest(bad_domains=bad_domains):
                with self.assertRaises(ValueError):
                    replace(fabric, failure_domains=bad_domains)  # type: ignore[arg-type]
        for bad_id in ("", "   ", " ib-ndr "):
            with self.subTest(bad_id=bad_id):
                with self.assertRaises(ValueError):
                    replace(fabric, fabric_id=bad_id)

    def test_strict_bool_enforcement(self) -> None:
        fabric, _ = fcb.build_reference_400g_candidates(as_of=REF_DATE)[0]
        workload = _make_workload()
        for bad_bool in ("false", "true", 0, 1, None):
            with self.subTest(val=bad_bool):
                with self.assertRaises(ValueError):
                    replace(fabric, single_coherent_site=bad_bool)  # type: ignore[arg-type]
                with self.assertRaises(ValueError):
                    replace(workload, adaptive_routing_enabled=bad_bool)  # type: ignore[arg-type]
                with self.assertRaises(ValueError):
                    replace(workload, cnp_ecn_tuned=bad_bool)  # type: ignore[arg-type]

    def test_canonical_date_and_retrospective_checks(self) -> None:
        for bad_date in ("2026-W23-1", "2026-6-1", "20260601", "2026-02-30", " 2026-06-01 "):
            with self.subTest(bad_date=bad_date):
                with self.assertRaises(ValueError):
                    fcb.DatedParam(400.0, "spec", bad_date, "EXTERNAL")

        fabric, econ = fcb.build_reference_400g_candidates(as_of="2026-09-01")[0]
        workload = _make_workload()
        with self.assertRaises(ValueError):
            fcb.evaluate_fabric_cost_per_bit(fabric, workload, econ, reference_date="2026-06-01")
        with self.assertRaises(ValueError):
            fcb.evaluate_fabric_cost_per_bit(
                fabric, workload, econ, reference_date="2026-06-01",
                allow_retrospective_assumptions=True, clock_date="2026-07-01",
            )
        res = fcb.evaluate_fabric_cost_per_bit(
            fabric, workload, econ, reference_date="2026-06-01",
            allow_retrospective_assumptions=True, clock_date="2026-10-01",
        )
        self.assertTrue(res["allow_retrospective_assumptions"])
        self.assertIn("scale_out_bw_gbps:2026-09-01", res["retrospective_params"])

    def test_invalid_evidence_class_and_source_rejected(self) -> None:
        for bad_cls in ("", "MEASURED", "simulated", "unknown", None):
            with self.subTest(bad_cls=bad_cls):
                with self.assertRaises(ValueError):
                    fcb.DatedParam(400.0, "spec", REF_DATE, bad_cls)  # type: ignore[arg-type]
        for bad_src in ("", "   ", " padded ", None):
            with self.subTest(bad_src=bad_src):
                with self.assertRaises(ValueError):
                    fcb.DatedParam(400.0, bad_src, REF_DATE, "EXTERNAL")  # type: ignore[arg-type]

    def test_extreme_subnormal_nan_inf_and_bool_numbers_rejected(self) -> None:
        for bad in (1e-309, 5e-324, 1e308, float("nan"), float("inf"), float("-inf"), True, False):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    fcb.DatedParam(bad, "spec", REF_DATE, "ASSUMPTION")  # type: ignore[arg-type]
                with self.assertRaises(ValueError):
                    _make_workload(target_offered_link_utilization=bad)  # type: ignore[arg-type]

    def test_zero_useful_output_boundary_emits_none_and_strict_json(self) -> None:
        fabric, econ = fcb.build_reference_400g_candidates(as_of=REF_DATE)[0]
        stalled = fcb.evaluate_fabric_cost_per_bit(fabric, _make_workload(degradation_stall_fraction=1.0), econ, reference_date=REF_DATE)
        self.assertEqual(stalled["useful_accelerator_hours"], 0.0)
        self.assertEqual(stalled["useful_petabits_delivered"], 0.0)
        self.assertIsNone(stalled["cost_per_useful_petabit_usd"])
        self.assertIsNone(stalled["cost_per_useful_accelerator_hour_usd"])
        self.assertIsNone(stalled["equivalent_extra_raw_gpus_to_match_nonblocking"])
        self.assertIsNotNone(stalled["zero_useful_output_reason"])
        json.dumps(stalled, allow_nan=False)

        idle = fcb.evaluate_fabric_cost_per_bit(fabric, _make_workload(target_offered_link_utilization=0.0), econ, reference_date=REF_DATE)
        self.assertIsNone(idle["cost_per_useful_petabit_usd"])
        self.assertIsNotNone(idle["cost_per_useful_accelerator_hour_usd"])
        self.assertIn("useful_petabits_delivered", idle["zero_useful_output_reason"])
        json.dumps(idle, allow_nan=False)

    def test_report_mutation_isolation(self) -> None:
        candidates = fcb.build_reference_400g_candidates(as_of=REF_DATE)
        workload = _make_workload()
        first = fcb.compare_transport_fabrics(candidates, workload, reference_date=REF_DATE)
        before = json.dumps(first, sort_keys=True, allow_nan=False)

        first["assumptions_snapshot"]["ib-ndr-400g"]["transport_model_constants"]["protocol_efficiency"] = 0.01
        first["assumptions_snapshot"]["ib-ndr-400g"]["model_constants"]["ecmp_base_collision_scale"] = 999.0
        first["ranking_table"].clear()
        first["limitations"].append("tampered")

        second = fcb.compare_transport_fabrics(candidates, workload, reference_date=REF_DATE)
        self.assertEqual(before, json.dumps(second, sort_keys=True, allow_nan=False))

    def test_traffic_share_sum_and_oversubscription_monotonicity(self) -> None:
        with self.assertRaises(ValueError):
            _make_workload(allreduce_share=0.5, alltoall_moe_share=0.5, checkpoint_burst_share=0.2)

        nb = fcb.build_reference_400g_candidates(accelerators=1024, as_of=REF_DATE, oversubscription=1.0)
        os2 = fcb.build_reference_400g_candidates(accelerators=1024, as_of=REF_DATE, oversubscription=2.0)
        workload = _make_workload()
        for (f_nb, e_nb), (f_os, e_os) in zip(nb, os2):
            r_nb = fcb.evaluate_fabric_cost_per_bit(f_nb, workload, e_nb, reference_date=REF_DATE)
            r_os = fcb.evaluate_fabric_cost_per_bit(f_os, workload, e_os, reference_date=REF_DATE)
            self.assertGreater(r_nb["effective_scale_out_bw_gbps"], r_os["effective_scale_out_bw_gbps"])
            self.assertGreater(r_nb["effective_goodput_ratio"], r_os["effective_goodput_ratio"])
            self.assertLess(r_nb["cost_per_useful_accelerator_hour_usd"], r_os["cost_per_useful_accelerator_hour_usd"])
            self.assertTrue(math.isfinite(r_os["network_power_mw"]))


if __name__ == "__main__":
    unittest.main()
