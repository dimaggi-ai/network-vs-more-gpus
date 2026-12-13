# Fabric qualification (internal tracker #143)

**Principle (Maggie, 7 December 2026; critical):** capacity means coherent clusters, never a raw accelerator count. An accelerator counts as useful capacity only inside a fabric that can carry its workload.

## What changed

- `netcap.fabric` emits `netcap-fabric-simulation/v1` and refuses scenario files without a dated fabric. The fields it covers are listed in `FABRIC_FIELDS`:
  - scale-up domain size and bandwidth;
  - scale-out bandwidth per accelerator;
  - full-bisection pod size;
  - cross-pod oversubscription.
- `load_scenario` refuses a scenario file with `FabricQualificationError` (a `ValueError`) when either of these is true:
  - a fabric parameter has no non-empty source and ISO `as_of` date;
  - a value is non-numeric, boolean, non-finite, non-positive, exceeds 10¹⁵, or is an oversubscription below 1. The scale-up domain and pod size must be integers.
- The `as_of` date must be a calendar day in `YYYY-MM-DD` form on or before today in UTC. YAML can supply it quoted or bare. Compact dates, week dates and timestamps fail validation.
- Scenarios built in code (sweeps, `replace_nested`) require complete, dated provenance for `QUALIFIED`. Missing provenance yields `UNQUALIFIED`. Invalid supplied provenance also yields `UNQUALIFIED` with a reason and no `oldest_as_of` date. Restore valid provenance and rerun to recover.
- `replace_nested` removes the cited source of each overridden fabric parameter. A sweep needs a subsequent assignment of fresh `fabric_provenance` to restore qualification. Replacing the entire accelerator or topology object also drops citations for the changed fields. The original scenario stays unchanged.
- A multi-hall scenario reports `single_fabric: false` and `UNQUALIFIED` because it requires separate site checks.
- `QUALIFIED` means the five model parameters are sourced for one simulated fabric. This schema makes no claim about physical placement, storage or workload fit.

## Reading the JSON output

The `netcap` CLI reports `fabric_qualification` alongside the accounting results for the supplied scenario. The block describes simulated fabric inputs, including when the accounting method is analytical. Check `fabric_qualification.status` before interpreting a capacity estimate.

Both experiment runners include the same block in each new `*.meta.json` sidecar. Read the two fields alongside that block before interpreting the CSV.

- `fabric_qualification_applies_to: "baseline_scenario"` limits the block to the input identified by `baseline_scenario` and `baseline_digest`.
- `row_qualification_status: "UNQUALIFIED"` applies to every CSV row, even when the baseline is `QUALIFIED`. Neither runner qualifies individual rows. A sweep can change links or span multiple halls.

Historical files remain unchanged. Treat rows without an explicit qualification as unqualified. A missing baseline block provides no qualification evidence.

## Fabric-generation rerun (SIMULATED)

`experiments/fabric_generations.py` loads [the H100 study baseline](../configs/scenarios/reference_405b_16k.yaml), [GB300 fabric](../configs/scenarios/reference_405b_16k_gb300_nvl72.yaml) and [Vera Rubin fabric](../configs/scenarios/reference_405b_16k_vera_rubin_nvl72.yaml) through the same scenario validator. It rejects changes to fixed baseline inputs. Only the scale-up domain and two line rates may differ between files. Each runs at 1:7 and 1:1 oversubscription with compute sensitivities of ×1.0 and ×2.5 H100 dense BF16 throughput.

The plan remains tp8 × pp16 × dp128 with 16,384 GPUs. A pod of 3,072 and a job of 16,384 leave partial groups of 72. Both NVL72 cases explicitly assume this geometry and the inter-pod ratios. The table shows a fixed-plan counterfactual. It cannot establish a feasible NVL72 rack allocation, sustained fabric throughput or a production capacity increase.

The [NVIDIA technical blog](https://developer.nvidia.com/blog/inside-the-nvidia-rubin-platform-six-new-chips-one-ai-supercomputer/) gives 3.6 TB/s bidirectional NVLink per Vera Rubin GPU. The model takes half for each direction, yielding 14,400 Gb/s. The [reference architecture](https://docs.nvidia.com/reference-architectures/vera-rubin-nvl72-ai-factory/system-hardware) gives up to 1.6 Tb/s per GPU, modelled as line rate. Each YAML file carries field-level dates and sources.

| Compute | Fabric profile (sources dated in the JSON) | Exposed comm share (1:7) | MFU (1:7) | Productive accelerators vs H100 fabric |
|---|---|---|---|---|
| ×1.0 | HGX H100, 8-GPU NVLink, 400G | 10.6% | 0.377 | 1.000 |
| ×1.0 | GB300 NVL72 fabric, 72-GPU NVLink 5, 800G | 5.7% | 0.400 | 1.061 |
| ×1.0 | Vera Rubin NVL72 fabric, NVLink 6, 1.6T | 3.0% | 0.413 | 1.094 |
| ×2.5 | HGX H100 fabric | 22.6% | 0.322 | 1.000 |
| ×2.5 | GB300 NVL72 fabric | 13.0% | 0.366 | 1.140 |
| ×2.5 | Vera Rubin NVL72 fabric | 7.2% | 0.393 | 1.223 |

Reading:
- Faster accelerators on an unchanged fabric lose useful capacity to communication. At ×2.5 compute, the exposed share roughly doubles, from 10.6% to 22.6%.
- In this fixed-plan simulation, switching fabric inputs increases productive accelerator equivalents by 14–22% at that compute level.
- With this fixed plan, cross-pod oversubscription (1:7 against 1:1) moves results by under 1%, because only data-parallel traffic crosses pods.

This is a fabric-isolation counterfactual, not a GB300 or Vera Rubin prediction: those parts also change memory, power and cost, and the plan would be re-optimised. It addresses AIR-network-vs-more-gpus-001 only partly: the plan is still fixed.

Reproduce the [JSON](../results/fabric_generations/fabric_generations.json) and [CSV](../results/fabric_generations/fabric_generations.csv) with `python experiments/fabric_generations.py`. JSON includes each simulation block. CSV includes the schema, status, evidence class, scenario and geometry for each row.
