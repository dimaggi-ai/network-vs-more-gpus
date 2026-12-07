# Fabric qualification (internal tracker #143)

**Principle (Maggie, 7 December 2026; critical):** capacity means coherent clusters, never a raw accelerator count. An accelerator counts as useful capacity only inside a fabric that can carry its workload.

## What changed

- `netcap.fabric` defines the `fabric-qualification/v1` block and refuses scenario files without a dated fabric. The fields it covers are listed in `FABRIC_FIELDS`:
  - scale-up domain size and bandwidth;
  - scale-out bandwidth per accelerator;
  - full-bisection pod size;
  - cross-pod oversubscription.
- `load_scenario` refuses a scenario file with `FabricQualificationError` (a `ValueError`) when either of these is true:
  - a fabric parameter has no non-empty source and ISO `as_of` date;
  - a value is non-finite, non-positive, or an oversubscription below 1.
- Scenarios built in code (sweeps, `replace_nested`) are reported `UNQUALIFIED` rather than refused.
- A multi-hall scenario is reported with `single_fabric: false`. A span between halls is not one fabric.
- The three shipped scenarios now carry `fabric_provenance` blocks. Their numerical outputs are unchanged:
  - `make test` passes;
  - both validation registries pass;
  - `run_experiments.py` and `run_span_experiments.py` regenerate byte-identical result data;
  - only the `.meta.json` scenario digests would move, and those were not committed.

## Fabric-generation rerun (SIMULATED)

`experiments/fabric_generations.py` holds the H100 study baseline fixed (`reference_405b_16k`: model, plan tp8 × pp16 × dp128, reliability) and swaps only the fabric. It also includes a compute sensitivity of ×1.0 and ×2.5 H100 dense BF16 throughput. That sensitivity is not a specification of any accelerator.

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
- A current-generation fabric recovers 14–22% productive accelerators at that compute level.
- With this fixed plan, cross-pod oversubscription (1:7 against 1:1) moves results by under 1%, because only data-parallel traffic crosses pods.

This is a fabric-isolation counterfactual, not a GB300 or Vera Rubin prediction: those parts also change memory, power and cost, and the plan would be re-optimised. It addresses AIR-network-vs-more-gpus-001 only partly: the plan is still fixed.

Outputs: `results/fabric_generations/fabric_generations.{json,csv}`. Each row carries its `fabric-qualification/v1` block.
