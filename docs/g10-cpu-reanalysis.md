# G10 CPU reanalysis

This analysis uses frozen G9 evidence only. No training, decoding, GPU, or assessment opening was performed.

## Threshold-only policy scan

The assessment objective is fixed unpriced action-balanced MSE. For each family and signal, the rule selects long iff the registered signal ratio is strictly larger than the threshold. Fits and assessment roster remain unchanged.

| family | signal | threshold | long count | short count | actions by seed (2024/25/26) | mean selected MSE | mean fixed regret |
|---|---|---:|---:|---:|---|---:|---:|
| original | shuffle | 0.00 | 3 | 0 | 10/10/10 | 0.008452919736 | 0.000075206758 |
| original | shuffle | 0.02 | 2 | 1 | 2/10/10 | 0.008377712977 | 0.000000000000 |
| original | shuffle | 0.05 | 0 | 3 | 2/2/2 | 0.008692060230 | 0.000314347252 |
| original | shuffle | 0.10 | 0 | 3 | 2/2/2 | 0.008692060230 | 0.000314347252 |
| original | clean | 0.00 | 3 | 0 | 10/10/10 | 0.008452919736 | 0.000075206758 |
| original | clean | 0.02 | 3 | 0 | 10/10/10 | 0.008452919736 | 0.000075206758 |
| original | clean | 0.05 | 3 | 0 | 10/10/10 | 0.008452919736 | 0.000075206758 |
| original | clean | 0.10 | 3 | 0 | 10/10/10 | 0.008452919736 | 0.000075206758 |
| capacity_matched | shuffle | 0.00 | 3 | 0 | 10/10/10 | 0.008531592741 | 0.000028579986 |
| capacity_matched | shuffle | 0.02 | 3 | 0 | 10/10/10 | 0.008531592741 | 0.000028579986 |
| capacity_matched | shuffle | 0.05 | 0 | 3 | 2/2/2 | 0.008742811483 | 0.000239798728 |
| capacity_matched | shuffle | 0.10 | 0 | 3 | 2/2/2 | 0.008742811483 | 0.000239798728 |
| capacity_matched | clean | 0.00 | 3 | 0 | 10/10/10 | 0.008531592741 | 0.000028579986 |
| capacity_matched | clean | 0.02 | 3 | 0 | 10/10/10 | 0.008531592741 | 0.000028579986 |
| capacity_matched | clean | 0.05 | 3 | 0 | 10/10/10 | 0.008531592741 | 0.000028579986 |
| capacity_matched | clean | 0.10 | 3 | 0 | 10/10/10 | 0.008531592741 | 0.000028579986 |

## Signed contrasts

The intervals are conditional on the existing fits and rosters. They do not estimate variation from a new training or selection cohort.

- original seed_action seed=2024: point 0.000225620274, 95% interval [-0.000010204086, 0.000497765205].
- original seed_action seed=2025: point -0.000323082436, 95% interval [-0.000582582762, -0.000069041669].
- original seed_action seed=2026: point -0.000619959321, 95% interval [-0.000818727593, -0.000431703328].
- original hierarchical_seed_action seed=all: point -0.000239140494, 95% interval [-0.000620525323, 0.000202979560].
- capacity_matched seed_action seed=2024: point 0.000085739957, 95% interval [-0.000190329553, 0.000346305307].
- capacity_matched seed_action seed=2025: point -0.000111814415, 95% interval [-0.000408408037, 0.000235238191].
- capacity_matched seed_action seed=2026: point -0.000607581768, 95% interval [-0.000850482967, -0.000368352773].
- capacity_matched hierarchical_seed_action seed=all: point -0.000211218742, 95% interval [-0.000594630859, 0.000126781984].

## Timing limitation

The timing table retains the registered component measurements. The clean-150 screen remains marked infeasible for matched wall-clock in both families. These timings exclude decode, loading, warm-up and export overhead, so they cannot support an end-to-end saving claim.

## Interpretation

- The capacity-matched follow-up leaves the policy degeneracy intact. The threshold scan is descriptive because thresholds were not tuned on assessment.
- The fixed-unpriced objective separates threshold sensitivity from priced regret.
- The signed intervals are conditional and should not be presented as independent-cohort evidence.
