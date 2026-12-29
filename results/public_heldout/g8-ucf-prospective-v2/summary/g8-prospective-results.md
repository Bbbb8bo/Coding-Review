# G8 UCF101 prospective policy results

This report uses the v2 decoder-eligible roster. The policy freeze was completed before the assessment cache was opened.

## Frozen decisions

| seed | shuffle ratio | shuffle window | clean pilot window | shuffle seconds | pilot seconds | wall-clock pilot |
|---:|---:|---:|---:|---:|---:|:---:|
| 2024 | 0.0185 | 2 | 10 | 5.162 | 11.340 | False |
| 2025 | 0.0263 | 2 | 10 | 4.304 | 10.148 | False |
| 2026 | 0.0269 | 2 | 10 | 4.340 | 10.226 | False |

## Action-bootstrap policy comparison

| seed | policy | aggregate point regret | per-clip oracle regret | action mean | 95% action bootstrap interval |
|---:|:---|---:|---:|---:|:---|
| 2024 | always-short | 0.00000000 | 0.00036112 | 0.00036112 | [0.00024971, 0.00048558] |
| 2024 | always-long | 0.00022562 | 0.00058674 | 0.00058674 | [0.00039933, 0.00084509] |
| 2024 | locked-5-shuffle | 0.00000000 | 0.00036112 | 0.00036112 | [0.00025128, 0.00048444] |
| 2024 | clean-150-pilot | 0.00022562 | 0.00058674 | 0.00058674 | [0.00040647, 0.00081280] |
| 2025 | always-short | 0.00032308 | 0.00068437 | 0.00068437 | [0.00051108, 0.00087777] |
| 2025 | always-long | 0.00000000 | 0.00036129 | 0.00036129 | [0.00020801, 0.00054050] |
| 2025 | locked-5-shuffle | 0.00032308 | 0.00068437 | 0.00068437 | [0.00051520, 0.00087537] |
| 2025 | clean-150-pilot | 0.00000000 | 0.00036129 | 0.00036129 | [0.00020698, 0.00055415] |
| 2026 | always-short | 0.00061996 | 0.00087205 | 0.00087205 | [0.00072530, 0.00104158] |
| 2026 | always-long | 0.00000000 | 0.00025209 | 0.00025209 | [0.00016437, 0.00035092] |
| 2026 | locked-5-shuffle | 0.00061996 | 0.00087205 | 0.00087205 | [0.00072594, 0.00103116] |
| 2026 | clean-150-pilot | 0.00000000 | 0.00025209 | 0.00025209 | [0.00015776, 0.00035615] |

## Policy means by frame-rate stratum

| policy | fps | clips | mean MSE |
|:---|:---|---:|---:|
| always-long | 25/1 | 738 | 0.00861515 |
| always-long | 30000/1001 | 171 | 0.00775275 |
| always-short | 25/1 | 738 | 0.00875644 |
| always-short | 30000/1001 | 171 | 0.00841420 |
| clean-150-pilot | 25/1 | 738 | 0.00861515 |
| clean-150-pilot | 30000/1001 | 171 | 0.00775275 |
| locked-5-shuffle | 25/1 | 738 | 0.00875644 |
| locked-5-shuffle | 30000/1001 | 171 | 0.00841420 |

## Forecast-step means

| policy | step 1 | step 2 | step 5 | step 10 |
|:---|---:|---:|---:|---:|
| always-long | 0.00275767 | 0.00492024 | 0.00845598 | 0.01237637 |
| always-short | 0.00244060 | 0.00491123 | 0.00871506 | 0.01292857 |
| clean-150-pilot | 0.00275767 | 0.00492024 | 0.00845598 | 0.01237637 |
| locked-5-shuffle | 0.00244060 | 0.00491123 | 0.00871506 | 0.01292857 |

## Interpretation

The registered shuffle policy selected the short window for all three seeds. The clean 150-update pilot selected the long window for all three seeds. The assessment outcomes vary by seed, so the result is a prospective failure/sensitivity demonstration rather than a universal ranking of context windows. The clean pilot exceeded the shuffle screen under the registered wall-clock rule for every seed, so the wall-clock track is marked infeasible. Fixed-window and per-clip oracle regret are reported separately.

## Cost evidence update

The v2 evaluation output records final training seconds and assessment inference seconds for both windows in `policy-costs.csv`. The registered wall-clock feasibility decision remains based on pre-assessment screen-calibration timing. It is therefore a screen-budget result under the declared device and 5% tolerance, not a universal end-to-end runtime claim.

The short and long UCF101 adapters have different parameter counts, approximately 7.58M and 15.63M. The policy comparison is consequently conditional on the declared adapter family and input-window implementation.
