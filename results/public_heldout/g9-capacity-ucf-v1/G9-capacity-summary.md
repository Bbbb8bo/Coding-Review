# G9 capacity-controlled UCF101 result

This experiment used the frozen G8 train, selection, and untouched assessment boundary. It retrained the same gSTA family with a parameter-matched pair. The short model used `hid_T=380` and the long model used `hid_T=256`.

The short model has 15,608,273 parameters. The long model has 15,632,961 parameters. The relative gap is 0.15805 percent. Both models used the same optimizer, batch size, training order construction, seed set, 3,000 update cap, checkpoint schedule, and 303-clip assessment roster.

The locked shuffle screen selected the short model for seeds 2024, 2025, and 2026. The 150-update clean pilot selected the long model for all three seeds. On the untouched assessment roster, the better fixed action was short for seed 2024 and long for seeds 2025 and 2026.

| seed | short/shuffle point regret | long/clean point regret | short/shuffle oracle regret | long/clean oracle regret |
|---:|---:|---:|---:|---:|
| 2024 | 0.00000000 | 0.00008574 | 0.00049111 | 0.00057685 |
| 2025 | 0.00011181 | 0.00000000 | 0.00063104 | 0.00051923 |
| 2026 | 0.00060758 | 0.00000000 | 0.00088016 | 0.00027258 |

The result removes the largest capacity confound for this UCF101 comparison, while leaving the policy conclusion conditional. It does not provide a second selection cohort, a second assessment roster, or a universal reliability claim.
