# Moving MNIST boundary-speed formal diagnostic

Three seeds (2024, 2025, 2026) were run with four train conditions, two context windows, 1,500 updates, and 64/32/64 train/select/test clips per condition. The four conditions are linear-1x, linear-2x, bounce-1x, and bounce-2x. Each report contains clean selection scores, the locked five-permutation shuffle score, direct and shuffle choices, cross-condition test MSE, and policy regret.

The three seed reports are retained in the management acceptance directory. This repository directory contains the policy/regret aggregate and is a diagnostic supplement. It is not a replacement for the original public benchmark evaluation and does not open the author test cache.
