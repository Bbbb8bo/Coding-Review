# Fresh KTH ConvLSTM permutation stability audit

This directory contains a bounded fresh-permutation audit of the archived public KTH ConvLSTM fits. It reads only the train/select run directories and never opens an assess or test path.

- Protocol: `g5-kth-convlstm-fresh-permutation-v1`
- Seeds: 2024, 2025, 2026
- Draws per seed: 20
- Permutations per draw: 5 distinct non-identity permutations of prefix frames 0--7
- Threshold: `S > 0.05 * copy_MSE` selects the long window
- Permutation RNG seed: 20261229
- Inference: FP32, CUDA, deterministic archived environment, batch size 64

The audit is a bounded stability check. It does not estimate population-level selection reliability and does not replace a larger replication study.

`summary.json` and `draws.csv` were copied from the AutoDL output. The original console log is retained for provenance.
