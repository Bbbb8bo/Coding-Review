# Clean development selection, training seed 2026

Run from the repository root using Python and NumPy.

```sh
python -I -B tools/replay_public_select.py --seed 2026
python -I -B tools/replay_public_select.py --seed 2026 --json
python -B -m unittest tests.test_replay_public_select tests.test_selection_replay tests.test_window_selection
```

This run uses the [same protocol and numerical schema](../public_select_2024/README.md)
as seeds 2024 and 2025. The four model and dataset combinations each have
a separately trained 2-frame and 10-frame predictor. The eight chains yield
24,000 updates and 168 candidate checkpoints. The 146,370 error rows include
1,722 last-frame copy references computed on the same selection frames.
Every row contains ten horizon-specific errors. Selection averages clips
within a unit before averaging the 63 Moving MNIST components or four KTH
people equally. All training seeds reuse the same selection samples.

The server's final archive SHA-256 matched the local file. The worker exited
with status zero. Its only stderr output was a Python exit-time failure to
remove a temporary directory (stale file handle, errno 116). The archive,
per-file hashes, all update identities, candidate model and optimizer states,
and raw selection scores passed verification. The cleanup warning remains
in the original log. No replacement training was performed.

The same nominal GPU and software versions produced shorter update and
selection times than in the first two runs. Hardware clock and system load
were not recorded. Use the 3,000-update best checkpoints for the primary
comparison. Interpret the equal-time choices within the measured run.
The KTH ConvLSTM long window still improved by more than 5% over the final
300 updates. At the secondary 1,500-update budget, both endpoint rules
gave a negative gain for this pair. All candidates and rules are retained.
These are selection-set diagnostics. No independent evaluation or new
history-perturbation scores are included here.
