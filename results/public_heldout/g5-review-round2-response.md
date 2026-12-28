# G5 review-round2 response status

The second review remains Weak Reject. The theory and paired failure modes are
accepted. Remaining concerns concern practical scope, cost accounting, fresh
permutation stability and the Moving MNIST shift diagnosis.

The audited gSTA replication uses the independent `public-v2/release1`
development roster. The earlier archive bound to the F2-B author-test cache is
preserved with an erratum and excluded from the paper.

The current manuscript reports the corrected gSTA direction, per-seed signal
ratios and regrets, measured cost components, and TOMATO/FORTE related work.
The five recorded shuffle slots are audited by
`tools/analyze_g5_five_shuffle_stability.py`. On KTH ConvLSTM, the long-window
choice frequencies across the five fixed slots are 5/5, 2/5 and 5/5 for seeds
2024, 2025 and 2026. This is a fixed-record audit and is not a fresh
permutation experiment.

The original formal KTH checkpoints are absent from the local and active
AutoDL workspaces. Fresh permutation stability therefore remains open. The
fallback is a targeted KTH ConvLSTM retraining labeled as a new replication.
Moving MNIST boundary-by-speed remains a separate diagnostic follow-up.

