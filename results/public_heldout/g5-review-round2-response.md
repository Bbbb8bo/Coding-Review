# G5 review-round2 response status

The second review remains Weak Reject. The theory and paired failure modes are
accepted. Remaining concerns concern practical scope, matched-cost accounting,
fresh permutation stability and the Moving MNIST shift diagnosis.

The audited gSTA replication uses the independent `public-v2/release1`
development roster. The earlier archive bound to the F2-B author-test cache is
preserved with an erratum and excluded from the paper.

The current manuscript reports the corrected gSTA direction, per-seed signal
ratios, separate aggregate point regret and per-sample oracle regret, measured
cost components, and TOMATO/FORTE related work. The five recorded shuffle slots
are audited by `tools/analyze_g5_five_shuffle_stability.py`. On KTH ConvLSTM,
the long-window choice frequencies across the five fixed slots are 5/5, 2/5
and 5/5 for seeds 2024, 2025 and 2026. This fixed-record audit is distinct from
the fresh-draw audit.

A bounded fresh-draw audit is now complete on the archived KTH ConvLSTM fits.
For each seed, 20 independent five-permutation draw sets were evaluated.
Long-choice frequencies were 55%, 45% and 75%, with S/C ranging from 3.31% to
6.57%. This is evidence of threshold sensitivity conditional on the archived
fits, not a population estimate. The raw draws and protocol are archived with
the reproducibility package.

The Moving MNIST boundary-by-speed matrix is archived as a separate diagnostic
follow-up. It varies linear/reflected boundary motion and one/two-times speed
across three seeds, and confirms that policy choices can change under these
controlled shifts without identifying either factor as the historical reversal's
unique cause.

The Table 3 clarification distinguishes aggregate point regret from per-sample
oracle regret. On the audited KTH gSTA replication, direct clean selects short
in all three seeds and has zero aggregate point regret because the development
gain is negative, while its per-sample oracle regret remains positive.
