# G11 stage story

## Starting question

G10 asked whether a low-cost perturbation score can choose between two and ten input frames when the two candidates are refit under a fixed update budget. The latest external review accepted the diagnostic core but identified a practical gap. The clean-150 screen used unequal training stages, and the UCF101 policy comparison used one frozen cohort where both rules collapsed to fixed defaults.

## What changed in G11

G11 is a source-only revision of the frozen G10 evidence. It removes a repeated Section 6 threshold-scan block, keeps one canonical threshold table, reconciles the signed-contrast confidence-interval endpoints with the released CSV, and states one terminology rule. “Full clean” means the final 3,000-update clean fits. “clean-150” means a 150-update selection pilot. “Final checkpoint” means the corresponding frozen 3,000-update fit used for assessment. Fixed-window regret and per-clip oracle regret are separate estimands.

## Decisions and checks

No new cohort, training run, GPU result, or deployment claim is added in G11. Every revised number is sourced from the frozen G10 CSV or JSON record. The paper now states that clean-150 is a low-fidelity decision screen and that its timing cannot be read as a matched wall-clock full refit. It also states that the capacity-matched result remains a same-roster robustness check rather than an independent replication.

## Remaining problem and next gate

The review still requires a prospective common wall-clock comparison of the locked shuffle, a same-stage short clean screen, prefix or reversal probes, and fixed defaults. It also asks for an independent selection/assessment cohort, a competitive standard forecaster, and motion or foreground stratification. These are experimental gates for the next stage. Until they are completed, G11 retains conditional claims and does not claim that shuffle is useful in general or that a policy improves over defaults.
