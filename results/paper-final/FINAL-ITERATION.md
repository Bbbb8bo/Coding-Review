# Final paper iteration

This final iteration incorporates the G11 independent selection-to-assessment experiment. The train cohort and capacity-matched checkpoints were reused. Selection and assessment clips are disjoint and were selected by a decoder-only eligibility scan before model scoring. The scan rejected 11 malformed candidates and retained the failure logs.

The final claim is conditional. Shuffle matched the short-window default. Clean pilot and prefix-fill made seed-dependent decisions. Prefix-fill had the lowest point MSE on the assessment cohort, but its action-level bootstrap interval crossed zero. The paper does not claim universal adaptive superiority.

The reproducibility bundle is `g11-final-evidence/`. It contains the repaired roster, decoder eligibility scan, freeze manifest, selection timings, assessment CSV, policy summary and failed-cache logs. The generated table is `source/tables/g11-final-policy.tex`.
