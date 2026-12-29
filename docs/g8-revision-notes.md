# G8 revision notes

## Trigger

The latest PaperReview assessment remained Weak Reject. Its central request was a prospective natural-video experiment using the same standard forecaster, a locked policy and threshold, an untouched roster, fixed-window and per-sample oracle regret, matched-update and matched-wall-clock accounting, and clearer provenance.

## Changes made

1. Rejected reuse of the old KTH prospective path because its historical cache overlap and checkpoint provenance could not support an untouched claim.
2. Kept the earlier UCF101 FlowResidual run as a historical engineering diagnostic only. It is not pooled with the new policy experiment.
3. Added a standard SimVPv2-gSTA UCF101 adapter and froze the protocol before opening the assessment cache.
4. The first candidate roster stopped before model scoring after a frame-count mismatch. A decoder-only screen selected 303 clips from 101 actions out of 315 candidates. The final roster has no filename overlap with historical train, select or evaluation rosters.
5. Trained seeds 2024, 2025 and 2026 for both two-frame and ten-frame windows, each for 3,000 updates. The locked policies were locked-5-shuffle, clean-150-pilot, always-short and always-long.
6. Added action-bootstrap intervals, clip-level oracle regret, forecast-step means, frame-rate strata, freeze hashes and reproducible CSV/SVG generation.
7. Added explicit training and assessment-inference timing to the cost table. The registered wall-clock decision remains based on the pre-assessment screen calibration and is labelled as such.

## Result

Locked shuffle selected two frames for all three seeds. Clean-150 selected ten frames for all three seeds. The realized fixed-window winner varied by seed. Seed 2024 favored the short window, while seeds 2025 and 2026 favored the long window. The clean pilot exceeded the registered 5% screen-time tolerance in all three seeds, so its matched-wall-clock track is infeasible under this protocol.

The descriptive seed means are not treated as independent deployment samples. The short and long adapters have different parameter counts, approximately 7.58M and 15.63M, so the claim is conditional on this forecaster family and protocol and is not an equal-capacity claim.

## Remaining limitations stated in the paper

- One natural-video benchmark and one standard forecaster family.
- Three training seeds and 303 decoder-eligible clips.
- Parameter count changes with the input window.
- Action-bootstrap intervals condition on the frozen fits and roster.
- The matched-wall-clock clean pilot is infeasible under the registered device and 5% tolerance.
- The experiment demonstrates seed-sensitive policy failure and does not calibrate a universally optimal shuffle threshold.

## Reproducibility

The paper source is `D:\coding review\papers\draft\G8`. The compiled PDF is `main.pdf`. Evidence is under `D:\coding review\management\acceptance\G8\evidence-v2` and mirrored in the repository under `results/public_heldout/g8-ucf-prospective-v2`. The source and evidence were generated from code and retained logs. No synthetic Git history was added.
