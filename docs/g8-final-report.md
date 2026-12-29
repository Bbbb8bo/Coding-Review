# G8 final report

## Completion

G8 completed a prospective UCF101 natural-video policy experiment on a decoder-eligible, hash-separated assessment roster. The final roster contains 303 clips from 101 actions. The first candidate roster was stopped before model scoring because its first decoder check found a logged frame-count mismatch. A decoder-only screen then selected the final 303 clips from 315 candidates.

## Frozen experiment

- Standard SimVPv2-gSTA adapter
- Seeds 2024, 2025 and 2026
- Two-frame and ten-frame inputs
- 3,000 updates for each final fit
- Locked five-shuffle threshold of 5%
- Clean pilot fixed at 150 updates
- Policies: always-short, always-long, locked-5-shuffle and clean-150-pilot
- Assessment opened only after freeze-manifest completion
- Action-level bootstrap intervals with clip-level oracle regret as sensitivity analysis

## Results

The shuffle policy selected two frames for all three seeds. The clean pilot selected ten frames for all three seeds. Seed 2024 favored the short window. Seeds 2025 and 2026 favored the long window. The result demonstrates seed sensitivity under this protocol and does not establish a universal ranking.

Descriptive means across the three seeds were as follows.

| policy | fixed-window point regret | per-clip oracle regret |
| --- | ---: | ---: |
| always-short / locked-5-shuffle | 0.00031435 | 0.00063918 |
| always-long / clean-150-pilot | 0.00007521 | 0.00040004 |

The clean pilot took 10.15--11.34 seconds in screen calibration versus 4.30--5.16 seconds for the shuffle screen, so the clean pilot was infeasible under the registered 5% wall-clock tolerance for every seed. The matched-update comparison remains the primary comparison.

## Interpretation boundary

The two-frame and ten-frame adapters have different parameter counts, approximately 7.58M and 15.63M. The result is therefore conditional on the declared adapter family and window implementation. Action-bootstrap intervals condition on the three fitted seeds and frozen roster. They are not pooled independent training-seed intervals. The experiment supports a narrower claim that a cheap shuffle proxy can choose a seed-sensitive action on a prospective natural-video workload. It does not calibrate a universally optimal threshold.

## Deliverables

- Paper PDF: `D:\coding review\management\acceptance\G8\paper-v8\paper-v8.pdf`
- Paper source: `D:\coding review\management\acceptance\G8\paper-v8-source.zip`
- Paper PDF SHA-256: `210ab6d6f0272786b0c7ea055104481af17ecd9ce4ecda917c16e2eb33807726`
- Evidence: `D:\coding review\management\acceptance\G8\evidence-v2`
- Repository mirror: `results/public_heldout/g8-ucf-prospective-v2` and `results/paper-v8`
- Latest repository commits: `e20190f`, `3b7cae2`, `25eace3`, `c288b92`

All plots in this stage are code-generated. The source scripts, CSV logs, failed roster record and hashes are retained. No fabricated history or retrospective experiment record was added.
