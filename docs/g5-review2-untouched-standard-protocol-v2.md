# G5 review round 2: untouched standard-forecaster protocol v2

## Objective

This experiment addresses the remaining empirical gap in the latest review. It
tests frozen window-selection policies on the official KTH subject-level test
partition. These people are excluded from existing train, select, and
development-assess rosters. The old development roster is never relabelled as
untouched.

## Frozen data partition

- Training and selection remain the existing public-v2 release1 bundle.
- Untouched assessment consists of official KTH test people 02, 03, 05, 06,
  07, 08, 09, 10, and 22 across all six actions and four scenarios.
- The official `00sequences.txt` table determines sequence boundaries. Test
  frames are opened once after this protocol and policy freeze.
- No test row, frame, metric, or derived hash is read during policy calibration.
- A new cache, manifest, decoder fingerprint, and source archive hash are
  sealed before scoring.

## Model and seeds

- Standard forecaster: frozen SimVPv2-gSTA adapter used in G5.
- Seeds: 2024, 2025, and 2026.
- Windows: 2 and 10 input frames.
- Final candidates use 3,000 updates with the frozen training order. The same
  optimizer, batch size, objective, and architecture are used for all policies.

## Three frozen policies

1. `locked-5-shuffle` uses five deterministic non-identity prefix permutations
   on select. It chooses window 10 when shuffle damage exceeds 5% of select
   copy-MSE, otherwise window 2.
2. `clean-150-pilot` compares a 150-update clean short pilot with the frozen
   long candidate on select. It chooses lower unit-balanced select MSE, with
   ties sent to window 10. The selected window is evaluated with its 3,000-step
   final checkpoint. Pilot cost is reported separately.
3. `always-long` always deploys the frozen 3,000-update ten-frame candidate.

The optional `shuffle-abstain` diagnostic is recorded only when the shuffle
margin is within 1 percentage point of the 5% threshold. It cannot alter the
three primary policies or the untouched assessment.

## Budget conditions

- `matched-update` uses 3,000 updates for both final candidates. Screening,
  inference, and pilot costs are reported separately and in total.
- `matched-wall-clock` fixes a per-seed budget from train/select timing before
  assessment is opened. The short clean pilot uses the largest pre-registered
  update count in `{25, 50, 100, 150}` whose complete train-plus-select time is
  no greater than the locked-shuffle screening time plus 5%. If none is
  feasible, the policy is marked infeasible. The final candidate remains the
  same 3,000-update fit, and continuation cost is included.
- No budget or threshold is changed after reading untouched rows.

## Reported quantities

For every seed, policy, budget, and window candidate, report forecast-step MSE
for steps 1--10, all-step MSE, action and person aggregates, total screening
time, final inference time, update counts, checkpoint hashes, and the complete
input hash chain. Report aggregate point regret separately from per-sample
oracle regret. Bootstrap resamples independent people, never frames.

## Stop and fallback conditions

Stop without retry on archive or table hash mismatch, subject overlap, decoder
version drift, output collision, incomplete test members, non-finite values,
disk exhaustion, or an assessment read before freeze. If the GPU run is
unavailable, preserve the frozen protocol and report old development results
without calling them an untouched replication.
