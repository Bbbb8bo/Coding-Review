# G6 fresh transfer protocol v3

## Objective

Test whether the registered shuffle screen, a clean short-window pilot, and an always-long policy transfer to a genuinely fresh Moving MNIST roster when the forecaster is a standard SimVPv2-gSTA adapter. This is a transfer check for the tested synthetic benchmark. It does not replace a fresh KTH subject-level replication.

## Frozen data and weights

The 256 evaluation units are frozen in `digits/roster-freeze.jsonl` before any frames are read. They are generated from source indices beyond the historical range and exclude the B3 split, G4 assignments, boundary source ranges, source-image digests, source pairs, and trajectory identities recorded by the audit. Rendered whole, tail, and future hashes have zero intersection with the F2-A author roster and the B3 split. The raw MNIST pool and all frame hashes are recorded after rendering.

The standard forecaster is the corrected G5 formal matrix. For Moving MNIST, seeds 2024, 2025, and 2026 and windows 2 and 10 use the 0150 and 3000 checkpoints from `g6-archive/g5-correct-standard-runs`. No legacy checkpoint is admissible.

## Policies and cost accounting

* `locked-5-shuffle` uses the 3000-step long model and five deterministic permutations of the first eight frames on the public select block. The action is frozen before fresh frames are opened. A 5% threshold is evaluated at zero margin and at a 5% deployment charge.
* `clean-150-pilot` compares the 0150-step short and long checkpoints on the public select block. Its decision is frozen before fresh frames are opened, then the selected window is scored on the fresh roster with its corresponding 3000-step checkpoint. The 0150 checkpoints are the registered pilot fits used for the matched-wall-clock accounting.
* `always-long` always uses the 3000-step long model.

The matched-update comparison charges the registered 150-update pilot plus inference. The matched-wall-clock comparison uses measured screen, pilot, and final-inference times. If the clean pilot is more than 5% slower than the shuffle screen for every registered candidate, the wall-clock candidate is marked infeasible and no replacement budget is chosen.

## Estimands

Report forecast-step MSE and unit-level bootstrap intervals. Aggregate fixed-window oracle regret is the selected policy unit mean minus the smaller of the two fixed-window unit means. Per-sample oracle regret is the mean of each selected unit's error minus its own shorter-window minimum. These quantities are reported separately. No row-wise minimum is used for the aggregate oracle.

## Stopping and rollback

Any fingerprint mismatch, data overlap, missing checkpoint, or non-finite prediction stops the run. The contaminated KTH round2 output is retained only under the erratum and is excluded from all tables and decisions. If this fresh roster produces no useful separation, the manuscript reports the null result and retains the current negative-results framing.

