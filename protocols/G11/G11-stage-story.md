# G11 stage story

## Initial idea

The prior PaperReview rounds accepted the counterexample and paired KTH/Moving MNIST diagnosis but continued to question whether the UCF101 screen was independently sampled and fairly cost-matched. G11 therefore targets the remaining empirical validity gap instead of adding another attribution method.

## Problem encountered

The earlier screen reused identities and compared different training stages. A reviewer could reasonably attribute the difference to optimization stage or cohort reuse. A fixed group number also failed for at least one action because that group had no eligible unseen member.

## Decision and correction

I changed the design to choose two genuinely unused groups per action from the frozen archive inventory. The first two available groups are selected, with unused groups 3 and 4 preferred when present. Selection and assessment use different groups, and both are disjoint from prior train/select and assessment identities. The roster generator reads only metadata and rejects incomplete action coverage.

The protocol now freezes five policies, requires same-stage checkpoint-150 clean-pilot scoring, with no claim of fresh retraining, measures end-to-end wall-clock cost, and holds the assessment cohort untouched until all choices are frozen. Motion strata are cut from selection-only quantities. Existing fitted checkpoints are reused transparently, so this experiment is an independent evaluation-cohort test rather than a retraining replication.

## Local result

Roster construction succeeded with 101 selection and 101 assessment rows covering all 101 actions. Every action has two distinct groups and the two roles have no overlapping clip identity. No video bytes were decoded and no model result was produced. The roster SHA-256 is recorded by the build command and must be treated as part of the run manifest.

## Pending work

An independent reviewer must approve the protocol and local checks. Then a bounded GPU engineering run may decode the two cohorts and measure all policy costs. If the adaptive policies collapse to a default or the cost accounting cannot be made common, the fallback is to stop the new screen and revise the paper around a narrower fixed-policy negative result.

