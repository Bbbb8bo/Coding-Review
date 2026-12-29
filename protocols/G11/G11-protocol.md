# G11 protocol: independent cohort and matched wall-clock screening

## Motivation

The latest review identified a remaining validity gap. The prior UCF101 screen reused a cohort and compared a perturbation score with clean-pilot scores at different training stages. G11 is designed to answer that criticism directly. The protocol separates selection from assessment, compares all policies under one measured wall-clock cap, and records shared versus incremental costs.

## Frozen cohorts

`g11-roster.json` contains 202 metadata rows, one selection and one assessment clip for each of the 101 UCF101 actions. For every action, the two clips come from different archive groups. Both groups are absent from the prior train/select and G8 assessment identities. Group selection prefers unused groups 3 and 4, then chooses the first two available unused groups if a preferred group is unavailable. No video bytes were read during roster construction. The archive SHA-256 is frozen as `ca281b51ceea2f8b76625c3271fbfd4539e95ef76da62e523305c7f0bc01e4de`.

The fitted training cohort is explicitly marked `train_cohort_reused=true`. This is a frozen-fit external-cohort experiment, not a claim of independent retraining. A future retraining replication must use a separate training cohort and will be labeled separately. G11 fixes the capacity-matched gSTA checkpoint family used in G9, with parameter counts 15,608,273 for window 2 and 15,632,961 for window 10. For every seed, the only permitted files are `seed{seed}-w2/checkpoint-0150.pt`, `seed{seed}-w2/checkpoint-3000.pt`, `seed{seed}-w10/checkpoint-0150.pt`, and `seed{seed}-w10/checkpoint-3000.pt`, bound by their run manifests, config hash, source-script hash, and checkpoint SHA-256 in the deployment manifest.

## Candidates and policies

All policies use the same frozen checkpoint family and the same target, preprocessing, and assessment roster.

1. `always_short` deploys the short-context checkpoint.
2. `always_long` deploys the long-context checkpoint.
3. `shuffle` scores a fixed, prespecified number of distribution-preserving shuffles of the long input and applies the frozen threshold.
4. `clean_pilot` scores short and long candidates at the same update stage and under the same pilot wall-clock cap. It must not compare a 150-update short model with a 3000-update long model.
5. `prefix_fill` is a deterministic prefix-fill screen using the long model. For every selection clip, the first eight history frames are replaced by frame 8 and the last two history frames are retained. The transformed-minus-clean loss is aggregated across the 101 selection actions. The policy takes one global long action when that aggregate signal is at least the same 5% copy-MSE threshold used by `shuffle`, and one global short action otherwise. Reversal is excluded from the primary five-policy comparison and can only be reported as a predeclared diagnostic.

The primary comparison reports all five policies. Every policy produces one global action for the entire assessment roster, so the decision unit is identical across screens. The four adaptive/screening policies are compared with both always-window controls. No policy is tuned on assessment data.

## Wall-clock accounting

Before selection, freeze a **20.0 second end-to-end cap per policy screen**. This value is registered before opening the new selection or assessment clips. It is a conservative engineering cap above the largest previously observed clean-pilot component time, with room for model load and output export. The clock starts before process setup and model loading and stops only after the decision table is atomically written. It includes model load, warm-up, cache access or decode, inference, perturbation generation, scoring, and export. The server must record each component and whether it is shared by all policies or incremental for a policy. The cap is not rounded again after observing a result. A policy that exceeds 20.0 seconds is marked infeasible and is not silently granted extra time. The primary runner uses the two frozen `checkpoint-0150.pt` models as a same-stage low-fidelity pilot. It does not claim that those optimizer updates were rerun inside the screen. If a fresh optimizer-reset pilot is commissioned, both fits must use the same initialization protocol for exactly 150 updates and include both optimizer runs plus scoring/export inside the same 20.0 second cap. The final assessment uses the frozen 3,000-update fits. GPU speedups may be reported, but the decision rule uses the same 20.0 second cap and cost accounting.

## Selection and assessment

Selection uses only the 101 selection clips. Freeze policy choices, thresholds, and the selected window before opening assessment. Assessment then runs once on the 101 disjoint assessment clips. Report action-balanced MSE, paired long-minus-short differences, bootstrap intervals over actions, and point regret relative to the action-wise oracle. Keep oracle regret separate from deployment charge and from selection-copy MSE.

Motion strata use one fixed feature, `mean_{t=2..10,c,r,col}|X_t-X_{t-1}|` over the first ten history frames, averaged over channel, row, and column. The low/high cutpoints are the selection-cohort 33rd and 67th percentiles, with the middle stratum retained. These cutpoints are frozen before assessment and applied unchanged. Foreground analysis, if retained, uses the union of the nine consecutive-difference maps thresholded at 0.10 per pixel and is descriptive only. Report the signed long-minus-short contrast and policy regret by stratum, with action counts and intervals. Do not infer strata, thresholds, or masks from assessment outcomes.

## Required records

Save the frozen roster and SHA-256 values, environment information, per-policy elapsed components, selection scores and decisions, assessment predictions and metrics, action-level paired rows, bootstrap seeds, and a manifest linking every result to the checkpoint/config/data hashes. Preserve failures and infeasible policies. Never replace an old run in place.

## Decision gates and rollback

- If a policy uses assessment to tune its threshold or if selection and assessment identities overlap, invalidate the run.
- If the clean pilot is not same-stage and wall-clock matched, report it as exploratory and do not use it as the primary comparison.
- If each adaptive policy's frozen action equals one of the two fixed defaults and no adaptive policy shows nonzero improvement over the corresponding default, stop adding screens and narrow the claim to a conditional negative result about these fixed policies.
- If motion strata have too few actions, merge strata using selection-only cutpoints and report the merge.
- If a signed long-minus-short interval contains zero, a stratum has fewer than 20 represented actions, or a policy exceeds the 20.0 second cap, the corresponding result is descriptive and cannot support a policy-superiority claim.
- If decoder or cache validation fails, stop before assessment. Rebuild only with a versioned package and retain the failure log.

No GPU run is authorized by this document. The next gate is independent review of this protocol and a local smoke test. Only after that gate should a bounded AutoDL run be requested.

