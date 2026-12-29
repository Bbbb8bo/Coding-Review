# G11 task and deployment handoff

## Local package contents

- `g11_make_roster.py`
- `g11-roster.json`
- `G11-protocol.md`
- `G11-stage-story.md`
- the frozen G8/G9 UCF evaluator modules and checkpoint manifest
- the UCF101 archive with the recorded SHA-256

Do not upload old test data or any unrestricted archive member beyond the frozen roster requirement.

## Server sequence after approval

1. Copy `G11-deploy-v1.zip` to `input/` and extract it into a new directory such as `g11-v1/`. The UCF101 archive must already be at `input/UCF101.rar`, with SHA-256 `ca281b51ceea2f8b76625c3271fbfd4539e95ef76da62e523305c7f0bc01e4de`.
2. Make the six frozen G9 capacity-matched run directories available under one `runs-root`. Each must contain `run.json` and `checkpoint-0150.pt` plus `checkpoint-3000.pt` for `seed2024`, `seed2025`, and `seed2026`, windows 2 and 10. Verify against `g11-checkpoint-manifest.json` before running.
3. Run `python -I -B G11-4090D-01.py preflight --roster g11-roster.json --archive ../input/UCF101.rar` and inspect CUDA, PyTorch, FFmpeg/libarchive, archive SHA, and roster SHA.
4. Run `cache --role selection` and `cache --role assessment` on the archive. This decodes only the 202 roster members, writes immutable cache metadata and per-member decoder hashes, and aborts on any mismatch.
5. The checkpoint run manifests bind the original configuration SHA-256 `796b2e43e86384922526340376c2e6b1154600311fbc8eeaad196c1fa771517b`. Run `select --select-cache ... --runs-root <frozen-runs-root> --config-sha256 796b2e43e86384922526340376c2e6b1154600311fbc8eeaad196c1fa771517b --device cuda`. It runs all five policies on selection only under the frozen 20.0-second end-to-end cap, saves shared/incremental timing, and freezes the policy table. Policies are always-short, always-long, shuffle, same-stage clean-pilot, and prefix-fill.
6. Run `assess --assess-cache ... --runs-root <frozen-runs-root> --freeze ... --device cuda` once. Save action-level metrics, paired bootstrap intervals, point/oracle regret, and motion-stratum rows.
6. Export logs, manifests, CSV/JSON tables, and environment files into a new evidence directory. Download the archive and shut down the instance.

## Acceptance criteria

The run is usable only when the selection and assessment identities are disjoint, all 101 actions are represented in both cohorts, no assessment value affects policy selection, timing includes load/decode/inference/export, and every result links to frozen hashes. Any failed criterion causes a stop and versioned repair, not an unlogged rerun.

## Budget estimate

This is inference and decoding only. A conservative one-time AutoDL cap is 90 minutes at no more than 1.98 CNY/hour, approximately 2.97 CNY, with no automatic retry or extension. A shorter engineering pilot should be attempted first. This document does not authorize a GPU run.

