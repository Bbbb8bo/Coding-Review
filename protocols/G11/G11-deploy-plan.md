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

1. Copy the package and `UCF101.rar` to `input/`. Verify both package and archive SHA-256 before running.
2. Run `python -I -B G11-4090D-01.py preflight --roster g11-roster.json --archive ../input/UCF101.rar` and inspect CUDA, PyTorch, FFmpeg/libarchive, archive SHA, and roster SHA.
3. Run `cache --role selection` and `cache --role assessment` on the archive. This decodes only the 202 roster members, writes immutable cache metadata and per-member decoder hashes, and aborts on any mismatch.
4. Run `select --select-cache ... --runs-root ... --config ... --device cuda`. It runs all five policies on selection only under the frozen 20.0-second end-to-end cap, saves shared/incremental timing, and freezes the policy table. Policies are always-short, always-long, shuffle, same-stage clean-pilot, and prefix-fill.
5. Run `assess --assess-cache ... --runs-root ... --freeze ... --device cuda` once. Save action-level metrics, paired bootstrap intervals, point/oracle regret, and motion-stratum rows.
6. Export logs, manifests, CSV/JSON tables, and environment files into a new evidence directory. Download the archive and shut down the instance.

## Acceptance criteria

The run is usable only when the selection and assessment identities are disjoint, all 101 actions are represented in both cohorts, no assessment value affects policy selection, timing includes load/decode/inference/export, and every result links to frozen hashes. Any failed criterion causes a stop and versioned repair, not an unlogged rerun.

## Budget estimate

This is inference and decoding only. A conservative one-time AutoDL cap is 90 minutes at no more than 1.98 CNY/hour, approximately 2.97 CNY, with no automatic retry or extension. A shorter engineering pilot should be attempted first. This document does not authorize a GPU run.

