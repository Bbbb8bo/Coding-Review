# Timing-only pilot on one RTX 4090 D

Run `python -I -B tools/replay_throughput.py` from the repository root with
Python 3.12. Only the standard library is required. The ten JSON inputs are
original return members. The manifest records their byte hashes, the source
archive digest, batch size, seed and the hourly rate used in this projection.

Each case starts independently from seed 2024 in FP32 with deterministic
algorithms, AMP and TF32 disabled. Five warm-up updates precede 50 timed
updates with batch size eight. Each pair shares initial parameters and sample
order. Synchronized wall times include fetching, checks, transfer and the
update. The single selection pass includes all clips, with tail batches of
one. It omits scoring. The separate ten-frame probe uses the first batch,
with plan construction included in the first timing. No model quality scores
or reusable weights were collected.

For each case, multiply its mean update time by the update cap and add one
selection pass at step zero and every 150 updates. The low and high variants
use the fastest and slowest contiguous ten-update blocks of the measured
fifty. This range describes block variation. It has no confidence-level interpretation.
Three-seed times simply scale the single-seed estimate. The 1,500-step
checkpoint is on the same trajectory as the 3,000-step checkpoint.

Startup, upload, data scans, metric computation, checkpoint and artifact I/O,
interventions, baselines, test evaluation, and idle time are excluded.
The price conversion is illustrative. It does not report actual billing or
an inference speedup. No benchmark accuracy is inferred from throughput.
