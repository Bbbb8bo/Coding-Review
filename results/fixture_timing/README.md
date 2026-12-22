# Timing on artificial inputs

Run `python -I -B tools/replay_fixture_timing.py` from the repository root.
Python 3.12 and the standard library suffice. Run
`python -B -m unittest tests.test_fixture_timing` to check the pairing.
These are hardware diagnostics on artificial clips. They do not measure
prediction quality on either public benchmark.

The two runs use the same 17 and 55 simulated clips, 24 checkpoints and
batches of eight including final batches of one and seven. Each model pair
uses two clean histories, five prefix shuffles, one reversal and one fill.
The four JSON files preserve original timing members byte for byte.

| Local file | Original member | Run |
| --- | --- | --- |
| cpu.json | timing.json | CPU, four threads, PyTorch 2.6.0 |
| gpu.json | timing.json | Single RTX 4090 D, PyTorch 2.8.0 |
| environment.json | environment.json | GPU |
| benchmark.json | benchmark.json | GPU |

The script verifies digests and reconstructs all expected call identities.
It excludes the CPU-only copy and optical flow controls including their metric
times. The matched comparison covers 540 calls and 3,888 predictions.
Forward and per-frame metric times use wall clocks with device synchronization.
Shuffle time is already part of forward time. Input transfer, decoding,
loading, exports, control methods and statistical resampling are outside
this ratio. CPU and GPU used separate sessions, software versions and warm-up
procedures. This comparison cannot establish end-to-end speedup.

The separate latency measurement used two warm-ups and seven measured calls
per checkpoint and batch size. For each model, history length and batch size,
report the median of the six checkpoint medians, in milliseconds per batch.
The measurements use a fixed order on one device. A shorter history may have
different effects on latency across models. These measurements do not set the
cost used for the window-selection analysis.
