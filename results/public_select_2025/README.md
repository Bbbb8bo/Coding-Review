# Clean development selection, training seed 2025

From the repository root with Python and NumPy installed, run

```sh
python -I -B tools/replay_public_select.py --seed 2025
python -I -B tools/replay_public_select.py --seed 2025 --json
python -B -m unittest tests.test_replay_public_select tests.test_selection_replay tests.test_window_selection
```

The eight fits repeat [the 2024 protocol and table schema](../public_select_2024/README.md)
on the same custom Moving MNIST and KTH train and selection units. The
training seed changes initialization, row order and training RNG state.
The two contexts share initialization within each architecture and dataset.
The 1,500-step analysis uses the prefix of the 3,000-update chain.
Selection uses equal weight per independent unit, with 63 components
for Moving MNIST and four people for KTH.

The files contain 24,000 update records, 168 checkpoint summaries and
146,370 rows of ten per-horizon MSEs including the two last-frame copy
references. Candidate arrays were exported from the training run. Copy
errors were recomputed locally from the same selection frames.
The intervals condition on selected checkpoints and on this split.
Additional training seeds do not add independent videos. These tables
contain clean inputs only. No held-out evaluation is reported here.

## Source and limits

The manifest records the SHA-256 of the downloaded archive. The original
terminal completion line was lost. The local digest therefore lacks an
independent comparison with the server's final printed digest. Archive
CRC and member hashes, training identities, optimizer state, checkpoint
contents and numerical projections were checked on the local copy. The
embedded run record covers time through the start of export. No final
export time, total runtime or billing amount has been imputed.
