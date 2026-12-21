# SimVP-Lite synthetic development logs

From the repository root, run the following with Python 3.12 and the standard library.

```text
python -I -B tools/replay_synthetic.py
```

The six gzip files preserve the original CSV bytes for the constant-velocity
(SYN-01) and paired-occlusion (SYN-03) development evaluations. No weight,
image, private path or held-out evaluation data is included. File names bind
the task and training seed. The 396,800 rows cover clean and perturbed
checkpoint evaluations. The same weights may serve several roles or budgets.
The SHA-256 values in `runs.json` are for the uncompressed byte streams.

Each row identifies the mechanism, history length T, update step, model
fingerprint, group, clip, intervention, repeat and prediction horizon.
The last two fields are frame MSE and MAE. Clean, reverse and fill use
repeat zero. The main effect uses shuffles 1 through 5, preserving the last
two observations. Every group has one clip on SYN-01 or two on SYN-03.
All clips contribute ten forecast steps, making the mean over a complete
block equivalent to an equal-group mean.

`runs.json` includes archived checkpoint selections and the development
copy-last baseline MSE. The script uses these inputs and does not reselect
weights. `best` and `latest` denote the selected and final steps under
each update cap. The two additional time roles are available for 2025 and
2026 only. Call `all_rows()` to retrieve all 40 combinations.

The printed table reports S = shuffled long MSE minus clean long MSE,
G = clean short MSE minus clean long MSE and D = S minus G, averaged over
three seeds. A descriptive replay chooses long when S exceeds 5% of copy
MSE. The excess error over the better fixed window is scored on the same
development groups. Those groups informed checkpoint selection. This
replay supports no independent policy or public-benchmark conclusions.
