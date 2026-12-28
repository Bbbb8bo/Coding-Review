# Standard gSTA fresh-permutation audit

`g5_fresh_permutation_standard.py` reads only the frozen `train-select-1`
bundle and the 3,000-update window-10 checkpoints for KTH and Moving MNIST.
It opens no `assess` or `test` path. For each dataset and seed it draws 20
independent sets of five distinct non-identity permutations of the first eight
input frames, then records `S`, `S/C`, the 5% decision, checkpoint hashes, and
the environment.

The output is selection-only. It can be joined later to a previously completed
independent assess table by `(dataset, seed)`. No assess metric is read by the
script and no claim about held-out regret is made by this audit alone.

Example on the GPU worker

```bash
python -I -B -u tools/g5_fresh_permutation_standard.py \
  --data-root data/derived/public-v2/train-select-1 \
  --runs-root runs \
  --output runs/g5-standard-fresh-permutation-v1 \
  --device cuda
```

The run directory must contain `g5-standard-formal-{dataset}-seed{seed}-w10`
folders with a `binding.json` and `3000.pt`. The output records
`selection_only=true`, `assess_opened=false`, and `test_opened=false`.
