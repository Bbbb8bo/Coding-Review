# G5 approximate parameter-matched sensitivity

This is a preregistered sensitivity analysis of the native standard-model matrix. It matches parameter count approximately and does not match FLOPs, wall-clock time, memory traffic or optimization trajectory.

## Frozen profile

- KTH: 2-frame `hid_T=280`, 8,895,073 parameters. 10-frame `hid_T=64`, 9,075,009 parameters.
- Moving MNIST: 2-frame `hid_T=512`, 38,456,065 parameters. 10-frame `hid_T=448`, 38,007,681 parameters.
- Same public-v2 train/select bundle, optimizer, update budget, three seeds and checkpoint interval as native G5.

## Independent F2-B assess summary

| Dataset | Policy | Long choices | Mean seed regret |
|---|---|---:|---:|
| KTH | shuffle | 3/3 | 0.00023929 |
| KTH | direct clean | 0/3 | 0.00003098 |
| Moving MNIST | shuffle | 3/3 | 0.01135566 |
| Moving MNIST | direct clean | 3/3 | 0.01135566 |

The direction of the native failure modes persists under approximate parameter matching. The evidence is conditional on the adapter, frozen benchmarks, three seeds and F2-B assess cache. It is not an author-test result and does not establish an equal-compute or universal forecaster claim.

Evidence archive SHA-256: `2f2662822bf2fc08eb507b27e783854e08a0d5f8a6ad020924c491ddc36417d8`.
