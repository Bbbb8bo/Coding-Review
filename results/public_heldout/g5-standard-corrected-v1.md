# G5 corrected independent-development replication

Date: 2026-12-28

## Scope

The earlier G5 standard and capacity archives were mislabeled. Their input hashes matched the F2-B author-test cache, so they are preserved with errata and excluded from independent-development claims.

This corrected run uses the frozen `D:\coding review\data\derived\public-v2\release1` development roster. The author test split remains unopened.

## Training and evaluation

- Audited SimVPv2 gSTA-based adapter
- KTH and Moving MNIST
- Context windows 2 and 10
- Seeds 2024, 2025 and 2026
- 3,000 updates per case, checkpoint every 150 updates
- 12 completed training cases and one evaluator run
- KTH assess 1,634 windows from four people
- Moving MNIST assess 63 clips
- Evaluator output rows 20,364

## Correct results

| Dataset | Policy | Long choices | Mean seed regret | Seed interval |
|---|---:|---:|---:|---:|
| KTH | shuffle | 3/3 | 0.00023221 | [0.00019292, 0.00029574] |
| KTH | direct clean | 0/3 | 0.00006301 | [0.00002435, 0.00009241] |
| KTH | clean-150 | 0/3 | 0.00003652 | [0.00001455, 0.00006193] |
| Moving MNIST | shuffle | 3/3 | 0.00010222 | [0.00007886, 0.00012440] |
| Moving MNIST | direct clean | 3/3 | 0.00010222 | [0.00007886, 0.00012440] |
| Moving MNIST | clean-150 | 3/3 | 0.00061129 | [0.00012320, 0.00147370] |

The unit-level interval for Moving MNIST includes zero. The seed interval above is descriptive and should not be treated as a population guarantee.

## Paper decision

The paper now reports the corrected standard replication as conditional evidence. It no longer reports the contaminated capacity-matched numbers. A fresh capacity sensitivity on the release1 development roster remains future work.

## Reproducibility

Correct evaluator archive: `correct-standard-output3.tar`

SHA-256: `265e07c095eac437dfc1282372516e68c86f78b997a493af3e387d9d674ab742`

Correct assessor binding SHA-256: `eaadd06f6d6715018a8193344d1cb933ffe232d8d034496348747e02a8473eef`

The original mislabeled archives and the erratum commits are retained. No old result was silently overwritten.