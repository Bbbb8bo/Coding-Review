# G6独立实验结果报告

## 实验边界

本报告只使用 G6 fresh Moving MNIST roster。此前 KTH round2 因与 F2-C author-test cache 重合而作废，见 `g5-review2-run-erratum-20261229.md`。

## 冻结对象

- 256 个新单元，source-instance pair 与 trajectory 唯一
- whole、protected-tail、future hash 对 F2-A author cache、B3 split 和 G4 whole hash 的交集均为 0
- 标准 SimVPv2 gSTA，seed 为 2024、2025、2026
- 两个窗口，2 帧和 10 帧
- corrected G5 checkpoints，0150 用于 clean pilot，3000 用于 fresh scoring
- 策略为 locked-5-shuffle、clean-150-pilot、always-long

## 选择结果

| Seed | Shuffle 0% | Shuffle 5% | Clean-150 |
|---|---:|---:|---:|
| 2024 | 10 | 10 | 2 |
| 2025 | 10 | 10 | 10 |
| 2026 | 10 | 10 | 10 |

## Fresh roster 结果

| Seed | Policy | Window | MSE | Aggregate fixed-window regret | Per-sample oracle regret |
|---|---|---:|---:|---:|---:|
| 2024 | shuffle / always-long | 10 | 0.0167107 | 0 | 0 |
| 2024 | clean-150 | 2 | 0.0329115 | 0.0162008 | 0.0162008 |
| 2025 | shuffle / clean-150 / always-long | 10 | 0.0168726 | 0 | 0 |
| 2026 | shuffle / clean-150 / always-long | 10 | 0.0171328 | 0 | 0 |

## 成本结果

Shuffle screen 用时 0.59--1.11 秒。两个 150-update pilot fits 加 selection 用时 40.4--40.9 秒，三个 seed 均超过 shuffle screen 的 5% wall-clock 预算，因此 clean-150 的 matched-wall-clock 记录为 infeasible。

## 结论边界

本轮支持以下条件性结论。干净短窗 pilot 在一个 seed 上会选择错误窗口，且在该实现中成本更高。五次 shuffle 在这批新单元上与 always-long 一致。结果不能证明 shuffle 在其他数据集、训练预算或 forecaster 上普遍优于 clean comparison，也不能替代新 KTH subject-level replication。
