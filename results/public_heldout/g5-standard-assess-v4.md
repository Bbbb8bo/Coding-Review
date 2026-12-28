# G5 heldout v4 验收记录

## 证据身份

- 评价归档：`heldout-v4-evidence.tar`
- 归档 SHA-256：`d71beeb5853a14fe4a06ebdc7ec2930a1460d80b7f7457940a1b817f2fa68e2b`
- 评价输出 schema：`g5_standard_heldout_v2`
- assess binding SHA-256：`f6ce3352059430eec970f9755ad1d961b43323cf4656e65fbf837e808c1f3412`
- 评价输入：F2-B 冻结 assess 缓存。作者正式 test 集未打开。

## 工程核验

- `sample_metrics.csv` 162,816 条数据行
- `unit_metrics.csv` 120,108 条数据行
- `policy_summary.csv` 24 条数据行
- `selection_signals.csv` 6 条数据行
- `seed_bootstrap.csv` 8 条数据行
- 所有数值有限，策略集合为 `shuffle`、`clean_150`、`direct_clean`、`oracle`
- regret 没有负值
- v4 的 `policy_summary.csv` 与修正版 v3 逐字节一致
- provenance 完整记录四个 dataset/window 参数量，并区分文件 SHA 与数组规范化 SHA

## 数值结论

KTH 上，shuffle 三个种子均选择十帧，direct clean 三个种子均选择两帧。seed-level 平均 regret 分别为 `0.00016464` 与 `0.00004895`。Moving MNIST 上，shuffle 和 direct clean 三个种子均选择十帧，平均 regret 均为 `0.00788385`。`clean_150` 的平均 regret 分别为 KTH `0.00003963`、Moving MNIST `0.00063627`，但它属于 150 更新 checkpoint family，不能和 3,000 更新策略当作同一成本条件。

## 论文可用范围

这组结果支持条件性结论。固定在 SimVPv2-GSTA adapter、两个 benchmark、三个训练种子、3,000 更新预算和 F2-B assess 缓存时，shuffle 代理与直接 clean 选择可能系统性分歧，且选择结果可能在独立缓存上产生 regret。结果不能支持普遍 forecaster 结论，不能写成作者 test 泛化结果，也不能写成纯上下文因果结论，因为 2 帧和 10 帧模型参数量不等。

## 反方必须关注的边界

- assess 不是作者正式 test
- 2/10 帧参数量不等
- `clean_150` 是等更新数比较，不是等墙钟或等 FLOP 比较
- KTH 只有 9 个 person units，区间不应过度解读
- Moving MNIST 的 roster unit 相关性需要说明
- 5% 阈值与 5 次非恒等置换来自冻结协议，不能写成调参结果
- 如追求更强主张，应先做统一骨干或容量匹配的最小补充实验
