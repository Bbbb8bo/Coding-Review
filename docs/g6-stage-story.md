# G6阶段科研过程记录

## 最初问题

评审要求在 untouched roster 上用标准 forecaster 复核三种策略，并把选择成本拆成 matched-update 与 matched-wall-clock。三种冻结策略是 locked-5-shuffle、clean-150-pilot 和 always-long。评价指标同时报告固定窗口 aggregate regret 与 per-sample oracle regret。

## 过程中发现的问题

第一版 round2 KTH 运行被错误标成 untouched。审计发现它使用的 3,568 个 KTH 窗口与既有 F2-C author-test cache 完全重合，而且脚本读取了旧 `runs` 检查点，未使用校正后的 12 项标准训练矩阵。该运行还使用了未注册的 25-update pilot，且初版 aggregate oracle 按行取最小值，违反了预注册的 unit-level 定义。

## 采取的修正

保留原始输出并提交 `g5-review2-run-erratum-20261229.md`，标记为 contaminated/invalid，禁止进入论文表格、图表和模型决策。随后冻结新的 Moving MNIST source-instance roster，排除历史 source digest、source pair、trajectory、边界范围和既有 hash。渲染后又用独立脚本检查 whole、protected-tail 和 future hash，与 F2-A author cache、B3 split 和 G4 whole hash 的交集均为零。

标准 forecaster 使用 corrected G5 formal archive。所有决策先在 public train/select 上完成，然后才打开 256 个新 Moving MNIST 单元。clean-150 比较 0150-step short 和 0150-step long，选出的窗口再用相应的 3000-step checkpoint 计分。wall-clock 计算包含两个 pilot fit 的 ready time 和两个 pilot selection forward time。任何不匹配都会停止流程。

## 结果

* shuffle 在零阈值与 5% 阈值下，三个 seed 都选择十帧。
* clean-150 在 seed 2024 选择两帧，在 2025 和 2026 选择十帧。
* 新 roster 上 shuffle 与 always-long 的 aggregate fixed-window regret 都为零。
* clean-150 在 seed 2024 的 aggregate regret 为 0.01620，另外两个 seed 为零。
* clean pilot 的总成本约为 40.4--40.9 秒，shuffle screen 为 0.59--1.11 秒，因此三个 seed 的 matched-wall-clock clean pilot 都判为 infeasible。
* seed-level 结果仅作条件性描述，256 个单元来自同一冻结生成协议，不能外推为普适排序。

## 对论文的影响

论文新增了严格 fresh Moving MNIST transfer check，表格和图由 `tools/g6_plot_results.py` 生成，源图 PDF 与 CSV 均保留。主文维持条件性叙述，详细实验放入附录。KTH round2 不再作为 untouched 证据。当前结论是，shuffle 在这批新单元上复现了 always-long 的固定窗口结果，clean pilot 在一个 seed 暴露出选择风险，同时 wall-clock 成本明显更高。它支持“需要同时报告选择信号、refit 结果和成本”，没有支持普适的窗口选择规则。

## 复现材料

* 协议：`docs/g6-fresh-transfer-protocol-v3.md`
* roster 与 hash audit：`management/acceptance/G6/digits`
* GPU 证据：`management/returns/G6/g6-fresh-transfer-v1-review`
* 原始结果：`results/public_heldout/g6-fresh-transfer-v1`
* 论文构建：`management/acceptance/G6/paper-v6`
* Git commits：`76b3e47`、`51a01ce`、`3172518`、`d429489`、`0570fa6`、`d337971`、`b1b3ff7`、`ec51472`、`954ee81`、`458a411`

Final paper-v6 PDF SHA-256: 976B88ECE9C7128E673AD66029191C087B8CA13D8EB30ECF94F215AA8C77A399.
Final source ZIP SHA-256: F612F8F063992A7690A2809864EBDFC88F7654713865C8B1220C24C0863734BA.

