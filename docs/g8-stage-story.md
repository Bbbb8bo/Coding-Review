# G8 阶段故事：锁定策略的自然视频前瞻实验

## 最初问题

最新两轮评审认可理论反例和 KTH、Moving MNIST 的失败案例，但认为实证贡献仍缺少同一标准预测器上的自然视频前瞻策略比较。评审要求在测试前锁定阈值和策略，并在未触碰的自然视频 roster 上同时报告 fixed-window regret、per-clip oracle regret 以及匹配更新和端到端时间成本。

## 研究判断

旧 KTH 前瞻结果存在历史测试缓存重叠，不能继续作为 untouched replication。旧 UCF101 结果使用 FlowResidual，只比较了干净上下文长度，不能当作标准 forecaster 的策略实验。于是选择 UCF101 新 roster，并使用显式注册的 SimVPv2-gSTA UCF101 适配器。新 roster 包含 101 个动作，每个动作 3 个视频，共 303 个视频，和历史 train/select/evaluation 名单没有文件名交集。

## 冻结的设计

训练只读 1,390 条 train 视频，策略决定只读 298 条 select 视频，最终评估在 freeze-manifest 完成后才打开 303 条 assessment 视频。三种主策略扩展为四行报告，包括 always-short、always-long、locked-5-shuffle 和 clean-150-pilot。阈值为 shuffle signal / copy MSE >= 5%，clean pilot 固定为 150 updates。三种训练种子为 2024、2025、2026，两个输入窗口均训练 3,000 updates。主 bootstrap 单位是 action，clip 级结果作为敏感性分析。

## 当前工程状态

本地已完成协议、配置、prior-access audit、UCF101 模型支持和分阶段入口的冻结，并将 commit 推送到 GitHub。AutoDL 部署正在进行。尚未读取新 assessment 视频，因此结果尚未产生，也没有根据 assessment 调整阈值或策略。

## 回退措施

如果新 roster、解码器、模型哈希或磁盘条件不满足，保留失败日志并停止，不替换视频或改变阈值。若 matched-wall-clock 不可行，保留 matched-update 主结果并明确报告不可行。若策略没有优于 always-long，论文将保留条件性失败结论，不把负结果改写为普适定理。

## 记录原则

本阶段不补写不存在的实验日志。所有决定、代码、哈希、失败与返修均以实际文件和 Git commit 为准。
