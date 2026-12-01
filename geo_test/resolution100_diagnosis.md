# 100×100 变化几何训练诊断（2026-07-07）

## 总结

这批结果包含三个相互独立的问题：

1. `cycling` 与 `nonproportional` 基本没有优化成功；最可疑原因是二者仍使用 `zero_output=True`，而 100×100 网格下 Transolver 约有一万个 token，输出层零初始化造成的早期梯度衰减比 50×50 严重得多。
2. 当前 800/200 切分是按 trajectory 随机切分，不是按 geometry 切分。20 个几何全部同时存在于 train 和 test；当前测试只表示“见过几何上的新路径”，不能衡量几何泛化。
3. `loading_unloading` 中 `peeq/back_stress` 的巨大相对误差主要是零目标分母造成的指标奇异，不足以证明物理场真的爆炸。

## 历史数据证据

### cycling（34 epochs）

- train physics loss：`0.0150429791 -> 0.0150429381`，仅变化约 `4.1e-8`；
- mean step displacement relative L2：`0.177265 -> 0.177157`，最优 `0.177027`；
- checkpoint 配置：`zero_output=True`；
- epoch 1 到 latest 的相对参数变化约 `0.166`，但没有形成有效的场误差改善。

### nonproportional（37 epochs）

- train physics loss：`0.0220779063 -> 0.0220785491`，反而略升；
- mean step displacement relative L2：`0.187676 -> 0.184872`，最优 `0.183621`；
- checkpoint 配置：`zero_output=True`；
- epoch 1 到 latest 的相对参数变化约 `0.358`，但 physics objective 和场误差均基本停滞。

### loading_unloading（38 epochs）

- train physics loss：`0.0237474 -> 0.0186513`，明确下降；
- mean step displacement relative L2 最优为 `0.011687`（epoch 31），latest 为 `0.019391`；
- mean step von Mises relative L2 最优为 `0.058456`（epoch 31）；
- checkpoint 配置：`zero_output=False`；
- epoch 1 到 latest 的相对参数变化约 `4.27`。

三组之间最显著的配置差异就是 zero-output。代码只对 `loading_unloading` 自动关闭它，这与“只有 loading_unloading 学得动”的结果高度吻合。严格因果仍应通过同一数据、同一随机种子的 `--no-zero-output` 对照实验确认。

## train/test 几何泄漏

训练代码 `split_train_test` 对 1000 条 trajectory 直接随机切 800/200。对于 20 geometries × 50 paths、seed 2026：

- train geometry 数：20；
- test geometry 数：20；
- train/test 重叠 geometry 数：20；
- 每个 geometry 在 train 中约 33--44 条路径，在 test 中约 6--17 条路径。

因此现有 test error 不能回答“未见几何是否泛化”。应先按 `geometry_id` 切分，例如 16 train geometries + 2 validation geometries + 2 test geometries，再在每个 geometry 内保留路径。

## 塑性指标的零分母问题

当前 `relative_l2` 为：

`||prediction-target|| / max(||target||, 1e-12)`。

加载/卸载路径的早期弹性步中，FEM 的 `peeq` 和 `back_stress` 可以严格为零。此时任何数值级非零预测都会被放大为极大的相对误差。因此 history 中间歇出现的 `1e5--1e9` 主要是指标病态。

建议同时报告：

- absolute RMSE / max absolute error；
- 仅在 `||target|| > threshold` 的塑性步计算 relative L2；
- 用全测试集统一分母的 aggregated relative L2，而不是逐步相对误差再平均；
- plastic onset step 的偏差。

## 100×100 分辨率的额外影响

- token 数从约 2,500 增至约 10,000（约 4 倍）；现有 hidden=128、6 layers、64 slices 未随几何复杂度调整。
- 每 epoch 已需约 1,300--1,700 秒；仅训练 34--38 epochs。固定几何旧实验虽然相同 epoch 数曾有效，但新任务同时包含几何与路径变化，不能沿用相同收敛预期。
- 64 个 physics slices 对约一万个不规则节点可能过度压缩局部孔边界信息，平均每 slice 承载更多节点，孔边应力集中更容易被平滑。
- 模型输入仍没有孔边界标记、SDF 或法向，分辨率增加不会自动补上几何语义；反而会增加从“缺失 token 集合”反推边界的难度。

## 推荐的下一轮最小实验

1. 不要继续当前 cycling/nonproportional checkpoint；新目录从头训练并加 `--no-zero-output`。
2. 暂时用 50×50 做快速消融，保持 20 geometries × 50 paths，先确认变化几何训练链路能收敛。
3. 修改为 geometry-level 的 16/2/2 train/val/test 切分。
4. 每个 epoch 不必评估全部 200 条路径；固定少量 validation trajectories，降低约 100--200 秒评估开销。
5. checkpoint 应按 validation displacement/stress 指标选择；当前按 train potential 选模会把 loading-unloading 的 epoch 38 当 best，但场误差最优在 epoch 31。
6. 修复零场相对误差，再判断塑性变量是否真有发散。
7. 基线收敛后再比较 64/128/256 slices，并加入 inner-boundary flag、SDF 和 normal 特征。

## 优先级判断

- P0：关闭 zero-output 做严格对照；按 geometry 切分；修复塑性零场指标。
- P1：validation-based checkpoint；减少每 epoch 全量 FEM-label 评估。
- P2：显式几何特征与 slice 数消融。

本诊断只读取已有数据、history 和 checkpoint；没有修改现有源码、数据或训练结果。
