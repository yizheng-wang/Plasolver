# 变化几何实验诊断（2026-07-06）

## 结论

目前的结果不能用于判断“Transolver 是否具备几何泛化能力”。当前变化几何数据集是 1000 个不同 GRF 孔洞和 1000 条不同加载路径，但用于评估的 checkpoint 与 `numerical_results/path` 中固定四分之一圆孔实验的 checkpoint **SHA256 完全相同**。因此当前数值主要反映旧模型对新几何的 zero-shot 外推，而不是模型在变化几何数据上训练后的泛化。

## 已核实的证据

1. 当前数据 `data/displacement_cycling_plasticity.h5`
   - 1000 个 geometry，1000 个不同 node mask；
   - 1000 条 trajectory，1000 条不同 load schedule；
   - active nodes 为 2348--2445，active elements 为 2207--2315；
   - 配置中的 `geometry_type` 为 `grf`。

2. 旧数据 `numerical_results/path/data/displacement_cycling_plasticity.h5`
   - 名义上有 1000 个 geometry，但只有 1 个唯一 node mask；
   - 1000 条不同 load schedule；
   - 配置中的 `geometry_type` 为 `quarter_circle`。

3. 当前与旧实验的 `checkpoint_best.pt`
   - SHA256 均为 `C48D04C3ED0C8AB0EFC6EA941EDE43387998C6EA43AF974DAF3F297A1445C8A5`；
   - 文件大小和修改时间也相同；
   - 两边 `history.json` 的 53 个 epoch 完全一致。

4. 指标变化与 zero-shot 几何外推一致
   - 固定几何旧评估：displacement relative L2 mean = 0.01256；
   - GRF 几何当前评估：displacement relative L2 mean = 0.19387；
   - GRF 结果来自旧 checkpoint，不能视作变化几何训练结果。

## 代码层面的主要问题（按优先级）

### P0：输出目录与 checkpoint 没有数据集身份保护

训练输出目录只由数据文件 stem 决定。新旧数据都叫 `displacement_cycling_plasticity.h5`，因此会落入同一个 run 目录。checkpoint 不保存数据文件路径、文件 hash、geometry type、几何统计或 train split，resume/evaluate 时也不校验这些信息。这正是本次旧模型被静默用于新数据的根因。

### P0：没有真正的几何泛化切分

生成器把所有 geometry 和 trajectory 的 split 都写成 `dataset`；训练使用 `store.records` 全部记录；评估默认只是 `records[:max_records]`。所以即使重新训练，也只能测训练集拟合，不能测未见几何泛化。应按 `geometry_id` 划分 train/val/test，确保同一几何绝不跨 split。

### P1：一个几何只配一条路径，几何与路径完全混杂

现在 `geometry_i` 只对应 `schedule_i`。网络无法从数据中辨别响应差异来自几何还是加载路径。理论上的算子是 `response = F(geometry, load history, state)`，训练数据却只沿 `(geometry_i, path_i)` 的对角线采样。建议每个几何配多条独立路径，并让部分路径种子跨几何复用，形成近似笛卡尔积设计。

### P1：几何编码过于隐式

Transolver 只接收 active-node 坐标和材料/状态/边界加载特征。孔洞形状仅通过“token 集合中缺了哪些规则网格节点”间接表达；没有 hole-boundary 标记、到孔边界的 signed distance、边界法向、局部邻接/单元占据率。初始步的塑性状态全为零，此时局部节点很难明确知道自己是否位于孔边界，而应力集中恰恰由此决定。

建议至少增加：`solid_mask`、到内边界的 signed distance、内边界标记、边界法向 `(nx, ny)`；最好再加入局部连接度/邻域占据率。若继续只用 active tokens，应确认几何边界信息在每个 token 上可局部识别。

### P1：physics loss 不能可靠选择场误差最好的 checkpoint

当前 checkpoint 按训练集总势能选择，没有 validation geometry；历史中 physics loss 最优 epoch 与 displacement error 最优 epoch 已不一致。变化几何后，不同实体面积和刚度会改变总能量尺度，直接对 batch 求均值会让不同几何贡献不均衡。应按实体面积/单元数或参考能量逐样本归一化，并用未见几何 validation 的位移、反力及能量残差共同选模。

### P2：当前评估样本有顺序偏差

`--max-records 10` 取 HDF5 顺序中的前 10 条，而不是固定随机或分层抽样。应明确评估 test geometry 全集，或保存随机抽样 ID。

## 建议的最小验证路线

1. 为 GRF 实验使用全新的 `geo_test/runs/...`，禁止复用现有 run。
2. 先做 sanity check：选 1 个 GRF 几何、100 条路径，验证模型能否恢复固定几何实验精度。
3. 再做 geometry-only：100 个几何共享同一批少量路径，测试几何表征是否有效。
4. 最后做 joint：例如 100 train geometries × 每几何 10 paths；另留 20 val + 20 test geometries，按 geometry_id 隔离。
5. 对比三种输入：仅 active coordinates；加 inner-boundary/SDF；加 SDF + normal。若第二种显著改善，瓶颈就是几何编码而非 Transolver 主干。
6. 分别报告：seen geometry/new path、new geometry/seen path、new geometry/new path。不要只给一个混合均值。

## 推荐首先修改的功能

- checkpoint 写入并核验 dataset fingerprint；
- 按 geometry_id 生成 train/val/test split；
- 一个 geometry 生成多条 trajectory；
- 增加 SDF、孔边界标记和法向特征；
- 几何归一化 physics objective 和 validation-based selection；
- 评估输出按 seen/unseen geometry/path 分组。

本文件只记录诊断；现有源码、数据、checkpoint 和历史结果均未修改。
