# 16/4 几何级训练—测试划分

## 为什么采用几何级划分

目标是检验未见几何上的泛化，因此以 `geometry_id` 为最小划分单位。对于 20 个几何：

- 16 个完整几何进入训练集，共 16 × 50 = 800 条轨迹；
- 4 个完整几何进入测试集，共 4 × 50 = 200 条轨迹；
- 同一几何的所有加载路径只能出现在一个集合中；
- train/test geometry overlap 必须为空。

若直接随机划分 1000 条 geometry-path 组合，20 个几何都会同时进入训练集和测试集，只能测试已见几何上的新路径，不能证明几何泛化。

## 修改内容

新增 `geo_test/train_geometry_split.py`：

1. 替换原来的 trajectory-level 随机切分为 geometry-level 随机切分；
2. 保留原来的 `--train-fraction` 参数，0.8 在 20 个几何时严格得到 16/4；
3. 强制关闭 Transolver zero-output 初始化；
4. 默认把 checkpoint、history 和其他训练结果写入 `geo_test/runs/`；
5. 训练结束或中断退出时写出 `geometry_split.json`，记录确切的 train/test geometry IDs 和 overlap；
6. 不增加 validation dataset；checkpoint 仍按训练 physics objective 保存，测试指标只用于报告。

新增 `geo_test/run_geometry_split.slurm`，作为超算提交模板。

根目录中的 `train.py`、生成数据、旧 checkpoint 和旧结果均未修改。
