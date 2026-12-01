# Transolver-PINO

**用于增量 J2 弹塑性问题的物理信息神经算子。**

[English](README.md) · [论文](https://arxiv.org/abs/2608.15157) · [引用方式](#引用方式) · [开源副本整理说明](docs/RELEASE_NOTES.md) · [MIT 许可证](LICENSE)

## 论文

**[Plasolver: Physics-Informed Neural Operators for Elastoplasticity](https://arxiv.org/abs/2608.15157)**

Yizheng Wang、Mohammad Sadegh Eshaghi、Huadong Zhang、Xiaoying Zhuang、
Timon Rabczuk、Yinghua Liu。**arXiv:2608.15157**，2026。

## 项目简介

本项目将 Transolver / Physics-Attention、FNO 基线与增量弹塑性力学结合，
提供 FEM 参考数据生成、基于增量势能的训练，以及位移、应力、塑性应变和反力评估。

根目录对应**二维、小应变、平面应变、各向同性与随动混合硬化**问题。
实验子目录还包含几何泛化、材料变化、三维实现及 FEM/DEM 对比。

**仓库不附带预生成的大型 FEM 数据集和预训练权重。**
下面展示论文中的部分图片；可以按照快速开始中的命令自行生成数据并完成训练。

## 方法示意

### 基于物理的预训练

![Plasolver 预训练流程：逐点输入、神经算子预测、本构积分及增量势能最小化](docs/figures/pretraining.png)

将坐标、边界条件、材料参数和内部变量组织为逐点输入，通过神经算子预测位移，
再进行本构积分并计算增量势能损失。

<details>
<summary><strong>热启动精化流程</strong></summary>

![Plasolver 热启动流程：用神经算子预测初始化传统迭代求解器](docs/figures/warm_start.png)

将预训练模型的位移预测作为传统迭代求解器的初值，精化后的解用于更新下一增量的状态。

</details>

## 论文结果示例

### 几何与加载路径泛化

![不同孔洞几何和加载路径下，Plasolver 与 FEM 的反力历史及场分布对比](docs/figures/geometry_generalization.png)

图中对比不同几何与加载路径下的反力历史，以及两个加载步的位移模、von Mises 应力、
等效塑性应变和等效背应力。

<details>
<summary><strong>循环加载</strong></summary>

![循环位移路径、反力历史，以及 Plasolver 与 FEM 场分布对比](docs/figures/cyclic_loading.png)

两个循环加载算例展示位移路径、反力响应，以及与 FEM 参考解的场对比。

</details>

<details>
<summary><strong>空间变化的材料参数</strong></summary>

![空间材料参数分布，以及 Plasolver 与 FEM 预测结果对比](docs/figures/material_generalization.png)

算例同时改变几何、加载路径，以及弹性模量、泊松比和硬化参数的空间分布。

</details>

<details>
<summary><strong>卡通轮廓加载路径</strong></summary>

![以人物、水果和动物轮廓构造的位移路径，以及 FEM 与 Plasolver 反力响应](docs/figures/cartoon_loading.png)

以人物、水果和动物轮廓构造复杂双轴位移路径，并对比对应的 FEM 与 Plasolver 反力响应。

</details>

上述图片来自论文实验，不是下面单轮训练小算例的结果。
图片来源和导出方式见[图片说明](docs/figures/README.md)。

## 主要功能

- Transolver 在有效材料节点上计算，FNO 使用完整背景网格。
- 二维几何支持 GRF 随机孔洞、中心圆孔和四分之一圆孔。
- 支持位移控制、力控制，以及非比例加载、加载—卸载和循环加载路径。
- 提供增量势能训练、J2 本构状态更新及不同的边界条件构造方式。
- 提供 FEM 场对比、误差 CSV、可视化和加载步数离散化分析。
- 保留原实验目录及历史源码，便于追溯和继续研究。

## 目录结构

```text
.
├── generate_dataset.py          # 二维 FEM 轨迹和 HDF5 数据生成
├── train.py                     # 基于物理目标的训练入口
├── evaluate.py                  # FEM 对比、误差指标和绘图
├── evaluate_step_discretization.py
├── data.py                      # HDF5 数据和 FEM 场读取
├── geometry.py                  # 网格、几何和加载路径
├── mechanics.py                 # J2 混合硬化本构更新
├── physics.py                   # 可微增量力学计算
├── fem.py                       # FEM 参考求解器
├── model/                       # Transolver / FNO
├── geo_test/                    # 按完整几何划分训练集与测试集
├── numerical_results/           # 各类实验源码，见下表
├── delete/                      # 保留的历史实现
├── requirements.txt
├── requirements-optional.txt
├── THIRD_PARTY_NOTICES.md
├── docs/figures/                 # README 展示的论文图片
└── docs/RELEASE_NOTES.md
```

`numerical_results/` 中有大量实际源代码，因此开源版保留此目录；其中的数据、
权重、日志和生成结果已经排除。

## 安装环境

建议使用 **Python 3.11**。除非特别说明，所有命令均在本 README 所在目录执行。

```sh
python -m venv .venv
```

Windows PowerShell 激活虚拟环境：

```powershell
.\.venv\Scripts\Activate.ps1
```

Linux/macOS 激活虚拟环境：

```sh
source .venv/bin/activate
```

根据自己的 CPU/CUDA 环境安装合适的 PyTorch，然后安装核心依赖：

```sh
python -m pip install -r requirements.txt
```

核心依赖为 NumPy、SciPy、PyTorch、h5py、Matplotlib 和 einops。
`timm` 不是必需依赖；未安装时，模型会使用 PyTorch 自带的 `trunc_normal_`。
核心 FEM 求解使用 NumPy/SciPy。大规模训练适合使用 CUDA GPU，小算例可以指定 `--cpu`。

若要运行 DEM/VTK 工具，或从原始图像/PDF 重新提取卡通轮廓，可安装可选依赖：

```sh
python -m pip install -r requirements-optional.txt
```

可选依赖包含 meshio、PyVista、OpenCV 和 PyMuPDF。下面的快速开始不需要它们。

## 快速开始：CPU 小算例

以下命令均为单行，可以直接用于 PowerShell 或 Bash。算例使用 4 × 4 背景网格、
4 个加载增量、2 个几何以及每个几何 2 条路径，只用于检查流程能否正常运行，
不代表充分训练后的精度。

**1. 生成 4 条 FEM 轨迹。**

```sh
python generate_dataset.py --output data/smoke.h5 --nx 4 --ny 4 --steps 4 --geometries 2 --paths-per-geometry 2 --path-type cycling --workers 1
```

**2. 用小型 Transolver 训练 1 个 epoch。**

```sh
python train.py --data data/smoke.h5 --output-dir runs/smoke --model transolver --epochs 1 --batch-size 2 --hidden-dim 16 --layers 1 --heads 4 --slice-num 4 --mlp-ratio 1 --checkpoint-every 0 --cpu
```

**3. 评估一条轨迹并保存场对比图。**

```sh
python evaluate.py --data data/smoke.h5 --checkpoint runs/smoke/checkpoint_best.pt --output-dir runs/smoke/evaluation --field-steps 4 --max-records 1 --combined-load-path-count 0 --cpu
```

主要输出：

- `data/smoke.h5`：FEM 数据；`data/smoke_timing.json`：求解耗时和失败记录。
- `runs/smoke/checkpoint_best.pt`、`checkpoint_latest.pt`：模型权重。
- `runs/smoke/history.json`：训练历史。
- `runs/smoke/evaluation/`：逐轨迹、逐步和汇总误差 CSV，场对比图及最差样本记录。

这些生成文件均已被 `.gitignore` 排除。

在同一小网格上检查 FNO 基线：

```sh
python train.py --data data/smoke.h5 --output-dir runs/smoke_fno --model fno --epochs 1 --batch-size 2 --hidden-dim 16 --layers 1 --modes1 2 --modes2 2 --checkpoint-every 0 --cpu
```

## 扩大实验规模

下面是一个规模更大的二维示例，请按硬件资源调整参数：

```sh
python generate_dataset.py --output data/cycling.h5 --geometry-type grf --path-type cycling --loading-mode displacement --nx 32 --ny 32 --steps 40 --geometries 8 --paths-per-geometry 20 --workers 4
python train.py --data data/cycling.h5 --output-dir runs/cycling --model transolver --epochs 200 --batch-size 1 --checkpoint-every 50
python evaluate.py --data data/cycling.h5 --checkpoint runs/cycling/checkpoint_best.pt --output-dir runs/cycling/evaluation --field-steps 10 20 30 40 --max-records 10
```

评估时建议始终明确指定 `--data`、`--checkpoint` 和 `--output-dir`。
部分历史默认路径带有实验专用的分辨率目录，可能与本次训练输出不同。
数据生成器使用写入模式创建 HDF5 文件；需要保留旧数据时，请使用新的输出文件名。

| 参数 | 根目录实现中的含义 |
| --- | --- |
| `--path-type` | `nonproportional`、`loading_unloading` 或 `cycling` |
| `--geometry-type` | `grf`、`circle` 或 `quarter_circle` |
| `--loading-mode` | 数据生成支持 `displacement` / `force`；训练还支持 `auto` |
| `--model` | `transolver` / `fno` |
| `--optimizer-mode` | 默认 `stepwise`，也支持 `trajectory` |
| `--boundary-ansatz` | 默认 `distance`，也支持 `direct` / `tapered` |
| `--train-fraction` | 按轨迹划分的训练比例，默认 `0.8` |
| `--checkpoint-every` | 编号权重的保存间隔；设为 `0` 时只保留 latest/best |
| `--max-records` | 默认评估前 10 条记录；设为 `0` 评估全部记录 |

不显式指定规模时，数据生成默认使用 100 × 100 网格、40 个增量、1 个几何、
1,000 条路径；训练默认 5,000 个 epoch，并且每个 epoch 都保存一份编号权重。
设置合理的样本规模和保存间隔，可以控制磁盘占用。

续训上面的大算例：

```sh
python train.py --data data/cycling.h5 --output-dir runs/cycling --resume runs/cycling/checkpoint_latest.pt --epochs 400 --checkpoint-every 50
```

`--epochs` 是总目标轮数。若使用过自定义模型宽度、层数或训练选项，续训时应重复
传入相同的模型和训练配置。

## 训练目标、数据划分与评估范围

根目录 `train.py` 使用增量物理目标计算梯度，不使用 FEM 场作为监督训练目标。
不过，每个 epoch 结束后的测试误差统计**会读取 FEM 参考场**。
因此根目录主流程仍需要 `generate_dataset.py` 输出的完整 FEM 数据，不能直接
将不含参考场的文件用于这套训练流程。

`checkpoint_best.pt` 根据**训练物理目标**选择；当前根目录代码没有独立的验证集
物理损失选模环节。

默认训练集/测试集按轨迹随机划分，同一几何的不同加载路径可能同时进入两个集合。
如果要研究未见几何泛化，请使用至少包含两个几何的数据集和专用入口：

```sh
python geo_test/train_geometry_split.py --data data/cycling.h5 --output-dir runs/geometry_split --train-fraction 0.8 --epochs 200 --checkpoint-every 50
```

该入口按完整几何划分，保存 `geometry_split.json`，并关闭输出层的零初始化。
独立的 `evaluate.py` 按传入数据集的记录执行评估，**不会自动恢复训练时的划分**。
报告测试集指标时，应使用独立测试数据集或显式筛选对应记录。

## 加载步数离散化分析

将同一路径重新离散为不同步数，比较模型输出：

```sh
python evaluate_step_discretization.py --data data/smoke.h5 --checkpoint runs/smoke/checkpoint_best.pt --output-dir runs/smoke/step_discretization --step-counts 2 4 6 --reference-steps 4 --max-records 1 --no-plot --cpu
```

此处比较的是不同离散步数下的模型预测，不会为每种步数重新求解 FEM。
去掉 `--no-plot` 可生成可视化图。

## 实验子目录

| 目录 | 用途 |
| --- | --- |
| `numerical_results/path/` | 加载路径、网格/步数收敛、batch size 对比、计时和神经网络 FEM 热启动 |
| `numerical_results/geo/` | 几何实验、物理训练与数据训练对比、计时 |
| `numerical_results/material/` | 空间材料变化及场分析 |
| `numerical_results/material_return/` | 材料与返回映射的另一组实现 |
| `numerical_results/3D/` | 三维数据生成、物理训练、反力分析和 ParaView 导出 |
| `numerical_results/path_cartoon/` | 卡通轮廓加载路径及其小型模板资源 |
| `numerical_results/dem_plasolver/` | FEM、DEM 与神经算子对比 |
| `delete/`、`numerical_results/delete/` | 保留的历史实现 |

各实验应进入自身目录运行，以匹配局部模块导入和相对路径，例如：

```sh
cd numerical_results/geo
python generate_dataset.py --help
python train.py --help
```

不同目录的数据格式、模型特征与默认选项可能不同，不能直接混用。
部分实验支持 `physics` / `data` 两种训练模式，且默认可能是监督训练；
需要物理训练时，在该脚本支持的情况下显式传入 `--training-mode physics`。
三维目录另有 `generate_physics_dataset.py`，可以生成不含 FEM 解的物理输入数据。

仓库中的 `.python` 文件实际是 **Bash/Slurm 作业脚本**，应使用 `bash` 或 `sbatch`，
并按所在集群修改分区、GPU 和资源设置，不要使用 Python 解释器执行。

## 数据格式与数据获取

根目录数据生成器输出的 HDF5 主要包含：

| 分组 | 内容 |
| --- | --- |
| `material/` | 弹性常数、屈服应力、各向同性硬化和随动硬化参数 |
| `mesh/` | 坐标、连接关系、单元自由度、高斯积分矩阵和积分点坐标 |
| `geometries/<id>/` | 有效节点/单元掩码及孔洞参数 |
| `trajectories/<id>/` | 几何与路径元信息、加载序列、位移、应力、塑性应变、PEEQ、背应力和反力 |

生成失败信息保存在 HDF5 的 `failures_json` 属性以及旁边的计时 JSON 中。
进程执行结束不代表所有轨迹都求解成功，使用数据前应检查这两处记录。

大数据集、模型权重、网格文件、日志和完整实验结果未随开源版分发；卡通路径依赖的
4 个小型输入文件，以及 `docs/figures/` 中的 6 张论文图片仍然保留，
并在 `.gitignore` 中设置了例外。
仓库不附带可直接复现原实验指标的预训练权重或结果文件。

## 已完成的验证

在 Windows、Python 3.11.5 下使用了两套环境：

| 环境 | 实际版本 |
| --- | --- |
| 全新 CPU 虚拟环境，未安装 `timm` | PyTorch 2.5.1+cpu、NumPy 2.4.6、SciPy 1.17.1、h5py 3.16.0、Matplotlib 3.11.2、einops 0.8.2 |
| 已有 CPU/CUDA 环境 | PyTorch 2.5.1+cu124、NumPy 1.26.4、SciPy 1.16.3、h5py 3.11.0、Matplotlib 3.9.2、einops 0.8.0 |

290 个 Python 文件通过语法检查，121 个命令行入口通过 `--help` 检查，README
中的 5 条小算例命令在全新环境中运行成功。功能验证覆盖 CPU/CUDA 上的
Transolver 和 FNO 训练及评估、断点续训、按几何划分、六种加载组合、步数比较、
七个实验目录、小规模三维 FEM 和无标签训练，以及 FEM 热启动修正。
二维和三维的简单弹性解析解、本构更新及能量梯度一致性检查也已通过。

这些检查验证功能和基础数值一致性，不代表已经复现论文中的精度、速度或大规模
收敛结果。Linux/macOS、依赖版本下限及全部历史/可选流程没有穷尽验证。
临时测试脚本、环境、数据、模型权重和输出均位于源码目录外，不包含在开源包中。
具体结果及仅在开源副本中的修正见[整理说明](docs/RELEASE_NOTES.md)。

## 引用方式

使用本工作时，请引用 [Plasolver 论文](https://arxiv.org/abs/2608.15157)：

```bibtex
@misc{wang2026plasolver,
  title = {Plasolver: Physics-Informed Neural Operators for Elastoplasticity},
  author = {Yizheng Wang and Mohammad Sadegh Eshaghi and Huadong Zhang and
            Xiaoying Zhuang and Timon Rabczuk and Yinghua Liu},
  year = {2026},
  eprint = {2608.15157},
  archivePrefix = {arXiv},
  primaryClass = {physics.comp-ph},
  url = {https://arxiv.org/abs/2608.15157}
}
```

## 致谢与许可证

注意力架构基于 [Transolver](https://github.com/thuml/Transolver)，对应论文为
[Transolver: A Fast Transformer Solver for PDEs on General Geometries](https://arxiv.org/abs/2402.02366)。
使用该架构时请同时引用上游工作。

本项目贡献采用 [MIT License](LICENSE)。上游 Transolver 的版权及 MIT 声明保留在
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) 和
[licenses/Transolver-MIT.txt](licenses/Transolver-MIT.txt) 中。
