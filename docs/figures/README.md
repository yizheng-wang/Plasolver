# Paper figures / 论文配图

These six figures come from the project's local manuscript assets for
[Plasolver: Physics-Informed Neural Operators for Elastoplasticity](https://arxiv.org/abs/2608.15157),
by Yizheng Wang, Mohammad Sadegh Eshaghi, Huadong Zhang, Xiaoying Zhuang,
Timon Rabczuk, and Yinghua Liu (2026).

They were rendered from the single-page figure PDFs in the local arXiv
submission folder. Figure content, axes, curves, and numerical annotations
were preserved. Each PNG is 2,400 pixels wide and retains the original aspect
ratio. Together they occupy 4,899,590 bytes (approximately 4.67 MiB).

这些图片由本项目 arXiv 稿件中的单页 PDF 原图导出，保留原始内容、坐标轴、曲线和
数值标注；统一宽度为 2,400 像素，保持原始宽高比。它们用于说明论文方法和实验结果，
不代表 README 中单轮训练小算例的输出。

| Image / 图片 | Source figure PDF / 原图文件 | Content / 内容 |
| --- | --- | --- |
| [pretraining.png](pretraining.png) | `Plasolver_pretrain.pdf` | Physics-informed pretraining / 物理预训练流程 |
| [warm_start.png](warm_start.png) | `Plasolver_warmstart.pdf` | Neural prediction and iterative refinement / 热启动精化流程 |
| [cyclic_loading.png](cyclic_loading.png) | `PlasPINO_cycling.pdf` | Cyclic paths, reactions, and fields / 循环加载、反力和场对比 |
| [geometry_generalization.png](geometry_generalization.png) | `geo_plasolver.pdf` | Geometry and loading-path generalization / 几何与路径泛化 |
| [material_generalization.png](material_generalization.png) | `material_plasolver.pdf` | Spatial material variations / 空间变化材料参数 |
| [cartoon_loading.png](cartoon_loading.png) | `PlasPINO_cartoon.pdf` | Silhouette loading paths and reaction forces / 轮廓加载路径和反力 |

The rendering command uses Poppler:

```sh
pdftoppm -f 1 -singlefile -scale-to-x 2400 -scale-to-y -1 -png INPUT.pdf OUTPUT_STEM
```

The full manuscript is available through the paper's
[arXiv record](https://arxiv.org/abs/2608.15157). The large original PDFs are
not duplicated here.
