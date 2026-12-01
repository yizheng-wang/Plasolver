# Plasolver

**Physics-informed neural operators for incremental J2 plasticity.**

[中文说明](README.zh-CN.md) · [Paper](https://arxiv.org/abs/2608.15157) · [Citation](#citation) · [Release notes](docs/RELEASE_NOTES.md) · [MIT license](LICENSE)

## Paper

**[Plasolver: Physics-Informed Neural Operators for Elastoplasticity](https://arxiv.org/abs/2608.15157)**

Yizheng Wang, Mohammad Sadegh Eshaghi, Huadong Zhang, Xiaoying Zhuang,
Timon Rabczuk, and Yinghua Liu. **arXiv:2608.15157**, 2026.

## Overview

This repository combines Transolver / Physics-Attention and an FNO baseline
with incremental elastoplastic mechanics. The main workflow generates FEM
reference trajectories, trains a neural operator with an incremental-potential
objective, and evaluates displacement, stress, plastic strain, and reactions.

The root-level implementation is a **2D small-strain, plane-strain** workflow
with mixed isotropic and kinematic hardening. Experiment directories also
contain geometry/material studies, 3D implementations, and FEM/DEM comparisons.

**Precomputed FEM datasets and trained checkpoints are not included.**
Selected figures from the paper are shown below. Start with the small example
to generate your own data and model outputs.

## Method overview

### Physics-informed pretraining

![Plasolver pretraining: point-wise inputs, neural-operator prediction, constitutive integration, and incremental-potential minimization](docs/figures/pretraining.png)

Coordinates, boundary conditions, material properties, and internal variables
form the point-wise inputs. The predicted displacement enters constitutive
integration and the incremental-potential objective.

<details>
<summary><strong>Warm-start refinement</strong></summary>

![Plasolver warm start: a neural-operator prediction initializes a classical iterative solver](docs/figures/warm_start.png)

The pretrained prediction provides an initial displacement for the classical
iterative solver. The refined solution updates the state for the next increment.

</details>

## Selected results from the paper

### Geometry and loading-path generalization

![Plasolver and FEM reaction histories and field comparisons for different hole geometries and loading paths](docs/figures/geometry_generalization.png)

Reaction histories and field comparisons for different geometries and loading
paths. The field rows show displacement magnitude, von Mises stress, equivalent
plastic strain, and equivalent back stress at two load steps.

<details>
<summary><strong>Cyclic loading</strong></summary>

![Cyclic displacement paths, reaction-force histories, and Plasolver versus FEM fields](docs/figures/cyclic_loading.png)

Two cyclic loading examples compare the prescribed paths, reaction forces,
and predicted fields with the FEM references.

</details>

<details>
<summary><strong>Spatially varying material properties</strong></summary>

![Spatial material-property distributions and Plasolver versus FEM predictions](docs/figures/material_generalization.png)

Examples combine different geometries and loading paths with spatial variations
in elastic modulus, Poisson ratio, and hardening parameters.

</details>

<details>
<summary><strong>Cartoon-shaped loading paths</strong></summary>

![Character, fruit, and animal outlines used as displacement paths, with FEM and Plasolver reaction-force responses](docs/figures/cartoon_loading.png)

Character, fruit, and animal outlines define complex biaxial displacement paths.
Each path is paired with the corresponding FEM and Plasolver force response.

</details>

These are paper figures, not outputs of the one-epoch quick start.
See [figure sources and rendering details](docs/figures/README.md).

## What is included

- Transolver on active material nodes and FNO on the structured background grid.
- GRF-shaped, central circular, and quarter-circular holes in the 2D workflow.
- Displacement- or force-controlled biaxial loading, with nonproportional,
  loading/unloading, and cyclic paths.
- Incremental potential training, constitutive updates, and boundary ansatzes.
- FEM reference generation, field-error evaluation, and loading-step studies.
- Original experiment scripts, including historical variants under `delete/`.

## Repository layout

```text
.
├── generate_dataset.py          # 2D FEM trajectories and HDF5 output
├── train.py                     # Physics-objective training
├── evaluate.py                  # FEM comparison, CSV metrics, and plots
├── evaluate_step_discretization.py
├── data.py                      # HDF5 inputs and FEM-field access
├── geometry.py                  # Background mesh, holes, and load paths
├── mechanics.py                 # J2 mixed-hardening constitutive updates
├── physics.py                   # Differentiable incremental mechanics
├── fem.py                       # FEM reference solver
├── model/                       # Transolver and FNO implementations
├── geo_test/                    # Strict geometry-level train/test split
├── numerical_results/           # Experiment SOURCE CODE; see table below
├── delete/                      # Historical source retained for reference
├── requirements.txt
├── requirements-optional.txt
├── THIRD_PARTY_NOTICES.md
├── docs/figures/                 # Selected paper figures for this README
└── docs/RELEASE_NOTES.md
```

Despite its name, `numerical_results/` contains substantial source code. It is
retained in this release; its large datasets and generated outputs are omitted.

## Installation

Python **3.11** is recommended for the environment tested here. Run all commands
from the directory containing this README unless a different directory is shown.

```sh
python -m venv .venv
```

Activate the environment on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Or on Linux/macOS:

```sh
source .venv/bin/activate
```

Install a PyTorch build appropriate for your CPU/CUDA environment, then install
the core dependencies:

```sh
python -m pip install -r requirements.txt
```

The core dependencies are NumPy, SciPy, PyTorch, h5py, Matplotlib, and einops.
`timm` is optional: the model code falls back to `torch.nn.init.trunc_normal_`
when it is absent. The core FEM solver uses NumPy/SciPy.

For DEM/VTK utilities or re-extracting cartoon contours from their source assets:

```sh
python -m pip install -r requirements-optional.txt
```

The optional file adds meshio, PyVista, OpenCV, and PyMuPDF. They are not needed
for the quick start. A CUDA GPU is useful for larger training runs; `--cpu`
selects CPU execution explicitly.

## Quick start: a small CPU example

These single-line commands work in both PowerShell and a POSIX shell. They use a
4 × 4 background mesh, four load increments, two geometries, and two paths per
geometry. This is a pipeline check, not an accuracy benchmark.

**1. Generate four FEM trajectories.**

```sh
python generate_dataset.py --output data/smoke.h5 --nx 4 --ny 4 --steps 4 --geometries 2 --paths-per-geometry 2 --path-type cycling --workers 1
```

**2. Train a small Transolver for one epoch.**

```sh
python train.py --data data/smoke.h5 --output-dir runs/smoke --model transolver --epochs 1 --batch-size 2 --hidden-dim 16 --layers 1 --heads 4 --slice-num 4 --mlp-ratio 1 --checkpoint-every 0 --cpu
```

**3. Evaluate one trajectory and save field comparisons.**

```sh
python evaluate.py --data data/smoke.h5 --checkpoint runs/smoke/checkpoint_best.pt --output-dir runs/smoke/evaluation --field-steps 4 --max-records 1 --combined-load-path-count 0 --cpu
```

The generated outputs include:

- `data/smoke.h5` and `data/smoke_timing.json`.
- `runs/smoke/checkpoint_best.pt`, `checkpoint_latest.pt`, and `history.json`.
- `runs/smoke/evaluation/trajectory_metrics.csv`, `step_metrics.csv`,
  `summary_metrics.csv`, field comparison plots, and `worst_case.json`.

All generated files above are covered by `.gitignore`.

To check the FNO baseline on the same tiny mesh:

```sh
python train.py --data data/smoke.h5 --output-dir runs/smoke_fno --model fno --epochs 1 --batch-size 2 --hidden-dim 16 --layers 1 --modes1 2 --modes2 2 --checkpoint-every 0 --cpu
```

## Larger experiments

The following example uses a larger 2D dataset; adjust its size to your hardware.

```sh
python generate_dataset.py --output data/cycling.h5 --geometry-type grf --path-type cycling --loading-mode displacement --nx 32 --ny 32 --steps 40 --geometries 8 --paths-per-geometry 20 --workers 4
python train.py --data data/cycling.h5 --output-dir runs/cycling --model transolver --epochs 200 --batch-size 1 --checkpoint-every 50
python evaluate.py --data data/cycling.h5 --checkpoint runs/cycling/checkpoint_best.pt --output-dir runs/cycling/evaluation --field-steps 10 20 30 40 --max-records 10
```

Always pass `--data`, `--checkpoint`, and `--output-dir` explicitly for evaluation:
some historical defaults refer to experiment-specific resolution directories.
The generator opens its output in write mode, so choose a new filename when
preserving an existing dataset.

| Setting | Root-level behavior |
| --- | --- |
| `--path-type` | `nonproportional`, `loading_unloading`, or `cycling` |
| `--geometry-type` | `grf`, `circle`, or `quarter_circle` |
| `--loading-mode` | Dataset generation: `displacement` or `force`; training also supports `auto` |
| `--model` | `transolver` or `fno` |
| `--optimizer-mode` | `stepwise` (default) or `trajectory` |
| `--boundary-ansatz` | `distance` (default), `direct`, or `tapered` |
| `--train-fraction` | Trajectory-level training fraction; default `0.8` |
| `--checkpoint-every` | Numbered checkpoint interval; `0` retains only latest/best checkpoints |
| `--max-records` | Evaluation defaults to the first 10 records; `0` evaluates all records |

Without size arguments, generation defaults to a 100 × 100 mesh, 40 increments,
one geometry, and 1,000 paths. Training defaults to 5,000 epochs and writes a
numbered checkpoint every epoch. Use explicit sizes and checkpoint intervals to
control disk usage.

Resume the larger example with a higher total epoch target:

```sh
python train.py --data data/cycling.h5 --output-dir runs/cycling --resume runs/cycling/checkpoint_latest.pt --epochs 400 --checkpoint-every 50
```

When resuming a custom architecture, repeat the original model dimensions and
training options. `--epochs` is the total target, not the number of extra epochs.

## Training and evaluation semantics

In the root `train.py`, gradients are computed from the incremental physics
objective. FEM displacement/stress fields are not supervised training targets.
However, the training loop **does read FEM fields for held-out error logging**
after each epoch. The root workflow therefore expects the FEM fields generated
by `generate_dataset.py`, even though its optimization loss is physics based.

`checkpoint_best.pt` is selected by the **training physics objective**. There is
no separate validation-physics selection loop in this root implementation.

The default split shuffles trajectories, so different paths from the same
geometry may appear in both sets. To study unseen geometries, use the strict
geometry-level wrapper with a dataset containing at least two geometries:

```sh
python geo_test/train_geometry_split.py --data data/cycling.h5 --output-dir runs/geometry_split --train-fraction 0.8 --epochs 200 --checkpoint-every 50
```

This wrapper saves `geometry_split.json` and disables zero initialization of the
output layer. Standalone `evaluate.py` reads the requested dataset records;
it does **not** automatically recover or apply the training/test partition.
Use a separate test dataset or filter records explicitly for held-out reporting.

## Load-step discretization

Compare predictions for the same path resampled to different step counts:

```sh
python evaluate_step_discretization.py --data data/smoke.h5 --checkpoint runs/smoke/checkpoint_best.pt --output-dir runs/smoke/step_discretization --step-counts 2 4 6 --reference-steps 4 --max-records 1 --no-plot --cpu
```

This compares model predictions across discretizations; it does not regenerate
a new FEM reference solution for each step count. Omit `--no-plot` for figures.

## Experiment directories

| Directory | Purpose |
| --- | --- |
| `numerical_results/path/` | Loading-path studies, mesh/step convergence, batch-size comparisons, timing, and neural FEM warm starts |
| `numerical_results/geo/` | Geometry studies, physics/data training comparisons, and timing |
| `numerical_results/material/` | Spatial material variations and associated field analyses |
| `numerical_results/material_return/` | Alternate material/return-mapping experiments |
| `numerical_results/3D/` | 3D generation, physics training, reaction evaluation, and ParaView export |
| `numerical_results/path_cartoon/` | Silhouette-shaped loading paths and their small input templates |
| `numerical_results/dem_plasolver/` | FEM, DEM, and neural-operator comparisons |
| `delete/`, `numerical_results/delete/` | Historical implementations retained for reference |

Run each experiment from its own directory so its local modules and relative
paths resolve consistently. For example:

```sh
cd numerical_results/geo
python generate_dataset.py --help
python train.py --help
```

These directories are research variants, not interchangeable configurations of
the root workflow. Their data schemas, model features, and defaults may differ.
Where supported, choose `--training-mode physics` explicitly for physics-only
optimization; some variants default to supervised `data` mode. The 3D directory
also provides `generate_physics_dataset.py` for inputs without FEM solutions.

Files ending in `.python` in this repository are **Bash/Slurm job scripts**.
Run them with `bash` or submit with `sbatch`, and adapt the partition/GPU settings
to your cluster. They are not Python source files.

## Data format and availability

The root generator writes HDF5 with the following groups:

| Group | Contents |
| --- | --- |
| `material/` | Elastic constants, yield stress, isotropic and kinematic hardening parameters |
| `mesh/` | Coordinates, connectivity, element DOFs, quadrature matrices, and Gauss-point coordinates |
| `geometries/<id>/` | Active node/element masks and hole parameters |
| `trajectories/<id>/` | Geometry/path metadata, load schedule, FEM displacement, stress, plastic strain, PEEQ, back stress, and reaction histories |

The generator stores failures in the HDF5 `failures_json` attribute and in the
adjacent timing JSON. Check these before treating generation as complete: a
completed process can still contain failed trajectories.

Large HDF5 datasets, model weights, meshes, logs, and full result archives have
been excluded from this source release. Four small cartoon input assets and
six paper figures under `docs/figures/` are retained and explicitly allowed by
`.gitignore`. Trained weights and the underlying numerical result files are
not bundled.

## Verification

Validated on Windows with Python 3.11.5 in two environments:

| Environment | Versions |
| --- | --- |
| Fresh CPU virtual environment, without `timm` | PyTorch 2.5.1+cpu, NumPy 2.4.6, SciPy 1.17.1, h5py 3.16.0, Matplotlib 3.11.2, einops 0.8.2 |
| Existing CPU/CUDA environment | PyTorch 2.5.1+cu124, NumPy 1.26.4, SciPy 1.16.3, h5py 3.11.0, Matplotlib 3.9.2, einops 0.8.0 |

All 290 Python files pass syntax checks, and 121 CLI entry points pass `--help`.
The README's five small-example commands run in the fresh environment.
Functional checks cover CPU/CUDA Transolver and FNO training/evaluation,
resume, geometry splitting, six loading combinations, load-step comparisons,
seven experiment directories, small 3D FEM and label-free training, and FEM
warm-start refinement. Analytic elastic patch checks and constitutive/gradient
consistency checks pass in 2D and 3D.

These are functionality and basic numerical-consistency checks; they do not
establish the paper's accuracy, performance, or convergence on large problems.
Linux/macOS, dependency lower bounds, and every historical/optional workflow
were not exhaustively tested. Temporary test scripts, environments, data,
weights, and outputs are outside the source folders and are not included in
this release. See
[release notes](docs/RELEASE_NOTES.md) for measured results and copy-only fixes.

## Citation

If you use this work, please cite the
[Plasolver paper](https://arxiv.org/abs/2608.15157):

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

## Acknowledgments and license

The attention architecture is based on
[Transolver](https://github.com/thuml/Transolver), introduced in
[Transolver: A Fast Transformer Solver for PDEs on General Geometries](https://arxiv.org/abs/2402.02366).
Please credit the upstream work when using that architecture.

This project's contributions are released under the [MIT License](LICENSE).
The upstream Transolver copyright and MIT notice are retained in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) and
[licenses/Transolver-MIT.txt](licenses/Transolver-MIT.txt).
