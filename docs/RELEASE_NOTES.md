# Source release preparation

Prepared on 2026-12-01. This is a separate publication copy of the local
`transolver_pino` research folder. The original folder was not edited.

## Contents

The original contained 40,275 files totaling 516,240,302,053 bytes
(approximately 480.79 GiB). The initial source copy retained 325 files,
including 290 Python source files, before adding the release documentation.

Retained contents include all research Python files outside editor/tooling
directories, Bash/Slurm launch scripts, existing research notes, historical
implementations, and four input assets in `numerical_results/path_cartoon/`:

- `cartoon_path_templates.npz`
- `cartoon_generated_templates_v2.npz`
- `cartoon_silhouette_sheet_v2.png`
- `Graph_abstract_XDEM.pdf`

These assets total approximately 2.90 MiB and are used by the cartoon path
generator and contour-extraction scripts. They are explicitly allowed by the
repository's ignore rules.

Excluded from the publication copy:

- All 54 large HDF5 files and 25,499 PyTorch checkpoint files.
- Generated FEM/VTK meshes, result arrays, metrics, timing reports, and logs.
- Generated plots and PDFs, apart from the required input assets above and
  the selected documentation figures described below.
- Python bytecode, editor settings, `.cursor` tool packages, and nested `.git`
  history. The source files inside the nested research repository are retained.

Four Python plotting scripts originally located inside `runs/` are kept in
their original locations. `.gitignore` permits these source files while
excluding the training outputs around them. No complete experiment directory
was removed solely because its name suggested generated results.

## Changes made only in the publication copy

- Added English and Chinese READMEs, core/optional dependency lists,
  `.gitignore`, `.gitattributes`, the MIT license, and upstream Transolver notices.
- Added `einops` to the core dependency list; it is imported by the model code
  but was absent from the older dependency file outside the source folder.
- Fixed an incompatible keyword argument in four copies of
  `evaluate_step_discretization.py`: the root copy and the copies under
  `numerical_results/material/`, `material_return/`, and `path_cartoon/`.
  They called `model_from_config(..., state_dict=...)`, while their local
  `evaluate.py` accepts only the configuration. The extra argument was removed;
  the following `load_state_dict(...)` call continues to load the checkpoint.
- Fixed NumPy 2.4 compatibility in all 12 copies of `evaluate.py`. The old
  `getattr(np, "trapezoid", np.trapz)` evaluates its fallback argument even when
  `trapezoid` exists, but NumPy 2.4 removed `trapz`. The replacement selects the
  available function lazily and retains compatibility with NumPy 1.26.
- Fixed direct-script imports in `delete/train_dem.py` and
  `numerical_results/delete/path/error_evolution_plots_50/plot_error_evolution.py`
  by resolving their existing source modules relative to the script location.
- Fixed `numerical_results/3D/evaluate.py` passing H8 vertices with three
  coordinates into a 2D polygon plot. Field and worst-case plots now show an
  XY section through the active element layer nearest mid-depth. Nodal fields
  interpolate between its lower/upper faces; element fields use quadrature
  averages. The field figure and metadata identify the section, while reported
  errors still use the full 3D fields. Evaluation also reads the checkpoint's
  `depth`, so non-default depths use the correct boundary and feature scales.
- In total, 18 copied Python files differ from the original folder: four
  step-discretization evaluators, 12 field evaluators (including the 3D fixes),
  and two historical entry points. The remaining 307 copied source/resource
  files retain their original contents, verified by SHA-256.

The MIT copyright holder is written as `Transolver-PINO contributors`, without
guessing an individual author or institution. The upstream Transolver notice
retains `Copyright (c) 2024 THUML @ Tsinghua University`.

## Paper figures and reference

The README now links to the associated paper,
[Plasolver: Physics-Informed Neural Operators for Elastoplasticity](https://arxiv.org/abs/2608.15157)
(arXiv:2608.15157), and includes a BibTeX entry with the verified author order.

Six PNGs were rendered from the project's local arXiv figure PDFs and added
under `docs/figures/`: pretraining, warm start, cyclic loading, geometry
generalization, material generalization, and cartoon loading paths. They are
2,400 pixels wide, keep the original aspect ratios, and total approximately
4.67 MiB. See [figure provenance](figures/README.md) for the source filenames.

Both READMEs display these figures with descriptions. The ignore rules allow
these documentation assets while continuing to exclude generated experiment
outputs. This documentation update did not change any Python source file.

## Verification scope

Checks were run against a disposable copy of the publication directory.
Test scripts, datasets, environments, checkpoints, and generated outputs were
stored outside both source folders. No new test
suite or generated test output is included in the release. Existing research
directories such as `geo_test/` remain part of the source distribution.

Two Windows environments used Python 3.11.5:

| Dependency | Fresh CPU virtual environment | Existing CPU/CUDA environment |
| --- | --- | --- |
| PyTorch | 2.5.1+cpu | 2.5.1+cu124 |
| NumPy | 2.4.6 | 1.26.4 |
| SciPy | 1.17.1 | 1.16.3 |
| h5py | 3.16.0 | 3.11.0 |
| Matplotlib | 3.11.2 | 3.9.2 |
| einops | 0.8.2 | 0.8.0 |

The fresh environment was created without access to system site-packages.
After installing the CPU PyTorch build and `requirements.txt`, `pip check`
reported no broken requirements. It did not have `timm` installed.

| Check | Result |
| --- | --- |
| Python syntax | All 290 copied Python files parse successfully |
| CLI imports | All 121 discovered argparse entry points pass `--help`, including the two repaired historical scripts |
| README quick start | All five small-example commands pass in the fresh environment: generation, Transolver training, evaluation with figures, FNO training, and step comparison |
| CPU/CUDA | Both Transolver and FNO complete training and evaluation on CPU and CUDA; FNO uses 2 × 2 Fourier modes on the tiny grid |
| Loading combinations | Displacement/force control crossed with cycling/nonproportional/loading-unloading paths: generation, training, and evaluation pass for all six cases on 6 × 6 meshes |
| Geometry and workers | GRF, circular, and quarter-circular holes exercised; two-worker dataset generation passes on Windows |
| Resume and optimizer | Resume advances the history from epoch 1 to epoch 2; both stepwise and trajectory optimizer modes run |
| Geometry split | Training/test geometry sets are disjoint, with two trajectories in each set |
| Experiment directories | Small generate/train/evaluate runs pass in `path`, `geo`, `material`, `material_return`, `3D`, `path_cartoon`, and `dem_plasolver` |
| Step discretization | 2/4/6-step comparisons pass in the root and all three repaired experiment copies; root plot generation also passes |
| 3D | H8 FEM generation with the direct linear solver, training, and evaluation pass for depths 4 and 3; field plots render correctly; label-free generation and physics training pass |
| Elastic patch solutions | Homogeneous elastic displacement/stress/reaction match analytic solutions; relative displacement error is 3.89e-8 in 2D and 4.61e-8 in 3D |
| Constitutive mechanics | 160 updates in each dimension pass NumPy/Torch agreement, yield consistency, nondecreasing PEEQ, plastic incompressibility, and potential-gradient/stress checks; three boundary ansatzes enforce prescribed values |
| Warm-start refinement | One four-step case converges without fallback; refined displacement relative L2 is 1.76e-7 against the stored FEM fields |
| Output integrity | 16 datasets contain 54 successful FEM trajectories and 4 label-free inputs; all 44 checkpoints have finite model tensors; available metrics in 69 CSV files are finite |
| Source preservation | All 40,275 original file sizes/modification timestamps unchanged; SHA-256 comparisons identify only the 18 documented copied-source edits |
| Copy differences | All other copied source/resource files match their originals |
| Git ignore rules | All 342 release files, including the 6 paper PNGs, are trackable; generated/private output paths remain ignored |
| Documentation | Local Markdown links resolve and code fences are balanced |

An additional 100-epoch optimization check used the tiny 6 × 6 nonproportional
dataset (three training trajectories and one held-out trajectory). Its best
training physics objective decreased from 0.0218257 to 0.0204663. The logged
step-displacement relative error decreased from 0.210686 to 0.202386. This is
an optimization sanity check, not a paper benchmark or a test-set accuracy
claim: the training logger evaluates its configured records, and those values
must not be presented as an independently held-out performance result.

The label-free 3D run intentionally records `NaN` for eight unavailable FEM
error mean/std entries in `history.json`; there are no reference fields for
these comparisons. Its physics loss, gradients, and model parameters are
finite. This was distinguished from numerical failures in the output audit.

The checks establish functionality and basic numerical consistency. They do
not reproduce the paper's accuracy or speedups, prove convergence, or validate
large production meshes. The warm-start example checks convergence only; its
tiny, one-epoch model does not demonstrate an acceleration benefit. Linux/macOS,
minimum supported dependency versions, every historical/optional workflow,
full DEM benchmarks, and all 3D solver/model variants were not tested.

The obsolete `TRANSOLVER_PINO.md` in the original parent directory was not
used as the release README: its old dataset flags and validation-selection
description do not match the current root implementation.

## Publishing this directory

Use this directory as the repository root. The ignore file excludes generated
datasets, checkpoints, and plots. The selected paper figures, small input assets,
and scripts under `runs/` remain eligible for tracking.

For a new, empty GitHub repository, run the following from this directory.
Replace the remote URL with your own before running the final two commands.

```sh
git init
git add .
git status --short
git commit -m "Initial source release"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/YOUR_REPOSITORY.git
git push -u origin main
```

Repository creation and remote upload are separate steps; preparing this copy
does not publish anything to GitHub.
