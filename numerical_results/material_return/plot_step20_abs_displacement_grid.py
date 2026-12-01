"""Plot a 7x10 material + displacement comparison grid at a load step.

Rows (top to bottom):
  E | nu | H_iso | H_kin | Reference | Plasolver | Abs. Error

Columns are geometries (default 10).
Material-field styling follows ``plot_material_fields_1x4.py``.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np
import torch
from matplotlib.colors import Normalize

from data import TrajectoryStore
from evaluate import model_from_config, predict
from mechanics import Material
from physics import IncrementalPlasticity

NATURE_FIELD_CMAP = "viridis"
NATURE_ERROR_CMAP = "magma"
MATERIAL_FIELD_SPECS = (
    ("young", r"$E$", "viridis"),
    ("poisson", r"$\nu$", "cividis"),
    ("isotropic_hardening", r"$H_{\mathrm{iso}}$", "plasma"),
    ("kinematic_hardening", r"$H_{\mathrm{kin}}$", "inferno"),
)
DISPLACEMENT_ROW_LABELS = ("Reference", "Plasolver", "Abs. Error")
N_MATERIAL_ROWS = len(MATERIAL_FIELD_SPECS)
N_DISPLACEMENT_ROWS = len(DISPLACEMENT_ROW_LABELS)
ROWS_PER_BLOCK = N_MATERIAL_ROWS + N_DISPLACEMENT_ROWS


def apply_publication_style():
    matplotlib.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "font.size": 12,
            "axes.titlesize": 13,
            "axes.labelsize": 13,
            "axes.linewidth": 0.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.labelsize": 11,
            "ytick.labelsize": 11,
            "savefig.dpi": 150,
            "savefig.facecolor": "white",
        }
    )


def save_figure(figure, path, dpi=150):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    stem = path.with_suffix("")
    figure.savefig(f"{stem}.png", dpi=dpi, bbox_inches="tight", facecolor="white")
    figure.savefig(f"{stem}.pdf", bbox_inches="tight", facecolor="white")
    print("saved {}".format(stem.with_suffix(".png")))


def style_field_axis(axis):
    axis.set_aspect("equal")
    axis.set_xticks([])
    axis.set_yticks([])
    for spine in axis.spines.values():
        spine.set_visible(False)


def element_grid(coordinates):
    xs = np.unique(coordinates[:, 0])
    ys = np.unique(coordinates[:, 1])
    return ys, xs, len(ys) - 1, len(xs) - 1


def material_field_grid(field, element_mask, ny, nx):
    values = np.asarray(field, dtype=np.float64).mean(axis=1).reshape(ny, nx)
    mask = ~np.asarray(element_mask, dtype=bool).reshape(ny, nx)
    return np.ma.array(values, mask=mask)


def plot_material_field(axis, x_edges, y_edges, grid, value_range, cmap):
    image = axis.pcolormesh(
        x_edges,
        y_edges,
        grid,
        cmap=cmap,
        shading="flat",
        norm=Normalize(vmin=value_range[0], vmax=value_range[1]),
    )
    axis.set_xlim(float(x_edges[0]), float(x_edges[-1]))
    axis.set_ylim(float(y_edges[0]), float(y_edges[-1]))
    style_field_axis(axis)
    return image


def plot_nodal_field(
    axis,
    coordinates,
    connectivity,
    element_mask,
    values,
    value_range,
    cmap=NATURE_FIELD_CMAP,
):
    active = connectivity[element_mask]
    if active.shape[1] == 3:
        triangles = active
    else:
        triangles = np.concatenate(
            (active[:, [0, 1, 2]], active[:, [0, 2, 3]]),
            axis=0,
        )
    triangulation = mtri.Triangulation(coordinates[:, 0], coordinates[:, 1], triangles)
    image = axis.tripcolor(
        triangulation,
        values,
        shading="gouraud",
        cmap=cmap,
        vmin=value_range[0],
        vmax=value_range[1],
    )
    style_field_axis(axis)
    return image


def abs_displacement(field):
    return np.linalg.norm(np.asarray(field), axis=-1)


def positive_range(*fields):
    maximum = max(float(np.max(field)) for field in fields)
    return 0.0, max(maximum, 1e-12)


def finite_range(*fields):
    values = []
    for field in fields:
        data = np.ma.compressed(np.ma.asarray(field))
        if data.size:
            values.append(data)
    if not values:
        return 0.0, 1.0
    stacked = np.concatenate(values)
    return float(stacked.min()), float(max(stacked.max(), stacked.min() + 1e-12))


def select_records(store, n_columns=10):
    """One trajectory per column: prefer distinct geometries in order."""
    chosen = []
    seen = set()
    for record in store.records:
        if record.geometry_id in seen:
            continue
        chosen.append(record)
        seen.add(record.geometry_id)
        if len(chosen) >= n_columns:
            break
    if len(chosen) < n_columns:
        raise ValueError(
            "Need at least {} distinct geometries, found {}.".format(
                n_columns, len(chosen)
            )
        )
    return chosen


def load_model_bundle(checkpoint_path, store, device):
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model = model_from_config(checkpoint["model_config"]).to(device)
    model.load_state_dict(checkpoint["model_state"])
    material = Material(**checkpoint["material"])
    physics = IncrementalPlasticity(
        store.mesh,
        material,
        checkpoint.get("length", 4.0),
        checkpoint.get("height", 4.0),
    ).to(device)
    return {
        "model": model,
        "physics": physics,
        "displacement_mode": checkpoint.get("displacement_mode") or "incremental",
        "boundary_ansatz": checkpoint.get("boundary_ansatz", "direct"),
        "loading_mode": checkpoint.get(
            "loading_mode", getattr(store, "loading_mode", "displacement")
        ),
    }


def collect_step_fields(store, records, bundle, device, step):
    coordinates = store.mesh["coordinates"]
    connectivity = store.mesh["connectivity"]
    ys, xs, ny, nx = element_grid(coordinates)
    x_edges = np.linspace(float(xs.min()), float(xs.max()), nx + 1)
    y_edges = np.linspace(float(ys.min()), float(ys.max()), ny + 1)

    panels = []
    for index, record in enumerate(records, start=1):
        batch = store.physics_batch([record], device)
        prediction = predict(
            bundle["model"],
            bundle["physics"],
            batch,
            bundle["displacement_mode"],
            bundle["boundary_ansatz"],
            bundle["loading_mode"],
        )
        fem = store.fem_fields(record)
        schedule_len = len(fem.get("load_schedule", fem.get("displacement_schedule")))
        if step <= 0 or step >= schedule_len:
            raise ValueError(
                "Step {} out of range for {} (len={}).".format(
                    step, record.trajectory_id, schedule_len
                )
            )
        geometry = store.geometry(record.geometry_id)
        node_mask = geometry["node_mask"]
        element_mask = geometry["element_mask"]
        material = geometry["material"]

        material_grids = {}
        material_ranges = {}
        for key, _label, _cmap in MATERIAL_FIELD_SPECS:
            grid = material_field_grid(material[key], element_mask, ny, nx)
            material_grids[key] = grid
            material_ranges[key] = finite_range(grid)

        reference = abs_displacement(fem["displacement"][step])
        predicted = abs_displacement(prediction["displacement"][step])
        abs_error = np.abs(predicted - reference)
        value_range = positive_range(reference[node_mask], predicted[node_mask])
        error_range = positive_range(abs_error[node_mask])
        panels.append(
            {
                "record": record,
                "coordinates": coordinates,
                "connectivity": connectivity,
                "element_mask": element_mask,
                "node_mask": node_mask,
                "x_edges": x_edges,
                "y_edges": y_edges,
                "material_grids": material_grids,
                "material_ranges": material_ranges,
                "reference": reference,
                "predicted": predicted,
                "abs_error": abs_error,
                "value_range": value_range,
                "error_range": error_range,
            }
        )
        print("[{}/{}] {}".format(index, len(records), record.trajectory_id), flush=True)
    return panels


def shared_material_ranges(panels):
    ranges = {}
    for key, _label, _cmap in MATERIAL_FIELD_SPECS:
        ranges[key] = finite_range(
            *(panel["material_grids"][key] for panel in panels)
        )
    return ranges


def shared_displacement_ranges(panels):
    value_range = positive_range(
        *(
            field[panel["node_mask"]]
            for panel in panels
            for field in (panel["reference"], panel["predicted"])
        )
    )
    error_range = positive_range(
        *(panel["abs_error"][panel["node_mask"]] for panel in panels)
    )
    return value_range, error_range


def plot_grid(panels, n_columns, step, output_path):
    n_rows = ROWS_PER_BLOCK
    if len(panels) != n_columns:
        raise ValueError(
            "Expected {} panels for a {}x{} grid, got {}.".format(
                n_columns, n_rows, n_columns, len(panels)
            )
        )

    material_ranges = shared_material_ranges(panels)
    value_range, error_range = shared_displacement_ranges(panels)

    figure_width = 1.45 * n_columns + 1.55
    figure_height = 1.25 * n_rows + 0.5
    figure, axes = plt.subplots(
        n_rows,
        n_columns,
        figsize=(figure_width, figure_height),
        squeeze=False,
        constrained_layout=True,
    )
    figure.set_constrained_layout_pads(w_pad=0.01, h_pad=0.01, wspace=0.015, hspace=0.02)

    material_images = [None] * N_MATERIAL_ROWS
    field_image = None
    error_image = None

    for column, panel in enumerate(panels):
        for row, (key, _label, cmap) in enumerate(MATERIAL_FIELD_SPECS):
            material_images[row] = plot_material_field(
                axes[row, column],
                panel["x_edges"],
                panel["y_edges"],
                panel["material_grids"][key],
                material_ranges[key],
                cmap,
            )
        plot_nodal_field(
            axes[N_MATERIAL_ROWS, column],
            panel["coordinates"],
            panel["connectivity"],
            panel["element_mask"],
            panel["reference"],
            value_range,
        )
        field_image = plot_nodal_field(
            axes[N_MATERIAL_ROWS + 1, column],
            panel["coordinates"],
            panel["connectivity"],
            panel["element_mask"],
            panel["predicted"],
            value_range,
        )
        error_image = plot_nodal_field(
            axes[N_MATERIAL_ROWS + 2, column],
            panel["coordinates"],
            panel["connectivity"],
            panel["element_mask"],
            panel["abs_error"],
            error_range,
            cmap=NATURE_ERROR_CMAP,
        )
    for row, image in enumerate(material_images):
        colorbar = figure.colorbar(
            image,
            ax=axes[row, -1],
            fraction=0.14,
            pad=0.05,
            shrink=0.92,
        )
        colorbar.outline.set_linewidth(0.5)
        colorbar.ax.tick_params(labelsize=12, length=3.5, width=0.7, pad=2.5)

    field_colorbar = figure.colorbar(
        field_image,
        ax=axes[N_MATERIAL_ROWS : N_MATERIAL_ROWS + 2, -1].tolist(),
        fraction=0.14,
        pad=0.05,
        shrink=0.92,
    )
    field_colorbar.outline.set_linewidth(0.5)
    field_colorbar.ax.tick_params(labelsize=14, length=3.5, width=0.7, pad=2.5)

    error_colorbar = figure.colorbar(
        error_image,
        ax=axes[N_MATERIAL_ROWS + 2, -1],
        fraction=0.14,
        pad=0.05,
        shrink=0.92,
    )
    error_colorbar.outline.set_linewidth(0.5)
    error_colorbar.ax.tick_params(labelsize=14, length=3.5, width=0.7, pad=2.5)

    save_figure(figure, output_path)
    plt.close(figure)


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Save a 7x10 grid: 4 material fields + Reference/Plasolver/Abs.Error "
            "absolute displacement at a fixed load step."
        )
    )
    parser.add_argument(
        "--data",
        default=str(Path("data") / "100" / "displacement_cycling_plasticity.h5"),
    )
    parser.add_argument(
        "--checkpoint",
        default=str(
            Path("runs")
            / "transolver_pino_material_nodes"
            / "100"
            / "displacement_cycling_plasticity"
            / "checkpoint_latest.pt"
        ),
    )
    parser.add_argument(
        "--output",
        default=str(
            Path("figures")
            / "displacement_cycling_plasticity"
            / "step20_abs_displacement_grid"
            / "step20_material_abs_displacement_7x10.png"
        ),
    )
    parser.add_argument("--step", type=int, default=20)
    parser.add_argument("--n-columns", type=int, default=10)
    parser.add_argument("--cpu", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    apply_publication_style()
    device = torch.device(
        "cpu" if args.cpu or not torch.cuda.is_available() else "cuda"
    )
    store = TrajectoryStore(args.data)
    records = select_records(store, n_columns=args.n_columns)
    bundle = load_model_bundle(args.checkpoint, store, device)
    panels = collect_step_fields(store, records, bundle, device, args.step)
    plot_grid(panels, args.n_columns, args.step, args.output)
    print(
        "Plotted {}x{} material+displacement grid at step {} ({} trajectories).".format(
            ROWS_PER_BLOCK, args.n_columns, args.step, len(records)
        )
    )


if __name__ == "__main__":
    main()
