"""Plot a Reference / Plasolver / Abs.Error absolute-displacement grid at a load step.

Each block uses three rows:
  Reference | Plasolver | Abs. Error

Columns are geometries; blocks index load paths (default: one block -> 3x10).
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

from data import TrajectoryStore
from evaluate import model_from_config, predict
from mechanics import Material
from physics import IncrementalPlasticity

NATURE_FIELD_CMAP = "viridis"
NATURE_ERROR_CMAP = "magma"
ROWS_PER_BLOCK = 3
BLOCK_ROW_LABELS = ("Reference", "Plasolver", "Abs. Error")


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
    # figure.savefig(f"{stem}.svg", bbox_inches="tight", facecolor="white")
    print("saved {}".format(stem.with_suffix(".png")))


def style_field_axis(axis):
    axis.set_aspect("equal")
    axis.set_xticks([])
    axis.set_yticks([])
    for spine in axis.spines.values():
        spine.set_visible(False)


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


def row_labels(n_blocks):
    return BLOCK_ROW_LABELS * n_blocks


def select_records(store, n_columns=10, n_blocks=3):
    """Pick n_blocks * n_columns trajectories in order (one panel each).

    Works when every geometry has a single path: block b uses records
    [b*n_columns, (b+1)*n_columns).
    """
    need = n_blocks * n_columns
    records = list(store.records)
    if len(records) < need:
        raise ValueError(
            "Need at least {} trajectories for {}x{} blocks, found {}.".format(
                need, n_blocks, n_columns, len(records)
            )
        )
    return records[:need]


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
                "reference": reference,
                "predicted": predicted,
                "abs_error": abs_error,
                "value_range": value_range,
                "error_range": error_range,
            }
        )
        print("[{}/{}] {}".format(index, len(records), record.trajectory_id), flush=True)
    return panels


def plot_grid(panels, n_blocks, n_columns, step, output_path):
    n_rows = ROWS_PER_BLOCK * n_blocks
    if len(panels) != n_blocks * n_columns:
        raise ValueError(
            "Expected {} panels for a {}x{} grid, got {}.".format(
                n_blocks * n_columns, n_rows, n_columns, len(panels)
            )
        )

    figure_width = 1.45 * n_columns + 1.35
    figure_height = 1.25 * n_rows + 0.4
    figure, axes = plt.subplots(
        n_rows,
        n_columns,
        figsize=(figure_width, figure_height),
        squeeze=False,
        constrained_layout=True,
    )
    figure.set_constrained_layout_pads(w_pad=0.01, h_pad=0.01, wspace=0.015, hspace=0.02)

    field_images = []
    error_images = []
    for block in range(n_blocks):
        field_image = None
        error_image = None
        for column in range(n_columns):
            panel = panels[block * n_columns + column]
            row0 = ROWS_PER_BLOCK * block
            ref_axis = axes[row0, column]
            pred_axis = axes[row0 + 1, column]
            err_axis = axes[row0 + 2, column]
            plot_nodal_field(
                ref_axis,
                panel["coordinates"],
                panel["connectivity"],
                panel["element_mask"],
                panel["reference"],
                panel["value_range"],
            )
            field_image = plot_nodal_field(
                pred_axis,
                panel["coordinates"],
                panel["connectivity"],
                panel["element_mask"],
                panel["predicted"],
                panel["value_range"],
            )
            error_image = plot_nodal_field(
                err_axis,
                panel["coordinates"],
                panel["connectivity"],
                panel["element_mask"],
                panel["abs_error"],
                panel["error_range"],
                cmap=NATURE_ERROR_CMAP,
            )
            ref_axis.set_title(
                panel["record"].geometry_id.replace("geometry_", "G"),
                fontsize=13,
                pad=4,
            )
        field_images.append(field_image)
        error_images.append(error_image)

    for row, label in enumerate(row_labels(n_blocks)):
        axes[row, 0].set_ylabel(label, fontsize=14, rotation=90, labelpad=8)
        axes[row, 0].yaxis.set_label_coords(-0.12, 0.5)

    for block, (field_image, error_image) in enumerate(zip(field_images, error_images)):
        row0 = ROWS_PER_BLOCK * block
        field_colorbar = figure.colorbar(
            field_image,
            ax=axes[row0 : row0 + 2, -1].tolist(),
            fraction=0.14,
            pad=0.05,
            shrink=0.92,
        )
        field_colorbar.outline.set_linewidth(0.5)
        field_colorbar.ax.tick_params(labelsize=14, length=3.5, width=0.7, pad=2.5)
        # if block == n_blocks - 1:
        #     field_colorbar.set_label("|u| (step {})".format(step), fontsize=13)

        error_colorbar = figure.colorbar(
            error_image,
            ax=axes[row0 + 2, -1],
            fraction=0.14,
            pad=0.05,
            shrink=0.92,
        )
        error_colorbar.outline.set_linewidth(0.5)
        error_colorbar.ax.tick_params(labelsize=14, length=3.5, width=0.7, pad=2.5)
        # if block == n_blocks - 1:
            # error_colorbar.set_label(r"$||u|-|u_{\mathrm{ref}}||$", fontsize=13)

    save_figure(figure, output_path)
    plt.close(figure)


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Save a Reference/Plasolver/Abs.Error absolute-displacement grid at a fixed load step."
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
            / "step20_abs_displacement_3x10.png"
        ),
    )
    parser.add_argument("--step", type=int, default=20)
    parser.add_argument("--n-columns", type=int, default=10)
    parser.add_argument(
        "--n-blocks",
        type=int,
        default=2,
        help=(
            "Number of Reference/Plasolver/Abs.Error row triplets. "
            "Uses the next n_columns distinct trajectories per block "
            "(total n_blocks * n_columns samples)."
        ),
    )
    parser.add_argument("--cpu", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    apply_publication_style()
    device = torch.device(
        "cpu" if args.cpu or not torch.cuda.is_available() else "cuda"
    )
    store = TrajectoryStore(args.data)
    records = select_records(store, n_columns=args.n_columns, n_blocks=args.n_blocks)
    bundle = load_model_bundle(args.checkpoint, store, device)
    panels = collect_step_fields(store, records, bundle, device, args.step)
    n_rows = ROWS_PER_BLOCK * args.n_blocks
    plot_grid(panels, args.n_blocks, args.n_columns, args.step, args.output)
    print(
        "Plotted {}x{} absolute displacement at step {} ({} trajectories).".format(
            n_rows, args.n_columns, args.step, len(records)
        )
    )


if __name__ == "__main__":
    main()
