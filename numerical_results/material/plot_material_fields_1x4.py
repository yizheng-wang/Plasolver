"""Plot 1x4 GRF material modulus fields from the evaluation HDF5 dataset.

Style follows ``plot_material_and_paths.py``; data path defaults match
``evaluate.py`` (``data/100/displacement_<case>_plasticity.h5``).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize
from mpl_toolkits.axes_grid1 import make_axes_locatable

from data import TrajectoryStore

FIELD_SPECS = (
    ("young", r"Young's modulus $E$", "viridis"),
    ("poisson", r"Poisson's ratio $\nu$", "cividis"),
    ("isotropic_hardening", r"Isotropic hardening $H_{\mathrm{iso}}$", "plasma"),
    ("kinematic_hardening", r"Kinematic hardening $H_{\mathrm{kin}}$", "inferno"),
)


def apply_publication_style():
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "font.size": 8,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.linewidth": 0.8,
            "legend.frameon": False,
            "axes.labelsize": 9,
            "axes.titlesize": 9,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "figure.dpi": 150,
            "savefig.dpi": 400,
            "savefig.bbox": "tight",
        }
    )


def element_grid(coordinates):
    xs = np.unique(coordinates[:, 0])
    ys = np.unique(coordinates[:, 1])
    return ys, xs, len(ys) - 1, len(xs) - 1


def field_grid(field, element_mask, ny, nx):
    values = np.asarray(field, dtype=np.float64).mean(axis=1).reshape(ny, nx)
    mask = ~np.asarray(element_mask, dtype=bool).reshape(ny, nx)
    return np.ma.array(values, mask=mask)


def plot_material_1x4(store, geometry_id, output):
    geometry = store.geometry(geometry_id)
    material = geometry["material"]
    coordinates = store.mesh["coordinates"]
    ys, xs, ny, nx = element_grid(coordinates)
    x_edges = np.linspace(float(xs.min()), float(xs.max()), nx + 1)
    y_edges = np.linspace(float(ys.min()), float(ys.max()), ny + 1)

    apply_publication_style()
    fig = plt.figure(figsize=(22.0, 4.0))
    gs = fig.add_gridspec(1, 4, width_ratios=(1.0, 1.0, 1.0, 1.0), wspace=0.28)
    tick_size = 18
    label_size = 16
    cbar_size = "5%"
    cbar_pad = 0.05

    for index, (key, _title, cmap) in enumerate(FIELD_SPECS):
        ax = fig.add_subplot(gs[0, index])
        grid = field_grid(material[key], geometry["element_mask"], ny, nx)
        image = ax.pcolormesh(
            x_edges,
            y_edges,
            grid,
            cmap=cmap,
            shading="flat",
            norm=Normalize(vmin=float(grid.min()), vmax=float(grid.max())),
        )
        ax.set_aspect("equal")
        ax.set_xlim(float(xs.min()), float(xs.max()))
        ax.set_ylim(float(ys.min()), float(ys.max()))
        ax.set_xlabel(r"$x$", fontsize=label_size)
        ax.set_ylabel(r"$y$", fontsize=label_size)
        ax.tick_params(axis="both", labelsize=tick_size)
        divider = make_axes_locatable(ax)
        cax = divider.append_axes("right", size=cbar_size, pad=cbar_pad)
        cbar = fig.colorbar(image, cax=cax)
        cbar.ax.tick_params(labelsize=tick_size)

    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    stem = output.with_suffix("")
    fig.savefig(f"{stem}.png", dpi=400, bbox_inches="tight")
    fig.savefig(f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(f"{stem}.svg", bbox_inches="tight")
    plt.close(fig)
    print("Saved {}".format(stem.with_suffix(".png")))


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Plot 1x4 material modulus fields from the evaluate.py HDF5 dataset."
        )
    )
    parser.add_argument(
        "--case",
        choices=("nonproportional", "loading_unloading", "cycling"),
        default="cycling",
    )
    parser.add_argument(
        "--data",
        default=None,
        help="Defaults to data/100/displacement_<case>_plasticity.h5.",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help=(
            "Defaults to "
            "runs/transolver_pino_material_nodes/100/"
            "displacement_<case>_plasticity/evaluation/material_fields_1x4/."
        ),
    )
    parser.add_argument(
        "--geometry-ids",
        nargs="+",
        default=None,
        help="Geometry ids to plot. Default: all geometries in the dataset.",
    )
    parser.add_argument(
        "--n-geometries",
        type=int,
        default=100,
        help="If --geometry-ids is omitted, plot the first N geometries.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    data_name = "displacement_{}_plasticity".format(args.case)
    if args.data is None:
        args.data = str(Path("data") / "100" / "{}.h5".format(data_name))
    if args.output_dir is None:
        args.output_dir = str(
            Path("runs")
            / "transolver_pino_material_nodes"
            / "100"
            / data_name
            / "evaluation"
            / "material_fields_1x4"
        )

    store = TrajectoryStore(args.data)
    if args.geometry_ids:
        geometry_ids = list(args.geometry_ids)
    else:
        geometry_ids = list(store.geometry_ids[: max(1, args.n_geometries)])

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for geometry_id in geometry_ids:
        plot_material_1x4(
            store,
            geometry_id,
            output_dir / "{}_material_fields_1x4.png".format(geometry_id),
        )
    print("Wrote {} 1x4 figures under {}".format(len(geometry_ids), output_dir))


if __name__ == "__main__":
    main()
