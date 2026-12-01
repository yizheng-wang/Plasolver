"""Visualize sampled GRF material fields and load-path trajectories."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize
from mpl_toolkits.axes_grid1 import make_axes_locatable

from geometry import (
    build_center_circle_geometry,
    build_grf_geometry,
    build_quarter_circle_geometry,
    make_background_mesh,
    make_load_path,
    sample_material_fields,
)

INK = "#000000"
GRID = "#B0B0B0"
PATH_TYPES = (
    "nonproportional",
    "loading_unloading",
    "cycling",
    "open_cycling",
)
PATH_TYPE_TITLES = {
    "nonproportional": "Non-proportional",
    "loading_unloading": "Loading–unloading",
    "cycling": "Cycling",
    "open_cycling": "Open cycling",
}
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


def style_path_axis(axis, tick_labelsize=11):
    axis.set_aspect("equal", adjustable="box")
    axis.axhline(0.0, color=GRID, linewidth=0.6, zorder=0)
    axis.axvline(0.0, color=GRID, linewidth=0.6, zorder=0)
    axis.grid(True, color=GRID, linewidth=0.45, alpha=0.8)
    axis.set_axisbelow(True)
    axis.tick_params(axis="both", labelsize=tick_labelsize, colors=INK)
    axis.xaxis.label.set_color(INK)
    axis.yaxis.label.set_color(INK)
    for spine in axis.spines.values():
        spine.set_color(INK)


def draw_load_path(axis, schedule, color=None, label=None, markersize=2.0):
    color = INK if color is None else color
    schedule = np.asarray(schedule)
    axis.plot(
        schedule[:, 0],
        schedule[:, 1],
        color=color,
        linewidth=1.25,
        label=label,
    )
    axis.plot(
        schedule[:, 0],
        schedule[:, 1],
        "o",
        color=color,
        markersize=markersize,
        alpha=0.85,
    )
    axis.scatter(
        schedule[0, 0],
        schedule[0, 1],
        s=18,
        c=INK,
        zorder=4,
        edgecolors="white",
        linewidths=0.4,
    )
    axis.scatter(
        schedule[-1, 0],
        schedule[-1, 1],
        s=18,
        c=INK,
        zorder=4,
        edgecolors="white",
        linewidths=0.4,
    )


def _build_geometry(mesh, args, rng):
    if args.geometry_type == "quarter_circle":
        return build_quarter_circle_geometry(
            mesh, args.length, args.height, args.hole_radius
        )
    if args.geometry_type == "circle":
        return build_center_circle_geometry(
            mesh, args.length, args.height, args.hole_radius
        )
    return build_grf_geometry(
        mesh,
        rng,
        args.length,
        args.height,
        args.grf_alpha,
        args.grf_tau,
        args.hole_frac,
    )


def _element_grid(mesh):
    xs = np.unique(mesh.coordinates[:, 0])
    ys = np.unique(mesh.coordinates[:, 1])
    return ys, xs, len(ys) - 1, len(xs) - 1


def _field_grid(field, element_mask, ny, nx):
    values = np.asarray(field, dtype=np.float64).mean(axis=1).reshape(ny, nx)
    mask = ~np.asarray(element_mask, dtype=bool).reshape(ny, nx)
    return np.ma.array(values, mask=mask)


def _path_types(args):
    """Match generate_dataset.py: single type or the full PATH_TYPES list."""
    return PATH_TYPES if args.path_type == "all" else (args.path_type,)


def _sample_material_case(args, geometry_index):
    """Sample the geometry_index-th GRF case with the same RNG stream as the dataset."""
    mesh = make_background_mesh(args.nx, args.ny, args.length, args.height)
    rng = np.random.default_rng(args.seed)
    geometry = None
    material = None
    for _ in range(geometry_index + 1):
        geometry = _build_geometry(mesh, args, rng)
        material = sample_material_fields(
            mesh,
            rng,
            young=args.young,
            poisson=args.poisson,
            yield_stress=args.yield_stress,
            isotropic_hardening=args.isotropic_hardening,
            kinematic_hardening=args.kinematic_hardening,
            alpha=args.material_grf_alpha,
            tau=args.material_grf_tau,
            young_rel_std=args.young_rel_std,
            poisson_std=args.poisson_std,
            isotropic_hardening_rel_std=args.isotropic_hardening_rel_std,
            kinematic_hardening_rel_std=args.kinematic_hardening_rel_std,
        )
    return mesh, geometry, material


def _sample_one_path(args, geometry_index, path_type, path_index=0):
    # Same seed rule as generate_dataset._make_tasks.
    path_types = _path_types(args)
    path_type_index = path_types.index(path_type)
    seed = (
        args.seed
        + 100_000
        + geometry_index * 10_000
        + path_type_index * 1_000
        + path_index
    )
    schedule = make_load_path(path_type, np.random.default_rng(seed), args.steps)
    if args.loading_mode == "force":
        schedule = schedule * args.force_scale
    return schedule


def plot_sample(args, geometry_index=None, output=None, path_type=None, path_index=0):
    geometry_index = (
        args.geometry_index if geometry_index is None else int(geometry_index)
    )
    if path_type is None:
        path_type = _path_types(args)[0]

    mesh, geometry, material = _sample_material_case(args, geometry_index)
    ys, xs, ny, nx = _element_grid(mesh)
    x_edges = np.linspace(0.0, args.length, nx + 1)
    y_edges = np.linspace(0.0, args.height, ny + 1)
    schedule = _sample_one_path(
        args, geometry_index, path_type, path_index=path_index
    )

    apply_publication_style()
    # 5 x 1 layout: 4 material fields + 1 square load-path panel
    fig = plt.figure(figsize=(4.0, 22.0))
    gs = fig.add_gridspec(5, 1, height_ratios=(1.0, 1.0, 1.0, 1.0, 1.0), hspace=0.28)
    tick_size = 18
    label_size = 16
    cbar_size = "5%"
    cbar_pad = 0.05

    for index, (key, title, cmap) in enumerate(FIELD_SPECS):
        ax = fig.add_subplot(gs[index, 0])
        grid = _field_grid(material[key], geometry["element_mask"], ny, nx)
        image = ax.pcolormesh(
            x_edges,
            y_edges,
            grid,
            cmap=cmap,
            shading="flat",
            norm=Normalize(vmin=float(grid.min()), vmax=float(grid.max())),
        )
        ax.set_aspect("equal")
        ax.set_xlim(0.0, args.length)
        ax.set_ylim(0.0, args.height)
        ax.set_xlabel(r"$x$", fontsize=label_size)
        ax.set_ylabel(r"$y$", fontsize=label_size)
        ax.tick_params(axis="both", labelsize=tick_size)
        divider = make_axes_locatable(ax)
        cax = divider.append_axes("right", size=cbar_size, pad=cbar_pad)
        cbar = fig.colorbar(image, cax=cax)
        cbar.ax.tick_params(labelsize=tick_size)

    ax_path = fig.add_subplot(gs[4, 0])
    schedule = np.asarray(schedule)
    draw_load_path(ax_path, schedule, color=INK, markersize=1.5)
    # Square axes: equal symmetric limits on both directions.
    lim = 1.08 * float(np.max(np.abs(schedule)))
    lim = max(lim, 1e-8)
    ax_path.set_xlim(-lim, lim)
    ax_path.set_ylim(-lim, lim)
    if args.loading_mode == "force":
        ax_path.set_xlabel(r"$F_x$", fontsize=label_size)
        ax_path.set_ylabel(r"$F_y$", fontsize=label_size)
    else:
        ax_path.set_xlabel(r"$U_x$", fontsize=label_size)
        ax_path.set_ylabel(r"$U_y$", fontsize=label_size)
    style_path_axis(ax_path, tick_labelsize=tick_size)
    # Match material-panel width by reserving a blank colorbar-sized strip.
    path_divider = make_axes_locatable(ax_path)
    path_spacer = path_divider.append_axes("right", size=cbar_size, pad=cbar_pad)
    path_spacer.set_visible(False)
    for spine in path_spacer.spines.values():
        spine.set_visible(False)
    path_spacer.set_xticks([])
    path_spacer.set_yticks([])
    ax_path.set_aspect("equal", adjustable="box")

    output = Path(args.output if output is None else output)
    output.parent.mkdir(parents=True, exist_ok=True)
    stem = output.with_suffix("")
    fig.savefig(f"{stem}.png", dpi=400, bbox_inches="tight")
    fig.savefig(f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(f"{stem}.svg", bbox_inches="tight")
    plt.close(fig)
    print("Saved {}".format(stem.with_suffix(".png")))


def parse_args():
    parser = argparse.ArgumentParser(
        description="Plot GRF material fields and load-path trajectories."
    )
    parser.add_argument(
        "--output",
        default="figures/material_fields_and_paths.png",
        help="Output image path (PDF/SVG with the same stem are also written).",
    )
    parser.add_argument(
        "--n-samples",
        type=int,
        default=100,
        help="Number of different 5x1 figures to generate (geometry_index 0..N-1).",
    )
    parser.add_argument(
        "--output-dir",
        default="figures/material_5x1",
        help="Directory for batch outputs.",
    )
    parser.add_argument("--nx", type=int, default=100)
    parser.add_argument("--ny", type=int, default=100)
    parser.add_argument("--length", type=float, default=4.0)
    parser.add_argument("--height", type=float, default=4.0)
    parser.add_argument(
        "--geometry-type",
        choices=("quarter_circle", "circle", "grf"),
        default="grf",
    )
    parser.add_argument("--hole-radius", type=float, default=0.65)
    parser.add_argument("--grf-alpha", type=float, default=10.0)
    parser.add_argument("--grf-tau", type=float, default=7.0)
    parser.add_argument("--hole-frac", type=float, default=0.12)
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--geometry-index", type=int, default=0)
    parser.add_argument(
        "--n-paths",
        type=int,
        default=1,
        help="Number of load paths to sample per path type (plot uses the first).",
    )
    parser.add_argument(
        "--path-type",
        choices=(
            "nonproportional",
            "loading_unloading",
            "cycling",
            "open_cycling",
            "all",
        ),
        default="cycling",
        help="Same default as generate_dataset.py (displacement cycling).",
    )
    parser.add_argument(
        "--loading-mode",
        choices=("force", "displacement"),
        default="displacement",
    )
    parser.add_argument("--force-scale", type=float, default=250.0)
    parser.add_argument("--young", type=float, default=1000.0)
    parser.add_argument("--poisson", type=float, default=0.3)
    parser.add_argument("--yield-stress", type=float, default=50.0)
    parser.add_argument("--isotropic-hardening", type=float, default=500.0)
    parser.add_argument("--kinematic-hardening", type=float, default=500.0)
    parser.add_argument("--material-grf-alpha", type=float, default=10.0)
    parser.add_argument("--material-grf-tau", type=float, default=7.0)
    parser.add_argument("--young-rel-std", type=float, default=0.1)
    parser.add_argument("--poisson-std", type=float, default=0.05)
    parser.add_argument("--isotropic-hardening-rel-std", type=float, default=0.1)
    parser.add_argument("--kinematic-hardening-rel-std", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=2026)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    n_samples = max(1, int(args.n_samples))
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    # First cycling path of each geometry, matching generate_dataset seed rule.
    path_type = _path_types(args)[0]
    for geometry_index in range(n_samples):
        plot_sample(
            args,
            geometry_index=geometry_index,
            path_type=path_type,
            path_index=0,
            output=output_dir
            / "material_fields_and_paths_{:02d}.png".format(geometry_index),
        )
    print(
        "Wrote {} 5x1 figures ({}) under {}".format(
            n_samples, path_type, output_dir
        )
    )
