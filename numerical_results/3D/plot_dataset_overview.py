"""Plot GRF geometry diversity and matching biaxial load paths from a dataset.

Each selected case pairs one GRF domain with one of its applied load paths
(same geometry_id, shared color and label).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import PolyCollection

from data import TrajectoryStore
from geometry import make_load_path

PATH_COLORS = ("#000000",)
INK = "#000000"
HOLE_FACE = "#FFFFFF"
HOLE_EDGE = "#FFFFFF"
DOMAIN_EDGE = "#000000"
GRID = "#B0B0B0"
PATH_TYPE_ORDER = (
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
        }
    )


def save_figure(figure, path, dpi=400):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    stem = path.with_suffix("")
    figure.savefig(f"{stem}.png", dpi=dpi, bbox_inches="tight")
    figure.savefig(f"{stem}.pdf", bbox_inches="tight")
    figure.savefig(f"{stem}.svg", bbox_inches="tight")
    print("saved {}".format(stem.with_suffix(".png")))


def style_path_axis(axis, tick_labelsize=11):
    axis.set_aspect("equal", adjustable="datalim")
    axis.axhline(0.0, color=GRID, linewidth=0.6, zorder=0)
    axis.axvline(0.0, color=GRID, linewidth=0.6, zorder=0)
    axis.grid(True, color=GRID, linewidth=0.45, alpha=0.8)
    axis.set_axisbelow(True)
    axis.tick_params(axis="both", labelsize=tick_labelsize, colors=INK)
    axis.xaxis.label.set_color(INK)
    axis.yaxis.label.set_color(INK)
    for spine in axis.spines.values():
        spine.set_color(INK)


def style_geometry_axis(axis):
    axis.set_aspect("equal")
    axis.set_xticks([])
    axis.set_yticks([])
    for spine in axis.spines.values():
        spine.set_visible(False)


def case_label(record):
    return record.geometry_id.replace("geometry_", "G")


def case_color(index):
    return INK


def load_schedule(fem):
    if "load_schedule" in fem:
        return np.asarray(fem["load_schedule"])
    if "displacement_schedule" in fem:
        return np.asarray(fem["displacement_schedule"])
    if "force_schedule" in fem:
        return np.asarray(fem["force_schedule"])
    raise KeyError("No load schedule found in FEM fields.")


def select_geometry_path_pairs(store, count, seed=0):
    """One trajectory per selected geometry so geometry and path stay matched."""
    by_geometry = {}
    for record in store.records:
        by_geometry.setdefault(record.geometry_id, []).append(record)
    geometry_ids = [geometry_id for geometry_id in store.geometry_ids if geometry_id in by_geometry]
    if not geometry_ids:
        return []

    if count <= 0 or count >= len(geometry_ids):
        chosen_ids = geometry_ids
    else:
        indices = np.linspace(0, len(geometry_ids) - 1, count, dtype=int)
        chosen_ids = [geometry_ids[index] for index in indices]

    rng = np.random.default_rng(seed)
    pairs = []
    for geometry_id in chosen_ids:
        pool = by_geometry[geometry_id]
        record = pool[int(rng.integers(0, len(pool)))]
        pairs.append(
            {
                "geometry_id": geometry_id,
                "record": record,
                "schedule": load_schedule(store.fem_fields(record)),
            }
        )
    return pairs


def draw_geometry(axis, coordinates, connectivity, element_mask, color=None, title=None):
    color = INK if color is None else color
    axis.set_facecolor(HOLE_FACE)
    inactive = ~np.asarray(element_mask, dtype=bool)
    if np.any(inactive):
        holes = PolyCollection(
            coordinates[connectivity[inactive]],
            facecolors=HOLE_FACE,
            edgecolors=HOLE_EDGE,
            linewidths=0.0,
        )
        axis.add_collection(holes)
    solid = PolyCollection(
        coordinates[connectivity[element_mask]],
        facecolors=color,
        edgecolors=DOMAIN_EDGE,
        linewidths=0.05,
        alpha=1.0,
    )
    axis.add_collection(solid)
    axis.set_xlim(coordinates[:, 0].min(), coordinates[:, 0].max())
    axis.set_ylim(coordinates[:, 1].min(), coordinates[:, 1].max())
    style_geometry_axis(axis)
    if title:
        axis.set_title(title, fontsize=14, pad=4, color=INK, fontweight="bold")


def draw_load_path(axis, schedule, color=None, label=None, markersize=2.0):
    color = INK if color is None else color
    schedule = np.asarray(schedule)
    if schedule.ndim == 1:
        axis.plot(
            np.arange(len(schedule)),
            schedule,
            color=color,
            linewidth=1.2,
            label=label,
        )
        return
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


def plot_paired_cases(store, pairs, output_path, ncols=4):
    """Top row: GRF domains; bottom row: matching load paths for the same cases."""
    count = len(pairs)
    ncols = min(ncols, max(count, 1))
    nrows_cases = int(np.ceil(count / ncols))
    coordinates = store.mesh["coordinates"]
    connectivity = store.mesh["connectivity"]

    figure, axes = plt.subplots(
        2 * nrows_cases,
        ncols,
        figsize=(2.2 * ncols, 2.15 * 2 * nrows_cases),
        constrained_layout=True,
    )
    axes = np.atleast_2d(axes)

    for index, pair in enumerate(pairs):
        block, col = divmod(index, ncols)
        geo_axis = axes[2 * block, col]
        path_axis = axes[2 * block + 1, col]
        color = case_color(index)
        label = case_label(pair["record"])
        geometry = store.geometry(pair["geometry_id"])
        draw_geometry(
            geo_axis,
            coordinates,
            connectivity,
            geometry["element_mask"],
            color=color,
            title=label,
        )
        draw_load_path(
            path_axis,
            pair["schedule"],
            color=color,
            markersize=1.5,
        )
        path_axis.set_title(
            "{} · {}".format(label, pair["record"].path_type.replace("_", "-")),
            fontsize=13,
            color=INK,
            pad=4,
            fontweight="bold",
        )
        style_path_axis(path_axis, tick_labelsize=12)
        if col == 0:
            path_axis.set_ylabel(r"$U_y$", fontsize=12, fontweight="bold")
        path_axis.set_xlabel(r"$U_x$", fontsize=12, fontweight="bold")

    for index in range(count, nrows_cases * ncols):
        block, col = divmod(index, ncols)
        axes[2 * block, col].set_visible(False)
        axes[2 * block + 1, col].set_visible(False)

    save_figure(figure, output_path)
    plt.close(figure)


def plot_geometries(store, pairs, output_path, ncols=4):
    coordinates = store.mesh["coordinates"]
    connectivity = store.mesh["connectivity"]
    count = len(pairs)
    ncols = min(ncols, max(count, 1))
    nrows = int(np.ceil(count / ncols))
    figure, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(2.1 * ncols, 2.05 * nrows),
        constrained_layout=True,
    )
    axes = np.atleast_1d(axes).ravel()
    for index, pair in enumerate(pairs):
        geometry = store.geometry(pair["geometry_id"])
        draw_geometry(
            axes[index],
            coordinates,
            connectivity,
            geometry["element_mask"],
            color=case_color(index),
            title=case_label(pair["record"]),
        )
    for axis in axes[count:]:
        axis.set_visible(False)
    save_figure(figure, output_path)
    plt.close(figure)


def plot_dataset_load_paths(pairs, output_path):
    figure, axis = plt.subplots(figsize=(4.2, 4.0), constrained_layout=True)
    for index, pair in enumerate(pairs):
        color = case_color(index)
        draw_load_path(
            axis,
            pair["schedule"],
            color=color,
            label=case_label(pair["record"]),
            markersize=1.6,
        )
    axis.set_xlabel(r"Applied $U_x$")
    axis.set_ylabel(r"Applied $U_y$")
    axis.set_title("Matched biaxial load paths")
    style_path_axis(axis)
    if len(pairs) <= 8:
        axis.legend(fontsize=6.5, loc="best")
    save_figure(figure, output_path)
    plt.close(figure)


def plot_path_type_gallery(output_path, n_steps=40, seed=2026, examples_per_type=2):
    rng = np.random.default_rng(seed)
    figure, axes = plt.subplots(
        1,
        len(PATH_TYPE_ORDER),
        figsize=(2.55 * len(PATH_TYPE_ORDER), 2.7),
        constrained_layout=True,
    )
    for axis, path_type in zip(np.atleast_1d(axes), PATH_TYPE_ORDER):
        for index in range(examples_per_type):
            schedule = make_load_path(path_type, rng, n_steps=n_steps)
            draw_load_path(
                axis,
                schedule,
                color=INK,
                markersize=1.5,
            )
        axis.set_title(PATH_TYPE_TITLES[path_type])
        axis.set_xlabel(r"$U_x$")
        if axis is axes[0]:
            axis.set_ylabel(r"$U_y$")
        style_path_axis(axis)
    save_figure(figure, output_path)
    plt.close(figure)


def plot_overview(store, pairs, output_path, n_steps=40, seed=2026, ncols=4):
    count = len(pairs)
    ncols = min(ncols, max(count, 1))
    nrows_cases = int(np.ceil(count / ncols))
    coordinates = store.mesh["coordinates"]
    connectivity = store.mesh["connectivity"]

    figure = plt.figure(figsize=(2.25 * ncols, 2.2 * 2 * nrows_cases + 2.9))
    grid = figure.add_gridspec(
        2,
        1,
        height_ratios=[2.15 * nrows_cases, 2.5],
        hspace=0.32,
    )
    pair_grid = grid[0].subgridspec(2 * nrows_cases, ncols, wspace=0.18, hspace=0.35)

    for index, pair in enumerate(pairs):
        block, col = divmod(index, ncols)
        geo_axis = figure.add_subplot(pair_grid[2 * block, col])
        path_axis = figure.add_subplot(pair_grid[2 * block + 1, col])
        color = case_color(index)
        label = case_label(pair["record"])
        geometry = store.geometry(pair["geometry_id"])
        draw_geometry(
            geo_axis,
            coordinates,
            connectivity,
            geometry["element_mask"],
            color=color,
            title=label,
        )
        draw_load_path(path_axis, pair["schedule"], color=color, markersize=1.4)
        path_axis.set_title(
            pair["record"].path_type.replace("_", "-"),
            fontsize=11,
            color=INK,
            pad=2,
            fontweight="bold",
        )
        style_path_axis(path_axis, tick_labelsize=11)
        if col == 0:
            path_axis.set_ylabel(r"$U_y$", fontsize=11, fontweight="bold")
        path_axis.set_xlabel(r"$U_x$", fontsize=11, fontweight="bold")

    type_grid = grid[1].subgridspec(1, 4, wspace=0.28)
    rng = np.random.default_rng(seed)
    for index, path_type in enumerate(PATH_TYPE_ORDER):
        axis = figure.add_subplot(type_grid[0, index])
        schedule = make_load_path(path_type, rng, n_steps=n_steps)
        draw_load_path(axis, schedule, color=INK, markersize=1.3)
        axis.set_title(PATH_TYPE_TITLES[path_type], fontsize=8)
        axis.set_xlabel(r"$U_x$")
        if index == 0:
            axis.set_ylabel(r"$U_y$")
        style_path_axis(axis)

    figure.suptitle(
        "Matched GRF geometries and biaxial load paths",
        fontsize=11,
        y=0.995,
    )
    save_figure(figure, output_path)
    plt.close(figure)


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Plot GRF geometries paired with their own biaxial load paths "
            "from a plasticity HDF5 dataset."
        )
    )
    parser.add_argument(
        "--data",
        default="data/100/displacement_cycling_plasticity.h5",
        help="HDF5 dataset path.",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Defaults to figures/<data-stem>/dataset_overview/.",
    )
    parser.add_argument(
        "--n-cases",
        type=int,
        default=8,
        help="Number of geometry–path pairs (one path per geometry).",
    )
    parser.add_argument("--geometry-cols", type=int, default=4)
    parser.add_argument("--path-examples", type=int, default=2)
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--seed", type=int, default=2026)
    return parser.parse_args()


def main():
    args = parse_args()
    apply_publication_style()
    data_path = Path(args.data)
    output_dir = (
        Path(args.output_dir)
        if args.output_dir
        else Path("figures") / data_path.stem / "dataset_overview"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    store = TrajectoryStore(str(data_path))
    pairs = select_geometry_path_pairs(store, args.n_cases, seed=args.seed)
    if not pairs:
        raise ValueError("No geometry–path pairs found in {}.".format(data_path))

    plot_paired_cases(
        store,
        pairs,
        output_dir / "geometry_path_pairs",
        ncols=args.geometry_cols,
    )
    plot_geometries(
        store,
        pairs,
        output_dir / "grf_geometries",
        ncols=args.geometry_cols,
    )
    plot_dataset_load_paths(
        pairs,
        output_dir / "dataset_load_paths",
    )
    plot_path_type_gallery(
        output_dir / "load_path_types",
        n_steps=args.steps,
        seed=args.seed,
        examples_per_type=args.path_examples,
    )
    plot_overview(
        store,
        pairs,
        output_dir / "overview",
        n_steps=args.steps,
        seed=args.seed,
        ncols=args.geometry_cols,
    )
    print("wrote figures under {}".format(output_dir))


if __name__ == "__main__":
    main()
