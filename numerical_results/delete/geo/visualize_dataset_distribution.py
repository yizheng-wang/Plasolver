import argparse
import math
import os
from pathlib import Path

os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import PolyCollection


CASES = ("nonproportional", "loading_unloading", "cycling", "open_cycling")


def apply_plot_style():
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "font.size": 9,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.linewidth": 0.8,
            "axes.labelsize": 10,
            "axes.titlesize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 8,
            "legend.frameon": False,
        }
    )


def resolve_dataset_paths(args):
    if args.input is not None:
        return [args.input]

    resolution_dir = args.data_root / str(args.resolution)
    if args.path_type == "all":
        paths = [
            resolution_dir / "{}_{}_plasticity.h5".format(args.loading_mode, case)
            for case in CASES
        ]
        return [path for path in paths if path.exists()]

    return [
        resolution_dir
        / "{}_{}_plasticity.h5".format(args.loading_mode, args.path_type)
    ]


def element_polygons(coordinates, connectivity):
    return coordinates[connectivity]


def add_mask_plot(axis, polygons, element_mask, title):
    colors = np.where(element_mask, "#D9D9D9", "#1F77B4")
    collection = PolyCollection(
        polygons,
        facecolors=colors,
        edgecolors="#FFFFFF",
        linewidths=0.15,
    )
    axis.add_collection(collection)
    axis.autoscale()
    axis.set_aspect("equal", adjustable="box")
    axis.set_title(title)
    axis.set_xticks([])
    axis.set_yticks([])


def selected_geometry_ids(handle, max_geometries, seed):
    geometry_ids = sorted(handle["geometries"].keys())
    if max_geometries <= 0 or max_geometries >= len(geometry_ids):
        return geometry_ids
    rng = np.random.default_rng(seed)
    indices = np.sort(rng.choice(len(geometry_ids), size=max_geometries, replace=False))
    return [geometry_ids[index] for index in indices]


def geometry_sample_ids(geometry_ids, sample_count):
    if sample_count <= 0 or sample_count >= len(geometry_ids):
        return geometry_ids
    indices = np.linspace(0, len(geometry_ids) - 1, sample_count, dtype=int)
    return [geometry_ids[index] for index in indices]


def plot_geometry_samples(handle, output_path, sample_count, max_geometries, seed):
    coordinates = handle["mesh"]["coordinates"][...]
    connectivity = handle["mesh"]["connectivity"][...]
    polygons = element_polygons(coordinates, connectivity)
    geometry_ids = selected_geometry_ids(handle, max_geometries, seed)
    sample_ids = geometry_sample_ids(geometry_ids, sample_count)

    cols = min(4, max(1, len(sample_ids)))
    rows = int(math.ceil(len(sample_ids) / cols))
    figure, axes = plt.subplots(
        rows,
        cols,
        figsize=(2.15 * cols, 2.1 * rows),
        constrained_layout=True,
        squeeze=False,
    )
    for axis in axes.ravel():
        axis.axis("off")
    for axis, geometry_id in zip(axes.ravel(), sample_ids):
        element_mask = handle["geometries"][geometry_id]["element_mask"][...].astype(bool)
        axis.axis("on")
        add_mask_plot(axis, polygons, element_mask, geometry_id)

    figure.suptitle("Geometry samples")
    save_figure(figure, output_path)
    plt.close(figure)


def plot_geometry_occupancy(handle, output_path, max_geometries, seed):
    coordinates = handle["mesh"]["coordinates"][...]
    connectivity = handle["mesh"]["connectivity"][...]
    polygons = element_polygons(coordinates, connectivity)
    geometry_ids = selected_geometry_ids(handle, max_geometries, seed)
    masks = [
        handle["geometries"][geometry_id]["element_mask"][...].astype(float)
        for geometry_id in geometry_ids
    ]
    material_probability = np.mean(np.stack(masks), axis=0)

    figure, axis = plt.subplots(figsize=(4.2, 3.7), constrained_layout=True)
    collection = PolyCollection(
        polygons,
        array=1.0 - material_probability,
        cmap="viridis",
        edgecolors="none",
    )
    axis.add_collection(collection)
    axis.autoscale()
    axis.set_aspect("equal", adjustable="box")
    axis.set_title("Hole occupancy probability")
    axis.set_xlabel("x")
    axis.set_ylabel("y")
    colorbar = figure.colorbar(collection, ax=axis, shrink=0.85)
    colorbar.set_label("P(element removed)")
    save_figure(figure, output_path)
    plt.close(figure)


def trajectory_records(handle):
    records = []
    for trajectory_id, group in handle["trajectories"].items():
        if "load_schedule" in group:
            schedule = group["load_schedule"][...]
        elif "force_schedule" in group:
            schedule = group["force_schedule"][...]
        else:
            schedule = group["displacement_schedule"][...]
        records.append((trajectory_id, schedule))
    return records


def selected_records(records, max_paths, seed):
    if max_paths <= 0 or max_paths >= len(records):
        return records
    rng = np.random.default_rng(seed)
    indices = np.sort(rng.choice(len(records), size=max_paths, replace=False))
    return [records[index] for index in indices]


def plot_load_paths(handle, output_path, max_paths, seed):
    records = selected_records(trajectory_records(handle), max_paths, seed)
    if not records:
        raise ValueError("No trajectories were found in the dataset.")

    mode = str(handle.attrs.get("loading_mode", "load"))
    path_type = str(handle.attrs.get("path_type", "unknown"))
    schedules = [schedule for _, schedule in records]

    figure, (path_axis, time_axis) = plt.subplots(
        1,
        2,
        figsize=(8.0, 3.4),
        constrained_layout=True,
    )
    for schedule in schedules:
        path_axis.plot(
            schedule[:, 0],
            schedule[:, 1],
            color="#0072B2",
            alpha=0.22,
            linewidth=1.0,
        )
        path_axis.scatter(
            schedule[-1, 0],
            schedule[-1, 1],
            s=8,
            color="#D55E00",
            alpha=0.35,
            linewidths=0,
        )
        steps = np.arange(len(schedule))
        time_axis.plot(steps, schedule[:, 0], color="#0072B2", alpha=0.18, linewidth=0.9)
        time_axis.plot(steps, schedule[:, 1], color="#D55E00", alpha=0.18, linewidth=0.9)

    path_axis.scatter(
        [schedules[0][0, 0]],
        [schedules[0][0, 1]],
        s=20,
        color="#009E73",
        label="start",
        zorder=3,
    )
    path_axis.scatter([], [], s=20, color="#D55E00", label="end")
    path_axis.set_title("{} {} paths".format(mode, path_type))
    path_axis.set_xlabel("component 1")
    path_axis.set_ylabel("component 2")
    path_axis.grid(True, linewidth=0.35, color="#DDDDDD")
    path_axis.legend(loc="best")

    time_axis.plot([], [], color="#0072B2", label="component 1")
    time_axis.plot([], [], color="#D55E00", label="component 2")
    time_axis.set_title("Load components over steps")
    time_axis.set_xlabel("step")
    time_axis.set_ylabel("load value")
    time_axis.grid(True, linewidth=0.35, color="#DDDDDD")
    time_axis.legend(loc="best")

    save_figure(figure, output_path)
    plt.close(figure)


def save_figure(figure, output_path):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
    figure.savefig(
        output_path.with_suffix(".svg"),
        bbox_inches="tight",
        facecolor="white",
    )


def output_stem(path):
    return path.stem.replace("_plasticity", "")


def visualize_path(path, args):
    if not path.exists():
        raise FileNotFoundError(
            "Dataset not found: {}. Check --resolution, --loading-mode and --path-type.".format(
                path
            )
        )

    output_dir = args.output_dir / str(args.resolution) / output_stem(path)
    try:
        handle = h5py.File(path, "r")
    except (OSError, PermissionError) as exc:
        raise OSError(
            "Unable to read {}. If this dataset is still being generated, wait for "
            "generate_dataset.py to finish or pass a completed file with --input. "
            "Original error: {}".format(path, exc)
        ) from exc

    with handle:
        plot_geometry_samples(
            handle,
            output_dir / "geometry_samples.png",
            args.geometry_samples,
            args.max_geometries,
            args.seed,
        )
        plot_geometry_occupancy(
            handle,
            output_dir / "geometry_occupancy.png",
            args.max_geometries,
            args.seed,
        )
        plot_load_paths(
            handle,
            output_dir / "load_paths.png",
            args.max_paths,
            args.seed,
        )
    print("Saved dataset distribution plots to {}".format(output_dir), flush=True)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Visualize geometry and load-path distributions in generated HDF5 datasets."
    )
    parser.add_argument("--resolution", type=int, default=30)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--input", type=Path, default=None, help="Optional direct .h5 path.")
    parser.add_argument(
        "--loading-mode",
        choices=("force", "displacement"),
        default="displacement",
    )
    parser.add_argument(
        "--path-type",
        choices=CASES + ("all",),
        default="cycling",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("dataset_distribution_plots"),
    )
    parser.add_argument(
        "--geometry-samples",
        type=int,
        default=12,
        help="Number of individual geometries to show.",
    )
    parser.add_argument(
        "--max-geometries",
        type=int,
        default=0,
        help="Use at most N geometries for summary plots. Default 0 uses all.",
    )
    parser.add_argument(
        "--max-paths",
        type=int,
        default=0,
        help="Use at most N load paths. Default 0 uses all.",
    )
    parser.add_argument("--seed", type=int, default=2026)
    return parser.parse_args()


def main():
    args = parse_args()
    apply_plot_style()
    paths = resolve_dataset_paths(args)
    if not paths:
        raise FileNotFoundError(
            "No datasets found under {} for resolution {}.".format(
                args.data_root,
                args.resolution,
            )
        )
    for path in paths:
        visualize_path(path, args)


if __name__ == "__main__":
    main()
