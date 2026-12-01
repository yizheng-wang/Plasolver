"""Max-PEEQ convergence plots with multiple trajectories per loading type.

For each of the three loading scenarios this script:
  1. Solves FEM for ``--n-trajectories`` trajectories (default 1);
  2. Sweeps spatial resolution up to ``--max-nx`` / ``--resolutions``;
  3. Sweeps load-step counts on a fixed mesh;
  4. Reports max PEEQ at a chosen discrete load step
     (default step 20; use ``--peeq-step -1`` for the final state);
  5. Writes figures (one loading type per figure). Y-axis always starts at 0.

Example:
  python plot_max_peeq_convergence.py --peeq-step 20 --n-trajectories 1 --resolutions 50,100,150,200,300,400,500
  python plot_max_peeq_convergence.py --peeq-step -1 --skip-mesh --step-counts 30,40,50,60,80,120
  python plot_max_peeq_convergence.py --plot-only --peeq-step -1 --skip-mesh
"""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from fem import solve_trajectory
from geometry import build_quarter_circle_geometry, make_background_mesh
from mechanics import Material

PATH_TYPES = (
    {
        "key": "nonproportional",
        "label": "Nonproportional",
        "data": Path("data/100/displacement_nonproportional_plasticity.h5"),
        "suffix": "nonproportional__mixed",
    },
    {
        "key": "loading_unloading",
        "label": "Loading–unloading",
        "data": Path("data/100/displacement_loading_unloading_plasticity.h5"),
        "suffix": "loading_unloading__mixed",
    },
    {
        "key": "cycling",
        "label": "Cycling",
        "data": Path("data/100/displacement_cycling_plasticity.h5"),
        "suffix": "cycling__mixed",
    },
)

TRAJ_COLORS = ("#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7")
TRAJ_MARKERS = ("o", "s", "D", "^", "v")


def apply_style():
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "font.size": 11,
            "axes.labelsize": 12,
            "axes.titlesize": 12,
            "legend.fontsize": 11,
            "xtick.labelsize": 12,
            "ytick.labelsize": 12,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
        }
    )


def parse_int_list(text):
    values = [int(item.strip()) for item in text.split(",") if item.strip()]
    if not values:
        raise ValueError("Empty integer list.")
    return values


def trajectory_ids(path_info, n_trajectories):
    return [
        "geometry_{:04d}__{}".format(index, path_info["suffix"])
        for index in range(n_trajectories)
    ]


def load_schedule_and_material(data_path, trajectory_id):
    with h5py.File(data_path, "r") as handle:
        if trajectory_id not in handle["trajectories"]:
            raise KeyError("Missing trajectory {} in {}".format(trajectory_id, data_path))
        group = handle["trajectories"][trajectory_id]
        if "load_schedule" in group:
            schedule = group["load_schedule"][...]
        elif "displacement_schedule" in group:
            schedule = group["displacement_schedule"][...]
        else:
            schedule = group["force_schedule"][...]
        material = Material(
            **{key: float(value) for key, value in handle["material"].attrs.items()}
        )
        loading_mode = str(handle.attrs.get("loading_mode", "displacement"))
    return np.asarray(schedule, dtype=np.float64), material, loading_mode


def resample_schedule(schedule, n_steps):
    schedule = np.asarray(schedule, dtype=np.float64)
    control_t = np.linspace(0.0, 1.0, len(schedule))
    target_t = np.linspace(0.0, 1.0, int(n_steps) + 1)
    if schedule.ndim == 1:
        return np.interp(target_t, control_t, schedule)
    return np.stack(
        [
            np.interp(target_t, control_t, schedule[:, component])
            for component in range(schedule.shape[1])
        ],
        axis=-1,
    )


def peeq_step_tag(peeq_step):
    """Cache tag: peeq_sXXXX for a fixed index, peeq_final for the last state."""
    if peeq_step is None or int(peeq_step) < 0:
        return "peeq_final"
    return "peeq_s{:04d}".format(int(peeq_step))


def mesh_cache_path(cache_dir, path_key, trajectory_id, nx, peeq_step):
    return cache_dir / "{}_{}_nx{:04d}_{}.npz".format(
        path_key, trajectory_id, nx, peeq_step_tag(peeq_step)
    )


def step_cache_path(cache_dir, path_key, trajectory_id, n_steps, nx, peeq_step):
    tagged = cache_dir / "{}_{}_steps{:04d}_nx{:04d}_{}.npz".format(
        path_key, trajectory_id, n_steps, nx, peeq_step_tag(peeq_step)
    )
    if tagged.exists():
        return tagged
    # Legacy final-step caches from fem_step_convergence.py (no peeq tag).
    if peeq_step is None or int(peeq_step) < 0:
        legacy_geo = cache_dir / "{}_{}_steps{:04d}_nx{:04d}.npz".format(
            path_key, trajectory_id, n_steps, nx
        )
        if legacy_geo.exists():
            return legacy_geo
        legacy = cache_dir / "{}_steps{:04d}_nx{:04d}.npz".format(
            path_key, n_steps, nx
        )
        if legacy.exists():
            return legacy
    return tagged


def max_peeq_from_payload(payload):
    peeq = np.asarray(payload["peeq"], dtype=np.float64)
    if "element_mask" in payload.files:
        peeq = peeq[payload["element_mask"].astype(bool)]
    return float(np.nanmax(peeq))


def extract_peeq_field(result, peeq_step):
    peeq_all = result["peeq"]
    if peeq_step is None or int(peeq_step) < 0:
        return np.asarray(peeq_all[-1], dtype=np.float64)
    index = int(peeq_step)
    if index < 0 or index >= len(peeq_all):
        raise ValueError(
            "peeq_step={} out of range for {} stored states.".format(
                index, len(peeq_all)
            )
        )
    return np.asarray(peeq_all[index], dtype=np.float64)


def peeq_step_label(peeq_step):
    if peeq_step is None or int(peeq_step) < 0:
        return "final"
    return str(int(peeq_step))


def solve_mesh_resolution(
    path_key,
    trajectory_id,
    nx,
    schedule,
    material,
    loading_mode,
    args,
    cache_dir,
):
    path = mesh_cache_path(
        cache_dir, path_key, trajectory_id, nx, args.peeq_step
    )
    if path.exists() and not args.recompute:
        print("cache hit {}".format(path.name), flush=True)
        return max_peeq_from_payload(np.load(path))

    mesh = make_background_mesh(nx, nx, args.length, args.height)
    geometry = build_quarter_circle_geometry(
        mesh, args.length, args.height, args.hole_radius
    )
    print(
        "solving mesh {} {} nx={} (PEEQ @ {}) ...".format(
            path_key, trajectory_id, nx, peeq_step_label(args.peeq_step)
        ),
        flush=True,
    )
    start = time.perf_counter()
    result = solve_trajectory(
        mesh,
        geometry,
        schedule,
        material,
        max_iterations=args.max_iterations,
        tolerance=args.tolerance,
        max_substep_depth=args.max_substep_depth,
        length=args.length,
        height=args.height,
        loading_mode=loading_mode,
    )
    elapsed = time.perf_counter() - start
    peeq_step_field = extract_peeq_field(result, args.peeq_step)
    np.savez_compressed(
        path,
        peeq=peeq_step_field,
        element_mask=geometry["element_mask"].astype(bool),
        peeq_step=np.asarray(args.peeq_step),
        elapsed_seconds=np.asarray(elapsed),
        nx=np.asarray(nx),
    )
    value = float(np.nanmax(peeq_step_field[geometry["element_mask"]]))
    print(
        "saved {} max_peeq@{}={:.4f} ({:.1f}s)".format(
            path.name, peeq_step_label(args.peeq_step), value, elapsed
        ),
        flush=True,
    )
    return value


def solve_step_count(
    path_key,
    trajectory_id,
    n_steps,
    schedule,
    material,
    loading_mode,
    mesh,
    geometry,
    args,
    cache_dir,
):
    path = step_cache_path(
        cache_dir, path_key, trajectory_id, n_steps, args.step_nx, args.peeq_step
    )
    if path.exists() and not args.recompute:
        print("cache hit {}".format(path.name), flush=True)
        return max_peeq_from_payload(np.load(path))

    if args.peeq_step is not None and int(args.peeq_step) >= 0 and n_steps < int(args.peeq_step):
        raise ValueError(
            "n_steps={} < peeq_step={}; cannot sample that load step.".format(
                n_steps, args.peeq_step
            )
        )

    stepped = resample_schedule(schedule, n_steps)
    print(
        "solving steps {} {} steps={} nx={} (PEEQ @ {}) ...".format(
            path_key,
            trajectory_id,
            n_steps,
            args.step_nx,
            peeq_step_label(args.peeq_step),
        ),
        flush=True,
    )
    start = time.perf_counter()
    result = solve_trajectory(
        mesh,
        geometry,
        stepped,
        material,
        max_iterations=args.max_iterations,
        tolerance=args.tolerance,
        max_substep_depth=args.max_substep_depth,
        length=args.length,
        height=args.height,
        loading_mode=loading_mode,
    )
    elapsed = time.perf_counter() - start
    peeq_step_field = extract_peeq_field(result, args.peeq_step)
    # Always write the tagged final/step cache (even if we read a legacy path earlier).
    out_path = cache_dir / "{}_{}_steps{:04d}_nx{:04d}_{}.npz".format(
        path_key,
        trajectory_id,
        n_steps,
        args.step_nx,
        peeq_step_tag(args.peeq_step),
    )
    np.savez_compressed(
        out_path,
        peeq=peeq_step_field,
        element_mask=geometry["element_mask"].astype(bool),
        peeq_step=np.asarray(args.peeq_step),
        elapsed_seconds=np.asarray(elapsed),
        n_steps=np.asarray(n_steps),
    )
    value = float(np.nanmax(peeq_step_field[geometry["element_mask"]]))
    print(
        "saved {} max_peeq@{}={:.4f} ({:.1f}s)".format(
            out_path.name, peeq_step_label(args.peeq_step), value, elapsed
        ),
        flush=True,
    )
    return value


def collect_mesh_series(cache_dir, path_key, traj_ids, resolutions, peeq_step):
    series = {}
    for traj in traj_ids:
        points = []
        for nx in resolutions:
            path = mesh_cache_path(cache_dir, path_key, traj, nx, peeq_step)
            if not path.exists():
                continue
            points.append((nx, max_peeq_from_payload(np.load(path))))
        series[traj] = sorted(points, key=lambda item: item[0])
    return series


def collect_step_series(cache_dir, path_key, traj_ids, step_counts, nx, peeq_step):
    series = {}
    for traj in traj_ids:
        points = []
        for n_steps in step_counts:
            path = step_cache_path(cache_dir, path_key, traj, n_steps, nx, peeq_step)
            if not path.exists():
                continue
            points.append((n_steps, max_peeq_from_payload(np.load(path))))
        series[traj] = sorted(points, key=lambda item: item[0])
    return series


def save_figure(figure, stem):
    figure.savefig("{}.png".format(stem), dpi=400, bbox_inches="tight", facecolor="white")
    figure.savefig("{}.pdf".format(stem), bbox_inches="tight", facecolor="white")
    figure.savefig("{}.svg".format(stem), bbox_inches="tight", facecolor="white")
    plt.close(figure)
    print("saved {}".format(stem.with_suffix(".png")), flush=True)


def plot_max_peeq_vs_nx(all_series, output_dir, mark_nx=100, peeq_step=20):
    apply_style()
    rows = []
    step_txt = peeq_step_label(peeq_step)
    stem_suffix = "final" if step_txt == "final" else "s{}".format(step_txt)
    for path_info in PATH_TYPES:
        series = all_series.get(path_info["key"], {})
        if not series:
            print("skip nx plot for {}: no data".format(path_info["key"]), flush=True)
            continue
        figure, axis = plt.subplots(figsize=(5.2, 3.6), constrained_layout=True)
        y_max = 0.0
        for index, (traj, points) in enumerate(sorted(series.items())):
            if not points:
                continue
            xs = np.array([item[0] for item in points], dtype=float)
            ys = np.array([item[1] for item in points], dtype=float)
            y_max = max(y_max, float(ys.max()))
            color = TRAJ_COLORS[index % len(TRAJ_COLORS)]
            marker = TRAJ_MARKERS[index % len(TRAJ_MARKERS)]
            short = traj.split("__")[0]
            axis.plot(
                xs,
                ys,
                color=color,
                marker=marker,
                markersize=6,
                markerfacecolor="white",
                markeredgewidth=1.2,
                linewidth=1.6,
                label=short,
            )
            for nx, value in points:
                rows.append(
                    {
                        "path_type": path_info["key"],
                        "trajectory_id": traj,
                        "nx": nx,
                        "peeq_step": peeq_step,
                        "max_peeq": value,
                    }
                )
        if mark_nx is not None:
            axis.axvline(
                mark_nx,
                color="#666666",
                linestyle="-.",
                linewidth=1.0,
                label=r"$N_x={}$ (current)".format(mark_nx),
            )
        axis.set_xlabel(r"Mesh Resolution $N_x$ ($N_y=N_x$)")
        axis.set_ylabel(r"Maximum Equivalent Plastic Strain")

        axis.set_ylim(bottom=0.0, top=max(y_max * 1.08, 1e-6))
        axis.grid(True, linewidth=0.45, color="#D8D8D8")
        axis.legend(frameon=False, loc="best", ncol=1)
        save_figure(
            figure,
            output_dir / "max_peeq_vs_nx_{}_{}".format(stem_suffix, path_info["key"]),
        )

    csv_path = output_dir / "max_peeq_vs_nx_{}.csv".format(stem_suffix)
    if rows:
        with open(csv_path, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print("saved {}".format(csv_path), flush=True)


def plot_max_peeq_vs_steps(all_series, output_dir, mark_steps=40, peeq_step=20):
    apply_style()
    rows = []
    step_txt = peeq_step_label(peeq_step)
    stem_suffix = "final" if step_txt == "final" else "s{}".format(step_txt)
    for path_info in PATH_TYPES:
        series = all_series.get(path_info["key"], {})
        if not series:
            print("skip step plot for {}: no data".format(path_info["key"]), flush=True)
            continue
        figure, axis = plt.subplots(figsize=(5.2, 3.6), constrained_layout=True)
        y_max = 0.0
        for index, (traj, points) in enumerate(sorted(series.items())):
            if not points:
                continue
            xs = np.array([item[0] for item in points], dtype=float)
            ys = np.array([item[1] for item in points], dtype=float)
            y_max = max(y_max, float(ys.max()))
            color = TRAJ_COLORS[index % len(TRAJ_COLORS)]
            marker = TRAJ_MARKERS[index % len(TRAJ_MARKERS)]
            short = traj.split("__")[0]
            axis.plot(
                xs,
                ys,
                color=color,
                marker=marker,
                markersize=6,
                markerfacecolor="white",
                markeredgewidth=1.2,
                linewidth=1.6,
                label=short,
            )
            for n_steps, value in points:
                rows.append(
                    {
                        "path_type": path_info["key"],
                        "trajectory_id": traj,
                        "n_steps": n_steps,
                        "peeq_step": peeq_step,
                        "max_peeq": value,
                    }
                )
        if mark_steps is not None:
            axis.axvline(
                mark_steps,
                color="#666666",
                linestyle="-.",
                linewidth=1.0,
                label="{} steps (current)".format(mark_steps),
            )
        axis.set_xlabel("Number of Load Steps")
        axis.set_ylabel(r"Maximum Equivalent Plastic Strain")

        axis.set_ylim(bottom=0.0, top=max(y_max * 1.08, 1e-6))
        axis.grid(True, linewidth=0.45, color="#D8D8D8")
        axis.legend(frameon=False, loc="best", ncol=1)
        save_figure(
            figure,
            output_dir
            / "max_peeq_vs_steps_{}_{}".format(stem_suffix, path_info["key"]),
        )

    # Combined figure: one curve per loading type (first trajectory).
    figure, axis = plt.subplots(figsize=(5.4, 3.7), constrained_layout=True)
    y_max = 0.0
    any_curve = False
    for path_info, color, marker in zip(PATH_TYPES, TRAJ_COLORS, TRAJ_MARKERS):
        series = all_series.get(path_info["key"], {})
        if not series:
            continue
        traj, points = sorted(series.items())[0]
        if not points:
            continue
        any_curve = True
        xs = np.array([item[0] for item in points], dtype=float)
        ys = np.array([item[1] for item in points], dtype=float)
        y_max = max(y_max, float(ys.max()))
        axis.plot(
            xs,
            ys,
            color=color,
            marker=marker,
            markersize=6,
            markerfacecolor="white",
            markeredgewidth=1.2,
            linewidth=1.8,
            label=path_info["label"],
        )
    if any_curve:
        if mark_steps is not None:
            axis.axvline(
                mark_steps,
                color="#666666",
                linestyle="-.",
                linewidth=1.0,
                label="{} steps (current)".format(mark_steps),
            )
        axis.set_xlabel("Number of Load Steps")
        axis.set_ylabel(r"Maximum Equivalent Plastic Strain")
        axis.set_ylim(bottom=0.0, top=max(y_max * 1.08, 1e-6))
        axis.grid(True, linewidth=0.45, color="#D8D8D8")
        axis.legend(frameon=False, loc="best")
        save_figure(figure, output_dir / "max_peeq_vs_steps_{}_all".format(stem_suffix))
    else:
        plt.close(figure)

    csv_path = output_dir / "max_peeq_vs_steps_{}.csv".format(stem_suffix)
    if rows:
        with open(csv_path, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print("saved {}".format(csv_path), flush=True)


def ensure_mesh_results(args, mesh_cache_dir):
    resolutions = parse_int_list(args.resolutions)
    for path_info in PATH_TYPES:
        traj_ids = trajectory_ids(path_info, args.n_trajectories)
        for traj in traj_ids:
            schedule, material, loading_mode = load_schedule_and_material(
                path_info["data"], traj
            )
            for nx in resolutions:
                solve_mesh_resolution(
                    path_info["key"],
                    traj,
                    nx,
                    schedule,
                    material,
                    loading_mode,
                    args,
                    mesh_cache_dir,
                )


def ensure_step_results(args, step_cache_dir):
    step_counts = parse_int_list(args.step_counts)
    mesh = make_background_mesh(args.step_nx, args.step_nx, args.length, args.height)
    geometry = build_quarter_circle_geometry(
        mesh, args.length, args.height, args.hole_radius
    )
    for path_info in PATH_TYPES:
        traj_ids = trajectory_ids(path_info, args.n_trajectories)
        for traj in traj_ids:
            schedule, material, loading_mode = load_schedule_and_material(
                path_info["data"], traj
            )
            for n_steps in step_counts:
                solve_step_count(
                    path_info["key"],
                    traj,
                    n_steps,
                    schedule,
                    material,
                    loading_mode,
                    mesh,
                    geometry,
                    args,
                    step_cache_dir,
                )


def parse_args():
    parser = argparse.ArgumentParser(
        description="Max PEEQ vs Nx / load steps with multiple trajectories per loading type."
    )
    parser.add_argument("--n-trajectories", type=int, default=1)
    parser.add_argument(
        "--resolutions",
        default="50,100,150,200,300,400,500",
        help="Spatial Nx=Ny values to sweep.",
    )
    parser.add_argument(
        "--step-counts",
        default="30,40,50,60,80,120",
        help="Load-step counts for temporal plots.",
    )
    parser.add_argument("--step-nx", type=int, default=100)
    parser.add_argument("--length", type=float, default=4.0)
    parser.add_argument("--height", type=float, default=4.0)
    parser.add_argument("--hole-radius", type=float, default=0.65)
    parser.add_argument("--max-iterations", type=int, default=25)
    parser.add_argument("--max-substep-depth", type=int, default=5)
    parser.add_argument("--tolerance", type=float, default=1e-7)
    parser.add_argument("--mark-nx", type=int, default=100)
    parser.add_argument("--mark-steps", type=int, default=40)
    parser.add_argument(
        "--peeq-step",
        type=int,
        default=-1,
        help="Discrete load-step index for max PEEQ (peeq[0]=initial). Use -1 for the final state.",
    )
    parser.add_argument(
        "--skip-mesh",
        default=True,
        help="Skip the spatial Nx sweep (only load-step plots).",
    )
    parser.add_argument(
        "--skip-steps",
        action="store_true",
        help="Skip the load-step sweep (only Nx plots).",
    )
    parser.add_argument(
        "--mesh-cache-dir",
        type=Path,
        default=Path("fem_mesh_convergence_results/cache"),
    )
    parser.add_argument(
        "--step-cache-dir",
        type=Path,
        default=Path("fem_step_convergence_results/cache"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("fem_max_peeq_plots"),
    )
    parser.add_argument(
        "--plot-only",
        default=True,
        help="Only plot from existing caches; do not solve.",
    )
    parser.add_argument("--recompute", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.mesh_cache_dir.mkdir(parents=True, exist_ok=True)
    args.step_cache_dir.mkdir(parents=True, exist_ok=True)

    if not args.plot_only:
        if not args.skip_mesh:
            ensure_mesh_results(args, args.mesh_cache_dir)
        if not args.skip_steps:
            ensure_step_results(args, args.step_cache_dir)

    resolutions = parse_int_list(args.resolutions)
    step_counts = parse_int_list(args.step_counts)
    mesh_series = {}
    step_series = {}
    for path_info in PATH_TYPES:
        traj_ids = trajectory_ids(path_info, args.n_trajectories)
        if not args.skip_mesh:
            mesh_series[path_info["key"]] = collect_mesh_series(
                args.mesh_cache_dir,
                path_info["key"],
                traj_ids,
                resolutions,
                args.peeq_step,
            )
        if not args.skip_steps:
            step_series[path_info["key"]] = collect_step_series(
                args.step_cache_dir,
                path_info["key"],
                traj_ids,
                step_counts,
                args.step_nx,
                args.peeq_step,
            )

    if not args.skip_mesh:
        plot_max_peeq_vs_nx(
            mesh_series,
            args.output_dir,
            mark_nx=args.mark_nx,
            peeq_step=args.peeq_step,
        )
    if not args.skip_steps:
        plot_max_peeq_vs_steps(
            step_series,
            args.output_dir,
            mark_steps=args.mark_steps,
            peeq_step=args.peeq_step,
        )


if __name__ == "__main__":
    main()
