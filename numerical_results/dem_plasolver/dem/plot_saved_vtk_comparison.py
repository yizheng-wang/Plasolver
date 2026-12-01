import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import meshio
import numpy as np


DEFAULT_STEPS_PER_SEGMENT = 10
FIELD_CMAP = "turbo"
ERROR_CMAP = "inferno"


def positive_int(value):
    value = int(value)
    if value < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return value


def quads_to_tris(quads):
    tris = np.empty((2 * len(quads), 3), dtype=int)
    tris[0::2] = quads[:, [0, 1, 2]]
    tris[1::2] = quads[:, [0, 2, 3]]
    owners = np.repeat(np.arange(len(quads)), 2)
    return tris, owners


def cell_field(mesh, name):
    if name not in mesh.cell_data:
        raise KeyError(
            "VTK field {!r} is missing. Rerun the FEM and DEM solvers to regenerate the saved VTK files.".format(name)
        )
    return np.asarray(mesh.cell_data[name][0]).reshape(-1)


def back_stress_mises(mesh):
    alpha11 = cell_field(mesh, "Alpha11")
    alpha22 = cell_field(mesh, "Alpha22")
    alpha33 = cell_field(mesh, "Alpha33")
    alpha12 = cell_field(mesh, "Alpha12")
    mean_alpha = (alpha11 + alpha22 + alpha33) / 3.0
    dev11 = alpha11 - mean_alpha
    dev22 = alpha22 - mean_alpha
    dev33 = alpha33 - mean_alpha
    return np.sqrt(1.5 * (dev11**2 + dev22**2 + dev33**2 + 2.0 * alpha12**2))


def comparison_fields(fem, dem):
    fem_u = np.column_stack((fem.point_data["Ux"], fem.point_data["Uy"]))
    dem_u = np.column_stack((dem.point_data["Ux"], dem.point_data["Uy"]))
    return [
        (
            "displacement_magnitude",
            "displacement |U|",
            np.linalg.norm(fem_u, axis=1),
            np.linalg.norm(dem_u, axis=1),
            True,
        ),
        ("mises_stress", "Mises stress", cell_field(fem, "Mises"), cell_field(dem, "Mises"), False),
        (
            "equivalent_plastic_strain",
            "equivalent plastic strain",
            cell_field(fem, "PEEQ"),
            cell_field(dem, "PEEQ"),
            False,
        ),
        (
            "back_stress_von_mises",
            "back stress von Mises",
            back_stress_mises(fem),
            back_stress_mises(dem),
            False,
        ),
    ]


def absolute_error(fem_values, dem_values):
    return np.abs(dem_values - fem_values)


def relative_l1_error_stats(fem_values, dem_values):
    fem_values = np.asarray(fem_values).reshape(-1)
    dem_values = np.asarray(dem_values).reshape(-1)
    error_values = absolute_error(fem_values, dem_values)
    fem_l1_norm = float(np.sum(np.abs(fem_values)))
    if fem_l1_norm == 0.0:
        relative_error = None
    else:
        relative_error = float(np.sum(error_values) / fem_l1_norm)
    return {
        "relative_l1_error": relative_error,
        "relative_l1_error_percent": None if relative_error is None else 100.0 * relative_error,
        "mean_absolute_error": float(np.mean(error_values)),
        "max_absolute_error": float(np.max(error_values)),
        "fem_l1_norm": fem_l1_norm,
        "dem_l1_norm": float(np.sum(np.abs(dem_values))),
    }


def step_error_statistics(step, applied_disp, fields):
    field_stats = {}
    relative_errors = []
    for key, _name, fem_values, dem_values, _nodal in fields:
        stats = relative_l1_error_stats(fem_values, dem_values)
        field_stats[key] = stats
        if stats["relative_l1_error"] is not None:
            relative_errors.append(stats["relative_l1_error"])

    overall = None if not relative_errors else float(np.mean(relative_errors))
    return {
        "step": step,
        "applied_disp": float(applied_disp),
        "overall_mean_relative_l1_error": overall,
        "overall_mean_relative_l1_error_percent": None if overall is None else 100.0 * overall,
        "fields": field_stats,
    }


def write_error_statistics(path, fem_dir, dem_dir, steps, statistics):
    if not path:
        return
    output_dir = os.path.dirname(path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    payload = {
        "source": {
            "fem_dir": fem_dir,
            "dem_dir": dem_dir,
        },
        "steps": steps,
        "metric": {
            "relative_l1_error": "sum(abs(DEM - FEM)) / sum(abs(FEM))",
            "overall_mean_relative_l1_error": (
                "arithmetic mean of displacement magnitude, Mises stress, "
                "equivalent plastic strain, and back stress von Mises relative L1 errors"
            ),
        },
        "statistics": statistics,
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
        f.write("\n")
    print(path)


def plot_field(ax, triang, owners, values, title, nodal, vmin, vmax, cmap=FIELD_CMAP):
    if nodal:
        image = ax.tripcolor(triang, values, shading="gouraud", cmap=cmap, vmin=vmin, vmax=vmax)
    else:
        image = ax.tripcolor(
            triang,
            facecolors=values[owners],
            shading="flat",
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
        )
    ax.triplot(triang, color="k", linewidth=0.08, alpha=0.18)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    # ax.set_title(title, fontsize=18)
    return image


def plot(args):
    fem = meshio.read(args.fem)
    dem = meshio.read(args.dem)
    fem_quads = fem.cells_dict["quad"]
    dem_quads = dem.cells_dict["quad"]
    if fem.points.shape != dem.points.shape or not np.array_equal(fem_quads, dem_quads):
        raise ValueError("FEM and DEM meshes do not match.")

    points = fem.points[:, :2]
    tris, owners = quads_to_tris(fem_quads)
    triang = mtri.Triangulation(points[:, 0], points[:, 1], tris)
    fields = comparison_fields(fem, dem)

    fig, axes = plt.subplots(3, len(fields), figsize=(22.0, 14.0), constrained_layout=True)
    for col, (_key, name, fem_values, dem_values, nodal) in enumerate(fields):
        vmin = min(float(np.min(fem_values)), float(np.min(dem_values)))
        vmax = max(float(np.max(fem_values)), float(np.max(dem_values)))
        error_values = absolute_error(fem_values, dem_values)
        error_vmax = float(np.max(error_values))

        image = plot_field(axes[0, col], triang, owners, fem_values, "FEM\n" + name, nodal, vmin, vmax)
        plot_field(axes[1, col], triang, owners, dem_values, "DEM\n" + name, nodal, vmin, vmax)
        error_image = plot_field(
            axes[2, col],
            triang,
            owners,
            error_values,
            "absolute error\n" + name,
            nodal,
            0.0,
            error_vmax,
            cmap=ERROR_CMAP,
        )

        field_cbar = fig.colorbar(image, ax=axes[:2, col], shrink=0.95, location="right")
        field_cbar.ax.tick_params(labelsize=20)
        error_cbar = fig.colorbar(error_image, ax=axes[2, col], shrink=0.90, location="right")
        error_cbar.ax.tick_params(labelsize=20)

    # fig.suptitle(
    #     "2D plate with hole: FEM vs DEM, step {}, applied disp = {}".format(args.step, args.applied_disp),
    #     fontsize=20,
    # )
    os.makedirs(args.outdir, exist_ok=True)
    output = os.path.join(args.outdir, "saved_step{}_fem_dem_clouds.png".format(args.step))
    fig.savefig(output, dpi=args.dpi)
    plt.close(fig)
    print(output)
    return step_error_statistics(args.step, args.applied_disp, fields)


def default_schedule(steps_per_segment=DEFAULT_STEPS_PER_SEGMENT):
    points = [0.0]
    for start, end in [(0.0, 3.0), (3.0, -3.0), (-3.0, 3.0), (3.0, 0.0)]:
        points.extend(np.linspace(start, end, steps_per_segment + 1)[1:].tolist())
    return points


def plot_load_history(outdir, dpi, schedule, steps_per_segment):
    dt = 1.0 / steps_per_segment
    time = np.arange(len(schedule)) * dt
    total_time = time[-1]
    fig, ax = plt.subplots(figsize=(7.2, 4.2), constrained_layout=True)
    ax.plot(time, schedule, color="#1565c0", marker="o", markersize=3.5, linewidth=1.7)
    ax.axhline(0.0, color="black", linewidth=0.8)
    ax.set_xlabel("time")
    ax.set_ylabel("applied displacement")
    ax.set_title("Loading history: dt = {:.3g}, total time = {:.3g}".format(dt, total_time))
    ax.set_xlim(0.0, total_time)
    ax.set_xticks(np.arange(0.0, total_time + 0.01, 0.5))
    ax.grid(True, alpha=0.25)
    os.makedirs(outdir, exist_ok=True)
    output = os.path.join(outdir, "loading_history_{}_steps.png".format(len(schedule) - 1))
    fig.savefig(output, dpi=dpi)
    plt.close(fig)
    print(output)


def plot_saved_steps(args):
    os.makedirs(args.outdir, exist_ok=True)
    schedule = default_schedule(args.steps_per_segment)
    steps = args.steps or [args.steps_per_segment * i for i in range(1, 5)]
    statistics = []
    for step in steps:
        if step >= len(schedule):
            raise ValueError("Step {} is outside the {}-step schedule.".format(step, len(schedule) - 1))
        args.step = step
        args.applied_disp = schedule[step]
        args.fem = os.path.join(args.fem_dir, "FEM_Step{}Results.vtk".format(step))
        args.dem = os.path.join(args.dem_dir, "Step{}Results.vtk".format(step))
        statistics.append(plot(args))
    plot_load_history(args.outdir, args.dpi, schedule, args.steps_per_segment)
    write_error_statistics(args.error_json, args.fem_dir, args.dem_dir, steps, statistics)


def parse_args():
    parser = argparse.ArgumentParser(description="Plot saved FEM and DEM VTK field comparisons.")
    parser.add_argument("--steps", type=positive_int, nargs="+", default=None)
    parser.add_argument(
        "--steps-per-segment",
        type=positive_int,
        default=DEFAULT_STEPS_PER_SEGMENT,
        help="Load increments per path segment; default 2 gives 8 total steps.",
    )
    parser.add_argument("--fem-dir", default="./Example2_FEM_Check")
    parser.add_argument("--dem-dir", default="./Example2")
    parser.add_argument("--outdir", default="./figures/final_100x100")
    parser.add_argument("--error-json", default="./relative_error_stats.json")
    parser.add_argument("--dpi", type=int, default=180)
    return parser.parse_args()


if __name__ == "__main__":
    plot_saved_steps(parse_args())
