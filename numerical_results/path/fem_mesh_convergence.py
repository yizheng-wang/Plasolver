"""Spatial mesh convergence test for pure FEM on the three load-path cases.

Solves the same physical schedule (taken from data/100 geometry_0000) on a
sequence of background meshes, compares a field quantity against a fine
reference mesh, and plots all three cases on one figure.

Metrics:
  * peeq         – final-step (or --field-step) equivalent plastic strain, |J|-weighted
  * displacement – nodal displacement vector relative L2 (default @ load step 20)

Example:
  python fem_mesh_convergence.py --metric peeq --resolutions 25,50,75,100,150 --reference 200
  python fem_mesh_convergence.py --metric displacement --field-step 20 \\
      --resolutions 50,100,150,200,300,400 --reference 500
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import LinearNDInterpolator

from fem import solve_trajectory
from geometry import build_quarter_circle_geometry, make_background_mesh
from mechanics import Material

CASES = (
    {
        "key": "nonproportional",
        "label": "Nonproportional",
        "data": Path("data/100/displacement_nonproportional_plasticity.h5"),
        "trajectory_id": "geometry_0000__nonproportional__mixed",
        "color": "#0072B2",
        "marker": "o",
    },
    {
        "key": "loading_unloading",
        "label": "Loading–unloading",
        "data": Path("data/100/displacement_loading_unloading_plasticity.h5"),
        "trajectory_id": "geometry_0000__loading_unloading__mixed",
        "color": "#E69F00",
        "marker": "s",
    },
    {
        "key": "cycling",
        "label": "Cycling",
        "data": Path("data/100/displacement_cycling_plasticity.h5"),
        "trajectory_id": "geometry_0000__cycling__mixed",
        "color": "#009E73",
        "marker": "D",
    },
)


def parse_resolutions(text):
    values = [int(item.strip()) for item in text.split(",") if item.strip()]
    if not values:
        raise ValueError("Empty --resolutions.")
    if any(value < 8 for value in values):
        raise ValueError("Each resolution must be >= 8.")
    return values


def load_schedule_and_material(data_path, trajectory_id):
    with h5py.File(data_path, "r") as handle:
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


def build_mesh_bundle(nx, ny, length, height, hole_radius):
    mesh = make_background_mesh(nx, ny, length, height)
    geometry = build_quarter_circle_geometry(mesh, length, height, hole_radius)
    return mesh, geometry


def solve_case(
    mesh,
    geometry,
    schedule,
    material,
    loading_mode,
    max_iterations,
    tolerance,
    max_substep_depth,
    length,
    height,
):
    return solve_trajectory(
        mesh,
        geometry,
        schedule,
        material,
        max_iterations=max_iterations,
        tolerance=tolerance,
        max_substep_depth=max_substep_depth,
        length=length,
        height=height,
        loading_mode=loading_mode,
    )


def probe_mask(coordinates, hole_radius, margin):
    radius = np.linalg.norm(coordinates, axis=-1)
    return radius >= (hole_radius + margin)


def flatten_gauss_field(gauss_coordinates, values, element_mask, det_j=None):
    """Flatten active-element Gauss quantities to point clouds."""
    coords = np.asarray(gauss_coordinates[element_mask], dtype=np.float64).reshape(-1, 2)
    field = np.asarray(values[element_mask], dtype=np.float64).reshape(-1)
    weights = None
    if det_j is not None:
        weights = np.abs(np.asarray(det_j[element_mask], dtype=np.float64)).reshape(-1)
    return coords, field, weights


def interpolate_scalar(src_coords, src_values, query_coords):
    interpolator = LinearNDInterpolator(src_coords, src_values, fill_value=np.nan)
    return np.asarray(interpolator(query_coords), dtype=np.float64)


def interpolate_vector(src_coords, src_values, query_coords):
    interpolator = LinearNDInterpolator(src_coords, src_values, fill_value=np.nan)
    return np.asarray(interpolator(query_coords), dtype=np.float64)


def relative_l2_peeq(prediction, target, weights=None, mask=None):
    prediction = np.asarray(prediction, dtype=np.float64).reshape(-1)
    target = np.asarray(target, dtype=np.float64).reshape(-1)
    if mask is not None:
        prediction = prediction[mask]
        target = target[mask]
        if weights is not None:
            weights = np.asarray(weights, dtype=np.float64).reshape(-1)[mask]
    valid = np.isfinite(prediction) & np.isfinite(target)
    if weights is not None:
        weights = np.asarray(weights, dtype=np.float64).reshape(-1)
        valid = valid & np.isfinite(weights) & (weights > 0.0)
        prediction = prediction[valid]
        target = target[valid]
        weights = weights[valid]
        if prediction.size == 0:
            return float("nan")
        numerator = np.sum(weights * (prediction - target) ** 2)
        denominator = np.sum(weights * target ** 2)
        return float(np.sqrt(numerator / max(denominator, 1e-30)))
    prediction = prediction[valid]
    target = target[valid]
    if prediction.size == 0:
        return float("nan")
    return float(
        np.linalg.norm(prediction - target) / max(np.linalg.norm(target), 1e-12)
    )


def relative_l2_displacement(prediction, target):
    prediction = np.asarray(prediction, dtype=np.float64).reshape(-1, 2)
    target = np.asarray(target, dtype=np.float64).reshape(-1, 2)
    valid = np.isfinite(prediction).all(axis=-1) & np.isfinite(target).all(axis=-1)
    prediction = prediction[valid]
    target = target[valid]
    if prediction.size == 0:
        return float("nan")
    return float(
        np.linalg.norm(prediction - target) / max(np.linalg.norm(target), 1e-12)
    )


def resolve_field_step(schedule, field_step):
    """Return absolute load-step index; -1 means the final stored step."""
    n_states = len(schedule)
    if field_step < 0:
        return n_states - 1
    if field_step >= n_states:
        raise ValueError(
            "field_step={} exceeds schedule length {}.".format(field_step, n_states)
        )
    return int(field_step)


def truncate_schedule(schedule, field_step):
    """Keep states [0 .. field_step] so the last stored state is the target step."""
    step = resolve_field_step(schedule, field_step)
    return np.asarray(schedule[: step + 1], dtype=np.float64), step


def cache_path(output_dir, case_key, nx, metric, field_step):
    cache_dir = output_dir / "cache"
    if metric == "peeq" and field_step < 0:
        return cache_dir / "{}_nx{:04d}_peeq.npz".format(case_key, nx)
    if metric == "peeq":
        return cache_dir / "{}_nx{:04d}_peeq_s{:04d}.npz".format(
            case_key, nx, field_step
        )
    if field_step < 0:
        # Legacy final-step displacement caches.
        legacy = cache_dir / "{}_nx{:04d}.npz".format(case_key, nx)
        if legacy.exists():
            return legacy
        return cache_dir / "{}_nx{:04d}_disp.npz".format(case_key, nx)
    return cache_dir / "{}_nx{:04d}_disp_s{:04d}.npz".format(
        case_key, nx, field_step
    )


def load_or_solve(
    case_key,
    nx,
    schedule,
    material,
    loading_mode,
    args,
    output_dir,
):
    metric = args.metric
    field_step = args.field_step
    path = cache_path(output_dir, case_key, nx, metric, field_step)
    if path.exists() and not args.recompute:
        payload = np.load(path, allow_pickle=False)
        if metric == "peeq" and "peeq" in payload.files:
            print("cache hit {}".format(path.name), flush=True)
            return {
                "gauss_coordinates": payload["gauss_coordinates"],
                "element_mask": payload["element_mask"].astype(bool),
                "det_j": payload["det_j"],
                "peeq": payload["peeq"],
                "elapsed_seconds": float(payload["elapsed_seconds"]),
                "nx": int(payload["nx"]),
            }
        if metric == "displacement" and "displacement" in payload.files:
            print("cache hit {}".format(path.name), flush=True)
            return {
                "coordinates": payload["coordinates"],
                "node_mask": payload["node_mask"].astype(bool),
                "displacement": payload["displacement"],
                "elapsed_seconds": float(payload["elapsed_seconds"]),
                "nx": int(payload["nx"]),
            }

    mesh, geometry = build_mesh_bundle(
        nx, nx, args.length, args.height, args.hole_radius
    )
    used_schedule, step_index = truncate_schedule(schedule, field_step)
    print(
        "solving {} nx={} metric={} @step={} (nodes={}, active elems={}, n_states={}) ...".format(
            case_key,
            nx,
            metric,
            step_index,
            len(mesh.coordinates),
            int(geometry["element_mask"].sum()),
            len(used_schedule),
        ),
        flush=True,
    )
    start = time.perf_counter()
    result = solve_case(
        mesh,
        geometry,
        used_schedule,
        material,
        loading_mode,
        args.max_iterations,
        args.tolerance,
        args.max_substep_depth,
        args.length,
        args.height,
    )
    elapsed = time.perf_counter() - start

    path.parent.mkdir(parents=True, exist_ok=True)
    if metric == "peeq":
        payload = {
            "gauss_coordinates": np.asarray(mesh.gauss_coordinates, dtype=np.float64),
            "element_mask": geometry["element_mask"].astype(bool),
            "det_j": np.asarray(mesh.det_j, dtype=np.float64),
            "peeq": np.asarray(result["peeq"][-1], dtype=np.float64),
            "elapsed_seconds": np.asarray(elapsed),
            "nx": np.asarray(nx),
            "field_step": np.asarray(step_index),
        }
        np.savez_compressed(path, **payload)
        print("saved {} ({:.1f}s)".format(path.name, elapsed), flush=True)
        return {
            "gauss_coordinates": payload["gauss_coordinates"],
            "element_mask": payload["element_mask"],
            "det_j": payload["det_j"],
            "peeq": payload["peeq"],
            "elapsed_seconds": elapsed,
            "nx": nx,
        }

    payload = {
        "coordinates": np.asarray(mesh.coordinates, dtype=np.float64),
        "node_mask": geometry["node_mask"].astype(bool),
        "displacement": np.asarray(result["displacement"][-1], dtype=np.float64),
        "elapsed_seconds": np.asarray(elapsed),
        "nx": np.asarray(nx),
        "field_step": np.asarray(step_index),
    }
    np.savez_compressed(path, **payload)
    print("saved {} ({:.1f}s)".format(path.name, elapsed), flush=True)
    return {
        "coordinates": payload["coordinates"],
        "node_mask": payload["node_mask"],
        "displacement": payload["displacement"],
        "elapsed_seconds": elapsed,
        "nx": nx,
    }


def evaluate_peeq_error(coarse, reference, hole_radius, length):
    h_coarse = length / float(coarse["nx"])
    h_ref = length / float(reference["nx"])
    margin = 2.0 * max(h_coarse, h_ref)

    src_coords, src_peeq, _ = flatten_gauss_field(
        coarse["gauss_coordinates"],
        coarse["peeq"],
        coarse["element_mask"],
    )
    ref_coords, ref_peeq, ref_weights = flatten_gauss_field(
        reference["gauss_coordinates"],
        reference["peeq"],
        reference["element_mask"],
        det_j=reference["det_j"],
    )
    query_mask = probe_mask(ref_coords, hole_radius, margin)
    interpolated = interpolate_scalar(src_coords, src_peeq, ref_coords[query_mask])
    return relative_l2_peeq(
        interpolated,
        ref_peeq[query_mask],
        weights=ref_weights[query_mask],
    )


def evaluate_displacement_error(coarse, reference, hole_radius, length):
    h_coarse = length / float(coarse["nx"])
    h_ref = length / float(reference["nx"])
    margin = 2.0 * max(h_coarse, h_ref)

    src_mask = coarse["node_mask"] & probe_mask(
        coarse["coordinates"], hole_radius, margin
    )
    query_mask = reference["node_mask"] & probe_mask(
        reference["coordinates"], hole_radius, margin
    )
    interpolated = interpolate_vector(
        coarse["coordinates"][src_mask],
        coarse["displacement"][src_mask],
        reference["coordinates"][query_mask],
    )
    return relative_l2_displacement(
        interpolated, reference["displacement"][query_mask]
    )


def selected_cases(args):
    if args.cases.strip().lower() == "all":
        return CASES
    wanted = {item.strip() for item in args.cases.split(",") if item.strip()}
    unknown = wanted - {case["key"] for case in CASES}
    if unknown:
        raise ValueError("Unknown --cases entries: {}".format(sorted(unknown)))
    chosen = tuple(case for case in CASES if case["key"] in wanted)
    if not chosen:
        raise ValueError("No cases selected.")
    return chosen


def metric_ylabel(metric, reference_nx, field_step):
    if metric == "peeq":
        step_txt = "Final-step" if field_step < 0 else "Step-{}".format(field_step)
        return r"{} PEEQ relative $L^2$ error vs $N_x={}$".format(
            step_txt, reference_nx
        )
    step_txt = "Final-step" if field_step < 0 else "Step-{}".format(field_step)
    return "Relative Displacement Error vs $N_x={}$".format(reference_nx)


def plot_convergence(
    rows,
    reference_nx,
    output_dir,
    metric,
    field_step,
    mark_nx=100,
    stem_name="fem_mesh_convergence",
):
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "font.size": 11,
            "axes.labelsize": 12,
            "axes.titlesize": 12,
            "legend.fontsize": 10,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
        }
    )
    figure, axis = plt.subplots(figsize=(5.0, 3.8), constrained_layout=True)
    style_by_key = {case["key"]: case for case in CASES}
    error_key = "rel_l2_peeq" if metric == "peeq" else "rel_l2_u"

    for case_key in [case["key"] for case in CASES]:
        case_rows = [row for row in rows if row["case"] == case_key]
        if not case_rows:
            continue
        case_rows = sorted(case_rows, key=lambda row: row["nx"])
        style = style_by_key[case_key]
        nx_values = np.array([row["nx"] for row in case_rows], dtype=float)
        errors = np.array([row[error_key] for row in case_rows], dtype=float)
        axis.loglog(
            nx_values,
            errors,
            color=style["color"],
            marker=style["marker"],
            markersize=6,
            markerfacecolor="white",
            markeredgewidth=1.2,
            linewidth=1.8,
            label=style["label"],
        )

    axis.axhline(
        0.01,
        color="#B22222",
        linestyle=":",
        linewidth=1.0,
        label=r"$1\%$ target",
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
    axis.set_ylabel(metric_ylabel(metric, reference_nx, field_step))
    title_metric = "PEEQ" if metric == "peeq" else r"displacement $|u|$"
    # axis.set_title("FEM spatial mesh convergence ({})".format(title_metric))
    axis.grid(True, which="both", linewidth=0.4, color="#D8D8D8")
    axis.legend(frameon=False, loc="best")

    stem = output_dir / stem_name
    figure.savefig("{}.png".format(stem), dpi=400, bbox_inches="tight", facecolor="white")
    figure.savefig("{}.pdf".format(stem), bbox_inches="tight", facecolor="white")
    figure.savefig("{}.svg".format(stem), bbox_inches="tight", facecolor="white")
    plt.close(figure)
    print("saved {}".format(stem.with_suffix(".png")), flush=True)


def run(args):
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    resolutions = parse_resolutions(args.resolutions)
    if args.reference in resolutions:
        raise ValueError("--reference nx must not appear in --resolutions.")
    cases = selected_cases(args)
    metric = args.metric
    if metric == "peeq":
        stem_name = "fem_mesh_convergence_peeq"
    else:
        if args.field_step < 0:
            stem_name = "fem_mesh_convergence"
        else:
            stem_name = "fem_mesh_convergence_disp_s{:04d}".format(args.field_step)
    if len(cases) == 1:
        stem_name = "{}_{}".format(stem_name, cases[0]["key"])

    error_key = "rel_l2_peeq" if metric == "peeq" else "rel_l2_u"
    rows = []
    for case in cases:
        schedule, material, loading_mode = load_schedule_and_material(
            case["data"], case["trajectory_id"]
        )
        reference = load_or_solve(
            case["key"],
            args.reference,
            schedule,
            material,
            loading_mode,
            args,
            output_dir,
        )
        for nx in resolutions:
            coarse = load_or_solve(
                case["key"],
                nx,
                schedule,
                material,
                loading_mode,
                args,
                output_dir,
            )
            if metric == "peeq":
                rel_l2 = evaluate_peeq_error(
                    coarse, reference, args.hole_radius, args.length
                )
            else:
                rel_l2 = evaluate_displacement_error(
                    coarse, reference, args.hole_radius, args.length
                )
            row = {
                "case": case["key"],
                "label": case["label"],
                "nx": nx,
                "h": args.length / float(nx),
                error_key: rel_l2,
                "reference_nx": args.reference,
                "metric": metric,
                "field_step": (
                    resolve_field_step(schedule, args.field_step)
                    if args.field_step >= 0
                    else -1
                ),
                "coarse_seconds": coarse["elapsed_seconds"],
                "reference_seconds": reference["elapsed_seconds"],
            }
            rows.append(row)
            print(
                "{} nx={}: {}={:.3e}".format(case["key"], nx, error_key, rel_l2),
                flush=True,
            )

    csv_path = output_dir / "{}.csv".format(stem_name)
    with open(csv_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "reference_nx": args.reference,
        "resolutions": resolutions,
        "cases": [case["key"] for case in cases],
        "metric": metric,
        "field_step": args.field_step,
        "hole_radius": args.hole_radius,
        "length": args.length,
        "height": args.height,
        "rows": rows,
    }
    json_path = output_dir / "{}.json".format(stem_name)
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("saved {}".format(csv_path), flush=True)
    print("saved {}".format(json_path), flush=True)

    plot_convergence(
        rows,
        args.reference,
        output_dir,
        metric,
        args.field_step,
        mark_nx=args.mark_nx,
        stem_name=stem_name,
    )

    for case in cases:
        case_rows = sorted(
            [row for row in rows if row["case"] == case["key"]],
            key=lambda row: row["nx"],
        )
        for row in case_rows:
            print(
                "{} @ nx={}: {}={:.3e} (vs nx={})".format(
                    case["label"],
                    row["nx"],
                    error_key,
                    row[error_key],
                    args.reference,
                ),
                flush=True,
            )
        below = [row for row in case_rows if row[error_key] <= 0.01]
        if below:
            print(
                "{} reaches <=1% {} error by nx>={}".format(
                    case["label"], metric, below[0]["nx"]
                ),
                flush=True,
            )
        else:
            print(
                "{} stays above 1% {} error up to nx={}".format(
                    case["label"], metric, case_rows[-1]["nx"]
                ),
                flush=True,
            )


def parse_args():
    parser = argparse.ArgumentParser(
        description="FEM spatial mesh convergence for the three plasticity load paths."
    )
    parser.add_argument(
        "--metric",
        choices=("peeq", "displacement"),
        default="displacement",
        help="Field used for relative L2 error.",
    )
    parser.add_argument(
        "--field-step",
        type=int,
        default=-1,
        help="Discrete load-step index for the field (default: final for peeq, 20 for displacement). Use -1 for final.",
    )
    parser.add_argument(
        "--resolutions",
        default="25,50,75,100,150,200,300,400",
        help="Comma-separated coarse Nx=Ny values to test.",
    )
    parser.add_argument(
        "--reference",
        type=int,
        default=500,
        help="Fine reference Nx=Ny.",
    )
    parser.add_argument(
        "--cases",
        default="all",
        help="Comma-separated case keys, or 'all'. "
        "Keys: nonproportional,loading_unloading,cycling.",
    )
    parser.add_argument("--length", type=float, default=4.0)
    parser.add_argument("--height", type=float, default=4.0)
    parser.add_argument("--hole-radius", type=float, default=0.65)
    parser.add_argument("--max-iterations", type=int, default=25)
    parser.add_argument("--max-substep-depth", type=int, default=5)
    parser.add_argument("--tolerance", type=float, default=1e-7)
    parser.add_argument(
        "--mark-nx",
        type=int,
        default=100,
        help="Vertical marker for the current production resolution.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("fem_mesh_convergence_results"),
    )
    parser.add_argument(
        "--recompute",
        action="store_true",
        help="Ignore cached per-resolution FEM solutions.",
    )
    args = parser.parse_args()
    if args.field_step is None:
        args.field_step = 20 if args.metric == "displacement" else -1
    return args


if __name__ == "__main__":
    run(parse_args())
