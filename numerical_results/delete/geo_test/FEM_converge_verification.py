
# fem_resolution_convergence.py
import argparse
import csv
import time
from pathlib import Path

import numpy as np
from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator

from fem import solve_trajectory
from geometry import (
    build_center_circle_geometry,
    build_grf_geometry,
    build_quarter_circle_geometry,
    make_background_mesh,
    make_load_path,
)
from mechanics import Material


def voigt_inner(a, b):
    return (
        a[..., 0] * b[..., 0]
        + a[..., 1] * b[..., 1]
        + a[..., 2] * b[..., 2]
        + 2.0 * a[..., 3] * b[..., 3]
    )


def von_mises(stress):
    stress = np.asarray(stress)
    dev = stress.copy()
    dev[..., :3] -= stress[..., :3].mean(axis=-1, keepdims=True)
    return np.sqrt(np.maximum(1.5 * voigt_inner(dev, dev), 0.0))


def relative_l2(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-12))


def interpolate_to(points, values, query_points):
    points = np.asarray(points, dtype=np.float64)
    query_points = np.asarray(query_points, dtype=np.float64)
    values = np.asarray(values, dtype=np.float64)

    trailing_shape = values.shape[1:]
    flat_values = values.reshape(len(points), -1)
    out = np.empty((len(query_points), flat_values.shape[1]), dtype=np.float64)

    for j in range(flat_values.shape[1]):
        linear = LinearNDInterpolator(points, flat_values[:, j], fill_value=np.nan)
        nearest = NearestNDInterpolator(points, flat_values[:, j])

        y = linear(query_points)
        bad = ~np.isfinite(y)
        if np.any(bad):
            y[bad] = nearest(query_points[bad])
        out[:, j] = y

    return out.reshape((len(query_points),) + trailing_shape)


def build_geometry(mesh, args):
    if args.geometry_type == "quarter_circle":
        return build_quarter_circle_geometry(
            mesh, args.length, args.height, args.hole_radius
        )
    if args.geometry_type == "circle":
        return build_center_circle_geometry(
            mesh, args.length, args.height, args.hole_radius
        )
    if args.geometry_type == "grf":
        return build_grf_geometry(
            mesh, np.random.default_rng(args.seed), args.length, args.height
        )
    raise ValueError(args.geometry_type)


def make_probe_points(args):
    xs = np.linspace(0.0, args.length, args.probe_grid)
    ys = np.linspace(0.0, args.height, args.probe_grid)
    xx, yy = np.meshgrid(xs, ys, indexing="xy")
    points = np.stack([xx.ravel(), yy.ravel()], axis=-1)

    margin = args.probe_margin
    if args.geometry_type == "quarter_circle":
        keep = np.linalg.norm(points, axis=1) >= args.hole_radius + margin
    elif args.geometry_type == "circle":
        center = np.array([args.length / 2.0, args.height / 2.0])
        keep = np.linalg.norm(points - center, axis=1) >= args.hole_radius + margin
    else:
        keep = np.ones(len(points), dtype=bool)

    return points[keep]


def solve_resolution(resolution, schedule, material, args):
    t0 = time.perf_counter()

    mesh = make_background_mesh(resolution, resolution, args.length, args.height)
    geometry = build_geometry(mesh, args)
    result = solve_trajectory(
        mesh,
        {
            "element_mask": geometry["element_mask"],
            "node_mask": geometry["node_mask"],
        },
        schedule,
        material,
        max_iterations=args.max_iterations,
        tolerance=args.tolerance,
        max_substep_depth=args.max_substep_depth,
        length=args.length,
        height=args.height,
        loading_mode=args.loading_mode,
    )

    return {
        "resolution": resolution,
        "mesh": mesh,
        "geometry": geometry,
        "result": result,
        "elapsed_s": time.perf_counter() - t0,
    }


def fields_on_probes(solution, probe_points, step):
    mesh = solution["mesh"]
    geometry = solution["geometry"]
    result = solution["result"]

    node_mask = geometry["node_mask"]
    elem_mask = geometry["element_mask"]

    node_points = mesh.coordinates[node_mask]
    disp_values = result["displacement"][step, node_mask]

    gp_points = mesh.gauss_coordinates[elem_mask].reshape(-1, 2)
    stress_values = result["stress"][step, elem_mask].reshape(-1, 4)
    peeq_values = result["peeq"][step, elem_mask].reshape(-1)

    return {
        "displacement": interpolate_to(node_points, disp_values, probe_points),
        "von_mises": interpolate_to(gp_points, von_mises(stress_values), probe_points),
        "peeq": interpolate_to(gp_points, peeq_values, probe_points),
        "reaction": result["reaction"][step],
    }


def observed_order(prev_row, row, key):
    e0 = prev_row[key]
    e1 = row[key]
    if e0 <= 0.0 or e1 <= 0.0:
        return np.nan
    h0 = 1.0 / prev_row["resolution"]
    h1 = 1.0 / row["resolution"]
    return float(np.log(e0 / e1) / np.log(h0 / h1))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--min-resolution", type=int, default=30)
    parser.add_argument("--max-resolution", type=int, default=100)
    parser.add_argument("--resolution-step", type=int, default=10)
    parser.add_argument("--reference-resolution", type=int, default=100)

    parser.add_argument(
        "--path-type",
        choices=(
            "nonproportional",
            "loading_unloading",
            "cycling",
            "open_cycling",
        ),
        default="cycling",
    )
    parser.add_argument(
        "--loading-mode",
        choices=("displacement", "force"),
        default="displacement",
    )
    parser.add_argument("--force-scale", type=float, default=250.0)
    parser.add_argument(
        "--geometry-type",
        choices=("quarter_circle", "circle", "grf"),
        default="quarter_circle",
    )

    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--compare-step", type=int, default=-1)
    parser.add_argument("--probe-grid", type=int, default=151)
    parser.add_argument("--probe-margin", type=float, default=0.04)

    parser.add_argument("--length", type=float, default=4.0)
    parser.add_argument("--height", type=float, default=4.0)
    parser.add_argument("--hole-radius", type=float, default=0.65)

    parser.add_argument("--young", type=float, default=1000.0)
    parser.add_argument("--poisson", type=float, default=0.3)
    parser.add_argument("--yield-stress", type=float, default=50.0)
    parser.add_argument("--isotropic-hardening", type=float, default=500.0)
    parser.add_argument("--kinematic-hardening", type=float, default=500.0)

    parser.add_argument("--max-iterations", type=int, default=25)
    parser.add_argument("--max-substep-depth", type=int, default=5)
    parser.add_argument("--tolerance", type=float, default=1e-7)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--output", default="fem_resolution_convergence.csv")
    args = parser.parse_args()

    resolutions = list(
        range(args.min_resolution, args.max_resolution + 1, args.resolution_step)
    )
    if args.reference_resolution not in resolutions:
        resolutions.append(args.reference_resolution)
        resolutions = sorted(set(resolutions))

    rng = np.random.default_rng(args.seed)
    schedule = make_load_path(args.path_type, rng, args.steps)
    if args.loading_mode == "force":
        schedule = schedule * args.force_scale

    material = Material(
        young=args.young,
        poisson=args.poisson,
        yield_stress=args.yield_stress,
        isotropic_hardening=args.isotropic_hardening,
        kinematic_hardening=args.kinematic_hardening,
    )

    probe_points = make_probe_points(args)
    solutions = {}

    for res in resolutions:
        print(f"Solving FEM resolution {res}x{res} ...", flush=True)
        solutions[res] = solve_resolution(res, schedule, material, args)

    ref = solutions[args.reference_resolution]
    step = args.compare_step
    if step < 0:
        step = len(ref["result"]["displacement"]) + step

    ref_fields = fields_on_probes(ref, probe_points, step)

    rows = []
    for res in resolutions:
        sol = solutions[res]
        fields = fields_on_probes(sol, probe_points, step)
        conv = sol["result"]["convergence"]

        row = {
            "resolution": res,
            "h": 1.0 / res,
            "step": step,
            "displacement_rel_l2": relative_l2(
                fields["displacement"], ref_fields["displacement"]
            ),
            "von_mises_rel_l2": relative_l2(
                fields["von_mises"], ref_fields["von_mises"]
            ),
            "peeq_rel_l2": relative_l2(fields["peeq"], ref_fields["peeq"]),
            "reaction_rel_l2": relative_l2(fields["reaction"], ref_fields["reaction"]),
            "max_newton_iterations": float(np.max(conv[:, 0])),
            "max_substeps": float(np.max(conv[:, 1])),
            "max_residual": float(np.max(conv[:, 2])),
            "elapsed_s": sol["elapsed_s"],
        }
        rows.append(row)

    for i, row in enumerate(rows):
        if i == 0:
            row["disp_order"] = np.nan
            row["mises_order"] = np.nan
            row["peeq_order"] = np.nan
        else:
            prev = rows[i - 1]
            row["disp_order"] = observed_order(prev, row, "displacement_rel_l2")
            row["mises_order"] = observed_order(prev, row, "von_mises_rel_l2")
            row["peeq_order"] = observed_order(prev, row, "peeq_rel_l2")

    output = Path(args.output)
    with output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    header = (
        "res   disp_err     mises_err    peeq_err     react_err    "
        "p_disp  p_mises p_peeq  max_res"
    )
    print("\n" + header)
    print("-" * len(header))
    for row in rows:
        print(
            f"{row['resolution']:3d}  "
            f"{row['displacement_rel_l2']:.3e}  "
            f"{row['von_mises_rel_l2']:.3e}  "
            f"{row['peeq_rel_l2']:.3e}  "
            f"{row['reaction_rel_l2']:.3e}  "
            f"{row['disp_order']:6.2f}  "
            f"{row['mises_order']:7.2f}  "
            f"{row['peeq_order']:6.2f}  "
            f"{row['max_residual']:.3e}"
        )

    non_ref = [r for r in rows if r["resolution"] != args.reference_resolution]
    ok_newton = all(r["max_residual"] <= 10.0 * args.tolerance for r in rows)
    disp_decreases = all(
        non_ref[i + 1]["displacement_rel_l2"] <= non_ref[i]["displacement_rel_l2"]
        for i in range(len(non_ref) - 1)
    )

    print(f"\nSaved: {output}")
    print(f"Newton solved all resolutions: {ok_newton}")
    print(f"Displacement error monotonically decreases to reference: {disp_decreases}")


if __name__ == "__main__":
    main()
