"""Benchmark DEM vs FEM total wall time across mesh resolutions.

Caches per-resolution timing CSVs under --outdir so later plotting can
reuse completed runs without re-solving.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
    }
)

ROOT = Path(__file__).resolve().parent
DEFAULT_OUT = ROOT / "resolution_timing"
DEFAULT_RESOLUTIONS = (50, 100, 150, 200, 300, 400)


def default_plate_schedule(steps_per_segment=2):
    points = [0.0]
    segments = [(0.0, 3.0), (3.0, -3.0), (-3.0, 3.0), (3.0, 0.0)]
    for start, end in segments:
        step = (end - start) / float(steps_per_segment)
        points.extend([start + step * i for i in range(1, steps_per_segment + 1)])
    return points


def run(cmd, cwd=None):
    print("\n$ " + " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, cwd=cwd)


def sum_csv_column(path, column):
    path = Path(path)
    if not path.exists():
        return None
    with open(path, newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows or column not in rows[0]:
        return None
    return float(sum(float(row[column]) for row in rows))


def mesh_stats(nx, ny, hole_radius=0.65, lx=4.0, ly=4.0):
    from FEM_J2_Validation import make_plate_hole_mesh

    points, cells = make_plate_hole_mesh(nx, ny, lx, ly, hole_radius)
    return len(points), len(cells), 2 * len(points)


def case_dir(outdir, nx):
    return Path(outdir) / "nx_{:04d}".format(nx)


def summary_path(outdir):
    return Path(outdir) / "resolution_timing_summary.csv"


def load_summary(path):
    path = Path(path)
    if not path.exists():
        return []
    with open(path, newline="") as handle:
        return list(csv.DictReader(handle))


def write_summary(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print("Saved {}".format(path), flush=True)


def case_complete(directory, n_steps, skip_dem):
    directory = Path(directory)
    fem_csv = directory / "fem" / "fem_stress_strain.csv"
    if not fem_csv.exists():
        return False
    fem_rows = sum(1 for _ in open(fem_csv)) - 1
    if fem_rows < n_steps:
        return False
    if skip_dem:
        return True
    dem_csv = directory / "dem" / "dem_timing.csv"
    if not dem_csv.exists():
        return False
    dem_rows = sum(1 for _ in open(dem_csv)) - 1
    return dem_rows >= n_steps


def run_resolution(nx, args, schedule):
    directory = case_dir(args.outdir, nx)
    fem_dir = directory / "fem"
    dem_dir = directory / "dem"
    fem_dir.mkdir(parents=True, exist_ok=True)
    dem_dir.mkdir(parents=True, exist_ok=True)

    n_nodes, n_elems, n_dofs = mesh_stats(nx, nx, args.hole_radius)
    schedule_text = ["{:.12g}".format(v) for v in schedule]
    meta = {
        "nx": nx,
        "ny": nx,
        "n_nodes": n_nodes,
        "n_elements": n_elems,
        "n_dofs": n_dofs,
        "n_steps": len(schedule) - 1,
        "steps_per_segment": args.steps_per_segment,
        "dem_neurons": args.dem_neurons,
        "dem_lbfgs_iterations": args.dem_lbfgs_iterations,
        "dem_lbfgs_max_iter": args.dem_lbfgs_max_iter,
    }
    with open(directory / "meta.json", "w", encoding="utf-8") as handle:
        json.dump(meta, handle, indent=2)
        handle.write("\n")

    py = sys.executable
    mesh_args = [
        "--nx",
        str(nx),
        "--ny",
        str(nx),
        "--hole-radius",
        str(args.hole_radius),
        "--law",
        "mixed",
        "--hardening",
        "500",
        "--isotropic-hardening-modulus",
        "500",
        "--kinematic-hardening-modulus",
        "500",
        "--disp-schedule",
        *schedule_text,
    ]

    if args.force_rerun or not (fem_dir / "fem_stress_strain.csv").exists():
        run(
            [
                py,
                str(ROOT / "FEM_J2_Validation.py"),
                "--outdir",
                str(fem_dir),
                *mesh_args,
            ],
            cwd=str(ROOT),
        )
    else:
        print("Reuse FEM timing in {}".format(fem_dir), flush=True)

    # DEM needs Hole.inp; copy/write via FEM outdir already wrote it in fem_dir.
    # DEM solver expects Hole.inp in --base.
    hole_src = fem_dir / "Hole.inp"
    hole_dst = dem_dir / "Hole.inp"
    if hole_src.exists():
        hole_dst.write_bytes(hole_src.read_bytes())

    dem_done = (dem_dir / "dem_timing.csv").exists() and (
        sum(1 for _ in open(dem_dir / "dem_timing.csv")) - 1
    ) >= (len(schedule) - 1)
    if not args.skip_dem and (args.force_rerun or not dem_done):
        run(
            [
                py,
                str(ROOT / "Plasticity_DEM_GPU.py"),
                "--base",
                str(dem_dir),
                "--hardening",
                "mixed",
                "--hardening-modulus",
                "500",
                "--isotropic-hardening-modulus",
                "500",
                "--kinematic-hardening-modulus",
                "500",
                "--no-reference",
                "--disp-schedule",
                *schedule_text,
                "--neurons",
                str(args.dem_neurons),
                "--lbfgs-iterations",
                str(args.dem_lbfgs_iterations),
                "--lbfgs-max-iter",
                str(args.dem_lbfgs_max_iter),
            ]
            + (["--force-rerun"] if args.force_rerun else [])
            + (["--resume"] if args.resume_dem and not args.force_rerun else []),
            cwd=str(ROOT),
        )
    elif args.skip_dem:
        print("Skip DEM for nx={}".format(nx), flush=True)
    else:
        print("Reuse DEM timing in {}".format(dem_dir), flush=True)

    fem_total = sum_csv_column(fem_dir / "fem_stress_strain.csv", "fem_total_time_s")
    dem_total = sum_csv_column(dem_dir / "dem_timing.csv", "dem_total_time_s")
    fem_eq = sum_csv_column(fem_dir / "fem_stress_strain.csv", "fem_equilibrium_time_s")
    dem_eq = sum_csv_column(dem_dir / "dem_timing.csv", "dem_equilibrium_time_s")
    fem_const = sum_csv_column(
        fem_dir / "fem_stress_strain.csv", "fem_constitutive_time_s"
    )
    dem_const = sum_csv_column(dem_dir / "dem_timing.csv", "dem_constitutive_time_s")

    row = {
        "nx": nx,
        "n_nodes": n_nodes,
        "n_elements": n_elems,
        "n_dofs": n_dofs,
        "n_steps": len(schedule) - 1,
        "fem_total_time_s": "" if fem_total is None else "{:.6f}".format(fem_total),
        "dem_total_time_s": "" if dem_total is None else "{:.6f}".format(dem_total),
        "fem_equilibrium_time_s": "" if fem_eq is None else "{:.6f}".format(fem_eq),
        "dem_equilibrium_time_s": "" if dem_eq is None else "{:.6f}".format(dem_eq),
        "fem_constitutive_time_s": ""
        if fem_const is None
        else "{:.6f}".format(fem_const),
        "dem_constitutive_time_s": ""
        if dem_const is None
        else "{:.6f}".format(dem_const),
        "ratio_dem_to_fem": "",
        "speedup_dem_over_fem": "",
    }
    if fem_total is not None and dem_total is not None and dem_total > 0:
        row["ratio_dem_to_fem"] = "{:.6f}".format(dem_total / fem_total)
        row["speedup_dem_over_fem"] = "{:.6f}".format(fem_total / dem_total)
    return row


def collect_summary(outdir, resolutions, n_steps):
    rows = []
    for nx in resolutions:
        directory = case_dir(outdir, nx)
        meta_path = directory / "meta.json"
        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        else:
            try:
                n_nodes, n_elems, n_dofs = mesh_stats(nx, nx)
            except Exception:
                continue
            meta = {
                "n_nodes": n_nodes,
                "n_elements": n_elems,
                "n_dofs": n_dofs,
            }
        fem_total = sum_csv_column(
            directory / "fem" / "fem_stress_strain.csv", "fem_total_time_s"
        )
        dem_total = sum_csv_column(directory / "dem" / "dem_timing.csv", "dem_total_time_s")
        if fem_total is None and dem_total is None:
            continue
        fem_eq = sum_csv_column(
            directory / "fem" / "fem_stress_strain.csv", "fem_equilibrium_time_s"
        )
        dem_eq = sum_csv_column(
            directory / "dem" / "dem_timing.csv", "dem_equilibrium_time_s"
        )
        fem_const = sum_csv_column(
            directory / "fem" / "fem_stress_strain.csv", "fem_constitutive_time_s"
        )
        dem_const = sum_csv_column(
            directory / "dem" / "dem_timing.csv", "dem_constitutive_time_s"
        )
        row = {
            "nx": nx,
            "n_nodes": meta.get("n_nodes", ""),
            "n_elements": meta.get("n_elements", ""),
            "n_dofs": meta.get("n_dofs", ""),
            "n_steps": n_steps,
            "fem_total_time_s": "" if fem_total is None else "{:.6f}".format(fem_total),
            "dem_total_time_s": "" if dem_total is None else "{:.6f}".format(dem_total),
            "fem_equilibrium_time_s": "" if fem_eq is None else "{:.6f}".format(fem_eq),
            "dem_equilibrium_time_s": "" if dem_eq is None else "{:.6f}".format(dem_eq),
            "fem_constitutive_time_s": ""
            if fem_const is None
            else "{:.6f}".format(fem_const),
            "dem_constitutive_time_s": ""
            if dem_const is None
            else "{:.6f}".format(dem_const),
            "ratio_dem_to_fem": "",
            "speedup_dem_over_fem": "",
        }
        if fem_total is not None and dem_total is not None and dem_total > 0:
            row["ratio_dem_to_fem"] = "{:.6f}".format(dem_total / fem_total)
            row["speedup_dem_over_fem"] = "{:.6f}".format(fem_total / dem_total)
        rows.append(row)
    return rows


def plot_timing(rows, output_path):
    parsed = []
    for row in rows:
        if row.get("fem_total_time_s") in ("", None):
            continue
        dem = (
            None
            if row.get("dem_total_time_s") in ("", None)
            else float(row["dem_total_time_s"])
        )
        fem = float(row["fem_total_time_s"])
        parsed.append(
            {
                "nx": int(row["nx"]),
                "n_dofs": int(float(row["n_dofs"])),
                "fem": fem,
                "dem": dem,
                "ratio": None if dem is None or fem <= 0 else dem / fem,
            }
        )
    if not parsed:
        print("No timing rows to plot.", flush=True)
        return

    parsed.sort(key=lambda item: item["nx"])
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 2.7), constrained_layout=True)

    nx = [item["nx"] for item in parsed]
    fem = [item["fem"] for item in parsed]
    dem_x = [item["nx"] for item in parsed if item["dem"] is not None]
    dem_y = [item["dem"] for item in parsed if item["dem"] is not None]
    ratio_x = [item["nx"] for item in parsed if item["ratio"] is not None]
    ratio_y = [item["ratio"] for item in parsed if item["ratio"] is not None]

    axes[0].plot(nx, fem, "o-", color="#2E4057", label="FEM", linewidth=1.6, markersize=4)
    if dem_y:
        axes[0].plot(
            dem_x, dem_y, "s-", color="#C84C3A", label="DEM", linewidth=1.6, markersize=4
        )
    axes[0].set_xlabel("Mesh resolution $n_x$")
    axes[0].set_ylabel("Total time (s)")
    axes[0].set_title("Total solve time vs resolution")
    axes[0].grid(True, alpha=0.35, linewidth=0.5)
    axes[0].legend(frameon=False)

    dofs = [item["n_dofs"] for item in parsed]
    axes[1].plot(dofs, fem, "o-", color="#2E4057", label="FEM", linewidth=1.6, markersize=4)
    if dem_y:
        dem_dofs = [item["n_dofs"] for item in parsed if item["dem"] is not None]
        axes[1].plot(
            dem_dofs,
            dem_y,
            "s-",
            color="#C84C3A",
            label="DEM",
            linewidth=1.6,
            markersize=4,
        )
    axes[1].set_xlabel("Number of DOFs")
    axes[1].set_ylabel("Total time (s)")
    axes[1].set_title("Total solve time vs DOFs")
    axes[1].set_xscale("log")
    axes[1].set_yscale("log")
    axes[1].grid(True, which="both", alpha=0.35, linewidth=0.5)
    axes[1].legend(frameon=False)

    if ratio_y:
        axes[2].plot(
            ratio_x,
            ratio_y,
            "D-",
            color="#6F4E7C",
            linewidth=1.6,
            markersize=4,
            label="DEM / FEM",
        )
        axes[2].axhline(1.0, color="#3A7D44", linestyle="--", linewidth=1.0, label="Parity")
        axes[2].set_xlabel("Mesh resolution $n_x$")
        axes[2].set_ylabel("Time ratio DEM/FEM")
        axes[2].set_title("Relative cost vs resolution")
        axes[2].set_yscale("log")
        axes[2].grid(True, which="both", alpha=0.35, linewidth=0.5)
        axes[2].legend(frameon=False)

    # Mark crossover if DEM becomes faster.
    for item in parsed:
        if item["dem"] is not None and item["dem"] < item["fem"]:
            for axis in axes[:2]:
                axis.axvline(
                    item["nx"] if axis is axes[0] else item["n_dofs"],
                    color="#3A7D44",
                    linestyle="--",
                    linewidth=0.9,
                    alpha=0.8,
                )
            break

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    for suffix in (".png", ".pdf", ".svg"):
        fig.savefig(output_path.with_suffix(suffix), dpi=400, bbox_inches="tight")
    fig.savefig(output_path.with_suffix(".tiff"), dpi=600, bbox_inches="tight")
    plt.close(fig)
    print("Saved {}".format(output_path.with_suffix(".png")), flush=True)


def plot_timing_vs_dofs(rows, output_path):
    """Plot absolute and relative DEM/FEM cost against the same DOF axis."""
    parsed = []
    for row in rows:
        if row.get("fem_total_time_s") in ("", None):
            continue
        dem = (
            None
            if row.get("dem_total_time_s") in ("", None)
            else float(row["dem_total_time_s"])
        )
        fem = float(row["fem_total_time_s"])
        parsed.append(
            {
                "nx": int(row["nx"]),
                "n_dofs": int(float(row["n_dofs"])),
                "fem": fem,
                "dem": dem,
                "ratio": None if dem is None or fem <= 0 else dem / fem,
            }
        )
    if not parsed:
        print("No timing rows to plot.", flush=True)
        return

    parsed.sort(key=lambda item: item["n_dofs"])
    dofs = [item["n_dofs"] for item in parsed]
    fem = [item["fem"] for item in parsed]
    dem_dofs = [item["n_dofs"] for item in parsed if item["dem"] is not None]
    dem = [item["dem"] for item in parsed if item["dem"] is not None]
    ratio_dofs = [item["n_dofs"] for item in parsed if item["ratio"] is not None]
    ratios = [item["ratio"] for item in parsed if item["ratio"] is not None]

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), constrained_layout=True)

    axes[0].plot(
        dofs, fem, "o-", color="#2E4057", label="FEM", linewidth=1.6, markersize=4
    )
    if dem:
        axes[0].plot(
            dem_dofs,
            dem,
            "s-",
            color="#C84C3A",
            label="DEM",
            linewidth=1.6,
            markersize=4,
        )
    axes[0].set_xlabel("Number of DOFs")
    axes[0].set_ylabel("Total time (s)")
    axes[0].set_title("Total solve time vs DOFs")
    axes[0].set_xscale("log")
    axes[0].set_yscale("log")
    axes[0].grid(True, which="both", alpha=0.35, linewidth=0.5)
    axes[0].legend()

    if ratios:
        axes[1].plot(
            ratio_dofs,
            ratios,
            "D-",
            color="#6F4E7C",
            linewidth=1.6,
            markersize=4,
            label="DEM / FEM",
        )
    axes[1].axhline(
        1.0, color="#3A7D44", linestyle="--", linewidth=1.0, label="Parity"
    )
    axes[1].set_xlabel("Number of DOFs")
    axes[1].set_ylabel("Time ratio DEM/FEM")
    axes[1].set_title("Relative cost vs DOFs")
    axes[1].set_xscale("log")
    axes[1].set_yscale("log")
    axes[1].grid(True, which="both", alpha=0.35, linewidth=0.5)
    axes[1].legend()

    crossover = next(
        (item for item in parsed if item["dem"] is not None and item["dem"] < item["fem"]),
        None,
    )
    if crossover is not None:
        for axis in axes:
            axis.axvline(
                crossover["n_dofs"],
                color="#3A7D44",
                linestyle="--",
                linewidth=0.9,
                alpha=0.8,
            )

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    for suffix in (".png", ".pdf", ".svg"):
        fig.savefig(output_path.with_suffix(suffix), dpi=400, bbox_inches="tight")
    fig.savefig(output_path.with_suffix(".tiff"), dpi=600, bbox_inches="tight")
    plt.close(fig)
    print("Saved {}".format(output_path.with_suffix(".png")), flush=True)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Sweep DEM/FEM total time across mesh resolutions."
    )
    parser.add_argument("--outdir", default=str(DEFAULT_OUT))
    parser.add_argument(
        "--resolutions",
        type=int,
        nargs="+",
        default=list(DEFAULT_RESOLUTIONS),
    )
    parser.add_argument(
        "--steps-per-segment",
        type=int,
        default=2,
        help="Load increments per path segment; 2 gives 8 total steps.",
    )
    parser.add_argument("--hole-radius", type=float, default=0.65)
    parser.add_argument("--dem-neurons", type=int, default=40)
    parser.add_argument("--dem-lbfgs-iterations", type=int, default=1)
    parser.add_argument("--dem-lbfgs-max-iter", type=int, default=200)
    parser.add_argument("--skip-dem", action="store_true")
    parser.add_argument("--resume-dem", action="store_true")
    parser.add_argument("--force-rerun", action="store_true")
    parser.add_argument("--plot-only", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    schedule = default_plate_schedule(args.steps_per_segment)
    n_steps = len(schedule) - 1
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    if not args.plot_only:
        rows = []
        for nx in args.resolutions:
            print("\n======== resolution nx={} ========".format(nx), flush=True)
            if (
                case_complete(case_dir(outdir, nx), n_steps, args.skip_dem)
                and not args.force_rerun
            ):
                print("Case complete; collecting cached timing.", flush=True)
            row = run_resolution(nx, args, schedule)
            rows.append(row)
            write_summary(summary_path(outdir), rows)
    else:
        rows = collect_summary(outdir, args.resolutions, n_steps)
        write_summary(summary_path(outdir), rows)

    rows = collect_summary(outdir, args.resolutions, n_steps)
    write_summary(summary_path(outdir), rows)
    plot_timing(rows, outdir / "dem_fem_total_time_vs_resolution")
    print("Done. Summary:", summary_path(outdir), flush=True)


if __name__ == "__main__":
    main()
