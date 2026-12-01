import argparse
import csv
import os
import subprocess
import sys


def positive_int(value):
    value = int(value)
    if value < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return value


def run(cmd):
    print("\n$ " + " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def read_csv_by_step(path):
    if not os.path.exists(path):
        return {}
    with open(path, newline="") as f:
        return {int(row["step"]): row for row in csv.DictReader(f)}


def write_step_statistics(path, comparison_csv, fem_time_csv, dem_time_csv):
    comparison = read_csv_by_step(comparison_csv)
    fem_times = read_csv_by_step(fem_time_csv)
    dem_times = read_csv_by_step(dem_time_csv)
    steps = sorted(set(comparison) | set(fem_times) | set(dem_times))
    if not steps:
        return

    rows = []
    for step in steps:
        cmp_row = comparison.get(step, {})
        fem_row = fem_times.get(step, {})
        dem_row = dem_times.get(step, {})
        rows.append({
            "step": step,
            "applied_disp": fem_row.get("applied_disp", dem_row.get("applied_disp", "")),
            "relative_error_u_magnitude": cmp_row.get("U_magnitude_rel_l1", ""),
            "relative_error_sigma_mise": cmp_row.get("Mises_rel_l1", ""),
            "relative_error_epbar_p": cmp_row.get("PEEQ_rel_l1", ""),
            "relative_error_q_mise": cmp_row.get("Q_mises_rel_l1", ""),
            "fem_constitutive_time_s": fem_row.get("fem_constitutive_time_s", ""),
            "fem_equilibrium_time_s": fem_row.get("fem_equilibrium_time_s", ""),
            "dem_constitutive_time_s": dem_row.get("dem_constitutive_time_s", ""),
            "dem_equilibrium_time_s": dem_row.get("dem_equilibrium_time_s", ""),
        })

    output_dir = os.path.dirname(path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print("\nStep statistics table: " + path)


def default_plate_schedule(steps_per_segment=2):
    points = [0.0]
    segments = [(0.0, 3.0), (3.0, -3.0), (-3.0, 3.0), (3.0, 0.0)]
    for start, end in segments:
        step = (end - start) / float(steps_per_segment)
        points.extend([start + step * i for i in range(1, steps_per_segment + 1)])
    return points


def parse_args():
    parser = argparse.ArgumentParser(description="Run the 2D plate-with-hole DEM/FEM validation example.")
    parser.add_argument("--outdir", default="./Example2", help="Directory for DEM input and output.")
    parser.add_argument("--fem-check-dir", default="./Example2_FEM_Check")
    parser.add_argument("--nx", type=int, default=100)
    parser.add_argument("--ny", type=int, default=100)
    parser.add_argument("--hole-radius", type=float, default=0.65)
    parser.add_argument("--law", choices=["isotropic", "kinematic", "mixed"], default="mixed")
    parser.add_argument("--hardening-modulus", type=float, default=500.0)
    parser.add_argument("--isotropic-hardening-modulus", type=float, default=500)
    parser.add_argument("--kinematic-hardening-modulus", type=float, default=500)
    parser.add_argument("--hardening-model", choices=["linear", "nonlinear"], default="linear")
    parser.add_argument("--saturation-stress", type=float, default=500.0)
    parser.add_argument("--saturation-rate", type=float, default=1.0)
    parser.add_argument("--return-mapping-iterations", type=int, default=20)
    parser.add_argument("--disp-schedule", nargs="+", type=float, default=None)
    parser.add_argument(
        "--steps-per-segment",
        type=positive_int,
        default=10,
        help="Load increments per path segment; default 2 gives 8 total steps.",
    )
    parser.add_argument("--dem-neurons", type=int, default=40)
    parser.add_argument("--dem-lbfgs-iterations", type=int, default=20)
    parser.add_argument("--resume-dem", action="store_true")
    parser.add_argument("--force-rerun-dem", action="store_true")
    parser.add_argument("--skip-dem", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    py = sys.executable
    disp_schedule = args.disp_schedule or default_plate_schedule(args.steps_per_segment)
    schedule = ["{:.12g}".format(v) for v in disp_schedule]
    mesh_args = [
        "--nx", str(args.nx),
        "--ny", str(args.ny),
        "--hole-radius", str(args.hole_radius),
        "--law", args.law,
        "--hardening", str(args.hardening_modulus),
        "--hardening-model", args.hardening_model,
        "--saturation-stress", str(args.saturation_stress),
        "--saturation-rate", str(args.saturation_rate),
        "--return-mapping-iterations", str(args.return_mapping_iterations),
        "--disp-schedule", *schedule,
    ]
    if args.isotropic_hardening_modulus is not None:
        mesh_args.extend(["--isotropic-hardening-modulus", str(args.isotropic_hardening_modulus)])
    if args.kinematic_hardening_modulus is not None:
        mesh_args.extend(["--kinematic-hardening-modulus", str(args.kinematic_hardening_modulus)])

    run([py, "FEM_J2_Validation.py", "--outdir", args.outdir, *mesh_args]) # 运行fem获得结果

    if not args.skip_dem:
        run([
            py, "Plasticity_DEM_GPU.py",
            "--base", args.outdir,
            "--hardening", args.law,
            "--hardening-modulus", str(args.hardening_modulus),
            "--hardening-model", args.hardening_model,
            "--saturation-stress", str(args.saturation_stress),
            "--saturation-rate", str(args.saturation_rate),
            "--newton-iterations", str(args.return_mapping_iterations),
            *(["--isotropic-hardening-modulus", str(args.isotropic_hardening_modulus)]
              if args.isotropic_hardening_modulus is not None else []),
            *(["--kinematic-hardening-modulus", str(args.kinematic_hardening_modulus)]
              if args.kinematic_hardening_modulus is not None else []),
            "--no-reference",
            "--disp-schedule", *schedule,
            "--neurons", str(args.dem_neurons),
            "--lbfgs-iterations", str(args.dem_lbfgs_iterations),
        ] + (["--resume"] if args.resume_dem else []) + (["--force-rerun"] if args.force_rerun_dem else [])) # Run the DEM solver with the same parameters as the FEM solver, and save the DEM results in the same directory.

        dem_pattern = os.path.join(args.outdir, "Step{step}Results.vtk")
        if not os.path.exists(os.path.join(args.outdir, "Step1Results.vtk")):
            dem_pattern = os.path.join(args.outdir, "Step{step}Results.npz")
        run([
            py, "FEM_J2_Validation.py",
            "--outdir", args.fem_check_dir,
            "--dem-vtk-pattern", dem_pattern,
            *mesh_args,
        ]) # fem_check_dir是专门用来存放fem检查结果的目录，里面会有一个fem_dem_comparison.csv文件，记录了每个步骤fem和dem的结果对比数据。
        print("\nComparison table: " + os.path.join(args.fem_check_dir, "fem_dem_comparison.csv"))
        write_step_statistics(
            os.path.join(args.fem_check_dir, "step_statistics.csv"),
            os.path.join(args.fem_check_dir, "fem_dem_comparison.csv"),
            os.path.join(args.fem_check_dir, "fem_stress_strain.csv"),
            os.path.join(args.outdir, "dem_timing.csv"),
        )


if __name__ == "__main__":
    main()
