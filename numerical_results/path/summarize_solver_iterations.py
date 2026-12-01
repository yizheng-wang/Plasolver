"""Summarize recorded FEM/Newton counts, wall times, and Plasolver forwards.

The original HDF5 FEM solver and the warm-start benchmark use different
initial guesses and stopping rules, so their counters are reported separately.
The error threshold is an audit threshold; historical run arguments were not
saved in the warm-start summaries. No solver or model is rerun here.
Recorded wall times cover newton_from_initial_guess calls only; neural
inference, model/data loading, output assembly, and plotting are not timed.
"""

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import h5py
import numpy as np


CASE_DIRECTORIES = {
    "cycling": "warm_start_results_cycling",
    "loading_unloading": "warm_start_results_unload",
    "nonproportional": "warm_start_results_nonproportion",
}


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def count_statistics(per_trajectory):
    counts = np.stack(per_trajectory).astype(np.int64)
    totals = counts.sum(axis=1)
    return {
        "trajectory_count": len(counts),
        "loading_steps_per_trajectory": counts.shape[1],
        "total_load_steps": int(counts.size),
        "total_iterations": int(counts.sum()),
        "mean_iterations_per_step": float(counts.mean()),
        "mean_total_per_trajectory": float(totals.mean()),
        "std_total_per_trajectory": float(totals.std(ddof=1)) if len(totals) > 1 else 0.0,
        "min_iterations_per_step": int(counts.min()),
        "max_iterations_per_step": int(counts.max()),
        "iteration_histogram": dict(sorted(Counter(counts.ravel().tolist()).items())),
    }


def time_statistics(per_trajectory):
    seconds = np.stack(per_trajectory).astype(np.float64)
    totals = seconds.sum(axis=1)
    return {
        "total_seconds_all_trajectories": float(totals.sum()),
        "mean_seconds_per_step": float(seconds.mean()),
        "mean_total_seconds_per_trajectory": float(totals.mean()),
        "std_total_seconds_per_trajectory": float(totals.std(ddof=1)) if len(totals) > 1 else 0.0,
    }


def summarize_case(root, case, directory, threshold):
    folder = root / directory
    summary_paths = sorted(folder.glob("geometry_*/summary.json"))
    if not summary_paths:
        raise ValueError("No trajectory summaries in {}".format(folder))
    aggregate = json.loads((folder / "aggregate_summary.json").read_text(encoding="utf-8"))
    aggregate_rows = {row["trajectory_id"]: row for row in aggregate["per_case"]}
    assert len(aggregate_rows) == aggregate["n_cases"] == len(summary_paths)

    counts = {name: [] for name in ("fem", "neural")}
    times = {name: [] for name in counts}
    errors = {name: [] for name in counts}
    ids = []
    trajectory_rows = []
    step_groups = defaultdict(list)
    for path in summary_paths:
        summary = json.loads(path.read_text(encoding="utf-8"))
        trajectory_id = summary["trajectory_id"]
        assert trajectory_id == path.parent.name and trajectory_id not in ids
        ids.append(trajectory_id)
        with path.with_name("step_statistics.csv").open(newline="", encoding="utf-8") as handle:
            raw = list(csv.DictReader(handle))
        keys = [(row["strategy"], int(row["step"])) for row in raw]
        assert len(set(keys)) == len(keys)
        for name in counts:
            rows = sorted(
                (row for row in raw if row["strategy"] == name and row["included_in_summary"].lower() == "true"),
                key=lambda row: int(row["step"]),
            )
            expected = summary["strategies"][name]
            assert [int(row["step"]) for row in rows] == list(range(1, expected["statistics_step_count"] + 1))
            iterations = np.array([int(row["iterations"]) for row in rows])
            seconds = np.array([float(row["seconds"]) for row in rows])
            final_errors = np.array([float(row["refined_displacement_rel_l2"]) for row in rows])
            assert (iterations >= 0).all() and np.isfinite(final_errors).all()
            assert (final_errors >= 0).all()
            assert np.isfinite(seconds).all() and (seconds > 0).all()
            assert iterations.sum() == expected["total_iterations"]
            assert np.isclose(iterations.mean(), expected["mean_iterations"])
            assert np.isclose(seconds.sum(), expected["total_seconds"], rtol=1e-10, atol=1e-8)
            assert np.isclose(seconds.mean(), expected["mean_seconds"], rtol=1e-10, atol=1e-8)
            prefix = "plasolver" if name == "neural" else name
            assert iterations.sum() == aggregate_rows[trajectory_id][prefix + "_total_iterations"]
            assert np.isclose(seconds.sum(), aggregate_rows[trajectory_id][prefix + "_total_seconds"], rtol=1e-10, atol=1e-8)
            counts[name].append(iterations)
            times[name].append(seconds)
            errors[name].append(final_errors)
            trajectory_rows.append({
                "case": case,
                "source": directory,
                "trajectory_id": trajectory_id,
                "method": "plasolver_plus_newton" if name == "neural" else "zero_initial_guess_fem",
                "loading_steps": len(rows),
                "newton_iterations": int(iterations.sum()),
                "mean_iterations_per_step": float(iterations.mean()),
                "newton_wall_seconds": float(seconds.sum()),
                "mean_newton_wall_seconds_per_step": float(seconds.mean()),
                "steps_above_audit_tolerance": int(np.count_nonzero(final_errors > threshold)),
            })
            for row in rows:
                step_groups[(name, int(row["step"]))].append(row)

    warm = {}
    for name in counts:
        warm[name] = count_statistics(counts[name])
        warm[name]["newton_wall_clock"] = time_statistics(times[name])
        values = np.stack(errors[name])
        iterations = np.stack(counts[name])
        above = values > threshold
        warm[name].update({
            "steps_above_audit_tolerance": int(above.sum()),
            "steps_at_five_iterations": int((iterations == 5).sum()),
            "steps_above_tolerance_at_five_iterations": int((above & (iterations == 5)).sum()),
            "above_tolerance_by_load_step": {
                str(step + 1): int(value) for step, value in enumerate(above.sum(axis=0)) if value
            },
        })
        prefix = "plasolver" if name == "neural" else name
        recorded = aggregate["statistics"][prefix + "_total_iterations"]
        assert np.isclose(warm[name]["mean_total_per_trajectory"], recorded["mean"])
        assert np.isclose(warm[name]["std_total_per_trajectory"], recorded["std"])
        recorded_time = aggregate["statistics"][prefix + "_total_seconds"]
        measured = warm[name]["newton_wall_clock"]
        assert recorded_time["count"] == len(ids)
        assert np.isclose(measured["mean_total_seconds_per_trajectory"], recorded_time["mean"], rtol=1e-10, atol=1e-8)
        assert np.isclose(measured["std_total_seconds_per_trajectory"], recorded_time["std"], rtol=1e-10, atol=1e-8)
    reduction = 1.0 - warm["neural"]["total_iterations"] / warm["fem"]["total_iterations"]
    fem_seconds = np.stack(times["fem"]).sum(axis=1)
    neural_seconds = np.stack(times["neural"]).sum(axis=1)

    data_path = root / "data" / "100" / "displacement_{}_plasticity.h5".format(case)
    with h5py.File(data_path, "r") as handle:
        config = json.loads(handle.attrs["config_json"])
        convergence = np.stack([handle["trajectories"][key]["convergence"][...] for key in ids])
    assert convergence.shape[1:] == (config["steps"], 3)
    assert np.isfinite(convergence).all()
    assert np.equal(convergence[:, :, :2], np.floor(convergence[:, :, :2])).all()
    original = count_statistics(convergence[:, :, 0])
    original.update({
        "data_path": str(data_path.relative_to(root)),
        "dataset_residual_tolerance": config["tolerance"],
        "dataset_max_iterations": config["max_iterations"],
        "steps_with_subdivision": int(np.count_nonzero(convergence[:, :, 1] > 1)),
        "max_recorded_residual": float(convergence[:, :, 2].max()),
    })
    for trajectory_id, values in zip(ids, convergence):
        trajectory_rows.append({
            "case": case,
            "source": str(data_path.relative_to(root)),
            "trajectory_id": trajectory_id,
            "method": "original_fem_recorded_loop_count",
            "loading_steps": len(values),
            "newton_iterations": int(values[:, 0].sum()),
            "mean_iterations_per_step": float(values[:, 0].mean()),
            "newton_wall_seconds": "",
            "mean_newton_wall_seconds_per_step": "",
            "steps_above_audit_tolerance": "",
        })

    step_rows = []
    for (name, step), rows in sorted(step_groups.items()):
        values = np.array([int(row["iterations"]) for row in rows])
        seconds = np.array([float(row["seconds"]) for row in rows])
        step_rows.append({
            "case": case,
            "method": "plasolver_plus_newton" if name == "neural" else "zero_initial_guess_fem",
            "load_step": step,
            "trajectory_count": len(rows),
            "mean_newton_iterations": float(values.mean()),
            "std_newton_iterations": float(values.std(ddof=1)),
            "mean_newton_wall_seconds": float(seconds.mean()),
            "std_newton_wall_seconds": float(seconds.std(ddof=1)),
            "steps_above_audit_tolerance": sum(float(row["refined_displacement_rel_l2"]) > threshold for row in rows),
        })
    return {
        "case": case,
        "source_directory": directory,
        "trajectory_count": len(ids),
        "loading_steps": original["loading_steps_per_trajectory"],
        "original_fem": original,
        "warm_start_benchmark": warm,
        "pooled_newton_iteration_reduction": reduction,
        "mean_per_trajectory_reduction": float(aggregate["statistics"]["iteration_reduction_fraction"]["mean"]),
        "newton_wall_clock_comparison": {
            "pooled_time_reduction_fraction": float(1.0 - neural_seconds.sum() / fem_seconds.sum()),
            "pooled_speedup": float(fem_seconds.sum() / neural_seconds.sum()),
            "mean_per_trajectory_time_reduction_fraction": float((1.0 - neural_seconds / fem_seconds).mean()),
            "end_to_end_wall_seconds": None,
            "inference_wall_seconds": None,
        },
        "pure_plasolver": {
            "count_basis": "code-derived: one model call per load step in evaluate.py predict()",
            "newton_iterations_per_step": 0,
            "network_forwards_per_step": 1,
            "network_forwards_per_trajectory": original["loading_steps_per_trajectory"],
            "wall_seconds": None,
            "wall_seconds_basis": "Not measured in these historical logs; zero Newton iterations does not mean zero inference time.",
        },
    }, trajectory_rows, step_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("runs/iteration_counts"))
    parser.add_argument("--audit-tolerance", type=float, default=1e-5)
    args = parser.parse_args()
    if args.audit_tolerance <= 0:
        parser.error("--audit-tolerance must be positive")
    root = Path(__file__).resolve().parent
    output = root / args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    cases, trajectory_rows, step_rows = [], [], []
    for case, directory in CASE_DIRECTORIES.items():
        result, trajectories, steps = summarize_case(root, case, directory, args.audit_tolerance)
        cases.append(result)
        trajectory_rows.extend(trajectories)
        step_rows.extend(steps)
    payload = {
        "audit_tolerance": args.audit_tolerance,
        "scope": "All 100 trajectories in each warm-start directory; all 40 recorded load steps, including the final step. Original FEM counts use matching trajectory IDs.",
        "definitions": {
            "original_fem": "HDF5 convergence[:,0]: Newton loop counter; can include the final residual check. Previous displacement is the next initial guess; residual-based stopping.",
            "warm_start_fem": "Zero displacement initial guess at each load step; Newton updates with FEM-label displacement error stopping.",
            "warm_start_plasolver": "Network displacement initial guess at each load step; reported Newton counts exclude network forward calls.",
            "audit": "Errors checked against the supplied threshold (default 1e-5). Historical run arguments and explicit convergence flags are absent from CSV; current script defaults are a 1e-5 target and a 5-update cap.",
            "reduction": "1 - summed Plasolver-initialized Newton counts / summed zero-initialized FEM Newton counts; not a wall-clock speedup.",
            "wall_clock": "Historical time.perf_counter durations of newton_from_initial_guess, summed over recorded steps. Excludes neural trajectory inference, model/data loading, initial-guess preparation, output assembly, file writing and plotting. This is Newton-stage wall time, not end-to-end runtime.",
            "wall_clock_standard_deviation": "Sample standard deviation (ddof=1) of total Newton-stage seconds across trajectories; not repeated timing measurements of one trajectory.",
            "wall_clock_reduction": "1 - sum(neural Newton-stage seconds) / sum(zero-initial-guess FEM Newton-stage seconds). Speedup is the reciprocal runtime ratio; does not include unrecorded inference cost.",
        },
        "cases": cases,
    }
    (output / "iteration_summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    write_csv(output / "per_trajectory_counts.csv", trajectory_rows)
    write_csv(output / "per_step_counts.csv", step_rows)
    timing_rows = []
    for result in cases:
        benchmark = result["warm_start_benchmark"]
        fem_time = benchmark["fem"]["newton_wall_clock"]
        neural_time = benchmark["neural"]["newton_wall_clock"]
        comparison = result["newton_wall_clock_comparison"]
        timing_rows.append({
            "case": result["case"],
            "trajectory_count": result["trajectory_count"],
            "loading_steps_per_trajectory": benchmark["fem"]["loading_steps_per_trajectory"],
            "timing_scope": "newton_from_initial_guess calls only; excludes neural inference",
            "fem_newton_mean_seconds": fem_time["mean_total_seconds_per_trajectory"],
            "fem_newton_std_seconds": fem_time["std_total_seconds_per_trajectory"],
            "plasolver_newton_mean_seconds": neural_time["mean_total_seconds_per_trajectory"],
            "plasolver_newton_std_seconds": neural_time["std_total_seconds_per_trajectory"],
            "time_reduction_percent": 100 * comparison["pooled_time_reduction_fraction"],
            "newton_stage_speedup": comparison["pooled_speedup"],
            "fem_steps_above_audit_tolerance": benchmark["fem"]["steps_above_audit_tolerance"],
            "plasolver_steps_above_audit_tolerance": benchmark["neural"]["steps_above_audit_tolerance"],
            "audit_tolerance": args.audit_tolerance,
            "pure_plasolver_inference_seconds": "",
            "plasolver_plus_newton_end_to_end_seconds": "",
        })
    write_csv(output / "wall_clock_summary.csv", timing_rows)
    for result in cases:
        benchmark = result["warm_start_benchmark"]
        print(json.dumps({
            "case": result["case"],
            "original_fem_mean_total": result["original_fem"]["mean_total_per_trajectory"],
            "zero_initial_fem_mean_total": benchmark["fem"]["mean_total_per_trajectory"],
            "plasolver_newton_mean_total": benchmark["neural"]["mean_total_per_trajectory"],
            "pooled_reduction_percent": 100 * result["pooled_newton_iteration_reduction"],
            "wall_clock": next(row for row in timing_rows if row["case"] == result["case"]),
            "fem_above_tolerance": benchmark["fem"]["steps_above_audit_tolerance"],
            "plasolver_above_tolerance": benchmark["neural"]["steps_above_audit_tolerance"],
            "all_above_tolerance_at_five": all(stats["steps_above_audit_tolerance"] == stats["steps_above_tolerance_at_five_iterations"] for stats in benchmark.values()),
        }))
    print("Saved verified iteration counts and Newton wall times to {}".format(output))


if __name__ == "__main__":
    main()
