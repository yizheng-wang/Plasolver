"""Measure prediction wall time and add it to matched historical Newton logs.

All timings are per complete trajectory, with batch size one. Prediction uses
the original predict_trajectory path, including physics updates and CPU outputs.
This is a reconstruction from two runs, not a fresh full-solver benchmark.
"""

import argparse
import csv
import hashlib
import json
import platform
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import h5py
import numpy as np
import torch

from data import TrajectoryStore
from evaluate import relative_l2
from neural_fem_warm_start import load_model_bundle, timed_predict_trajectory
from summarize_solver_iterations import CASE_DIRECTORIES, summarize_case, write_csv


def file_metadata(path):
    stat = path.stat()
    return {
        "path": str(path),
        "bytes": stat.st_size,
        "modified_utc": datetime.fromtimestamp(stat.st_mtime, timezone.utc).isoformat(),
    }


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def mean_std(values):
    values = np.asarray(values, dtype=np.float64)
    return float(values.mean()), float(values.std(ddof=1)) if len(values) > 1 else 0.0


def read_historical_case(root, case, limit, audit_tolerance):
    directory = CASE_DIRECTORIES[case]
    # Recheck every step against both the trajectory and aggregate summaries.
    validated, _, _ = summarize_case(root, case, directory, audit_tolerance)
    summaries = []
    for path in sorted((root / directory).glob("geometry_*/summary.json")):
        summary = json.loads(path.read_text(encoding="utf-8"))
        if summary["strategies"]["neural"]["excluded_final_step_count"] or summary["strategies"]["fem"]["excluded_final_step_count"]:
            raise ValueError("Historical times must include the full trajectory: {}".format(path))
        with path.with_name("step_statistics.csv").open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        neural_rows = sorted((row for row in rows if row["strategy"] == "neural"), key=lambda row: int(row["step"]))
        summary["initial_errors"] = np.array([float(row["initial_displacement_rel_l2"]) for row in neural_rows])
        summaries.append(summary)
    if limit:
        summaries = summaries[:limit]
    checkpoints = {str((root / row["checkpoint"]).resolve()) for row in summaries}
    if len(checkpoints) != 1:
        raise ValueError("Expected one checkpoint per case, found {}".format(checkpoints))
    return summaries, Path(checkpoints.pop()), validated


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", nargs="+", choices=tuple(CASE_DIRECTORIES), default=list(CASE_DIRECTORIES))
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--limit", type=int, default=0, help="Limit trajectories per case; 0 uses all matched trajectories.")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--resume", action="store_true", help="Keep completed cases and restart the interrupted case.")
    parser.add_argument("--require-prediction-match", action="store_true", help="Stop if historical initial-error values fail the numerical audit.")
    parser.add_argument("--audit-tolerance", type=float, default=1e-5)
    parser.add_argument("--output-dir", type=Path, default=Path("runs/iteration_counts/with_prediction"))
    args = parser.parse_args()
    if args.repeats < 1 or args.warmup < 1 or args.limit < 0 or args.audit_tolerance <= 0:
        parser.error("repeats, warmup and audit-tolerance must be positive; limit must be nonnegative")
    if len(set(args.cases)) != len(args.cases):
        parser.error("--cases must not contain duplicates")
    root = Path(__file__).resolve().parent
    output = root / args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    device = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")
    manifest = {
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "arguments": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "environment": {
            "python": sys.version,
            "python_executable": sys.executable,
            "platform": platform.platform(),
            "processor": platform.processor(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "torch_cuda": torch.version.cuda,
            "device": str(device),
            "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "torch_cpu_threads": torch.get_num_threads(),
            "torch_interop_threads": torch.get_num_interop_threads(),
            "torch_float32_matmul_precision": torch.get_float32_matmul_precision(),
        },
        "definitions": {
            "prediction_seconds": "perf_counter around timed_predict_trajectory with CUDA synchronization before and after. Includes per-trajectory schedule input, batch preparation, CPU/GPU transfers, all 40 network and physics updates, and all CPU output arrays. Geometry metadata is cached as in evaluate_one_record; model is preloaded. Batch size one; original no_grad prediction path.",
            "warmup": "Full trajectory predictions run before measured repeats, excluded from steady-state prediction statistics and saved separately.",
            "combined_seconds": "For EACH matched trajectory, mean of repeated prediction measurements PLUS that trajectory's historical neural-initialized Newton seconds. FEM is the historical zero-initial-guess Newton seconds. No training time, one-time model loading, warmup, plots or result-file writing included.",
            "standard_deviation": "Sample standard deviation across matched trajectory totals after averaging the prediction repeats per trajectory. Component standard deviations are not added.",
            "speedup": "sum(historical FEM Newton seconds) / sum(measured mean prediction seconds + historical neural Newton seconds)",
            "limitation": "Prediction timings are new; Newton timings come from earlier logs whose machine/runtime metadata were not recorded. Combined totals are reconstructed component timings, NOT single-run end-to-end measurements or a rerun of convergence tests.",
            "checkpoint_validation": "Current predictions' per-step relative displacement errors are audited against stored neural initial errors (rtol=1e-3, atol=1e-6). Differences are saved, not silently discarded. Historical checkpoint hashes/runtime settings are unavailable, so this audit is not proof of identical historical predictions. Use --require-prediction-match to require numerical agreement. Nonfinite predictions or mismatched step counts always stop the benchmark.",
        },
        "source_sha256": {path.name: sha256(path) for path in sorted(root.glob("*.py"))},
        "cases": [],
    }
    manifest_path = output / "benchmark_metadata.json"
    summary_rows, trajectory_rows = [], []
    sample_path = output / "inference_samples.csv"
    completed_cases = set()
    sample_mode = "w"
    if args.resume:
        previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        for key in ("cases", "repeats", "warmup", "limit", "cpu", "audit_tolerance"):
            if previous["arguments"][key] != manifest["arguments"][key]:
                raise ValueError("Resume arguments differ: {}".format(key))
        if previous["environment"] != manifest["environment"]:
            raise ValueError("Resume environment differs from the original measurements")
        for name, digest in previous["source_sha256"].items():
            if name != Path(__file__).name and manifest["source_sha256"].get(name) != digest:
                raise ValueError("Prediction/solver source changed before resume: {}".format(name))
        previous.setdefault("resume_history", []).append({
            "resumed_utc": manifest["started_utc"],
            "benchmark_script_sha256": manifest["source_sha256"][Path(__file__).name],
            "require_prediction_match": args.require_prediction_match,
        })
        previous["definitions"]["checkpoint_validation"] = manifest["definitions"]["checkpoint_validation"]
        manifest = previous
        completed_cases = {entry["case"] for entry in manifest["cases"]}
        summary_rows = [entry["summary"] for entry in manifest["cases"]]
        with (output / "per_trajectory_wall_clock.csv").open(newline="", encoding="utf-8-sig") as handle:
            trajectory_rows = list(csv.DictReader(handle))
        for row in trajectory_rows:
            # Earlier strict checking completed these cases without a mismatch.
            row.setdefault("initial_error_audit_passed", True)
            row.setdefault("initial_error_audit_mismatched_steps", 0)
        with sample_path.open(newline="", encoding="utf-8-sig") as handle:
            old_samples = list(csv.DictReader(handle))
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        backup = output / ("inference_samples_before_resume_{}.csv".format(stamp))
        shutil.copy2(sample_path, backup)
        retained = [row for row in old_samples if row["case"] in completed_cases]
        if not retained:
            raise ValueError("No completed case measurements to resume")
        write_csv(sample_path, retained)
        sample_mode = "a"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    with sample_path.open(sample_mode, newline="", encoding="utf-8-sig") as sample_file:
        sample_writer = csv.DictWriter(sample_file, fieldnames=["case", "trajectory_id", "repeat", "loading_steps", "prediction_seconds"])
        if sample_mode == "w":
            sample_writer.writeheader()
        for case in args.cases:
            if case in completed_cases:
                print("Keeping completed measurements for {}".format(case), flush=True)
                continue
            histories, checkpoint, validated = read_historical_case(root, case, args.limit, args.audit_tolerance)
            data_path = root / "data/100" / ("displacement_{}_plasticity.h5".format(case))
            setup_started = time.perf_counter()
            store = TrajectoryStore(data_path)
            record_map = {record.trajectory_id: record for record in store.records}
            records = [record_map[row["trajectory_id"]] for row in histories]
            bundle = load_model_bundle(checkpoint, store, device)
            # evaluate_one_record also loads geometry before calling prediction.
            for record in records:
                store.geometry(record.geometry_id)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            setup_seconds = time.perf_counter() - setup_started
            case_metadata = {
                "case": case,
                "trajectory_count": len(histories),
                "checkpoint": {**file_metadata(checkpoint), "sha256": sha256(checkpoint)},
                "dataset": file_metadata(data_path),
                "historical_aggregate": {**file_metadata(root / CASE_DIRECTORIES[case] / "aggregate_summary.json"), "sha256": sha256(root / CASE_DIRECTORIES[case] / "aggregate_summary.json")},
                "model_and_store_setup_seconds": setup_seconds,
                "warmup_seconds": [],
                "historical_error_audit": {name: stats["steps_above_audit_tolerance"] for name, stats in validated["warm_start_benchmark"].items()},
                "historical_error_audit_trajectory_count": validated["trajectory_count"],
                "audit_tolerance": args.audit_tolerance,
            }
            print("{}: {} trajectories, {} repeats, {} warmups on {}".format(case, len(records), args.repeats, args.warmup, device), flush=True)
            for _ in range(args.warmup):
                prediction, _, _, seconds = timed_predict_trajectory(store, records[0], checkpoint, device, bundle)
                case_metadata["warmup_seconds"].append(seconds)
                del prediction
            measurements = np.empty((len(records), args.repeats), dtype=np.float64)
            validation_differences = np.empty(len(records), dtype=np.float64)
            validation_mismatches = np.zeros(len(records), dtype=np.int64)
            for repeat in range(args.repeats):
                for index, (record, history) in enumerate(zip(records, histories)):
                    prediction, _, _, seconds = timed_predict_trajectory(store, record, checkpoint, device, bundle)
                    steps = len(prediction["displacement"]) - 1
                    if steps != len(history["initial_errors"]):
                        raise ValueError("Step count does not match historical trajectory: {}".format(record.trajectory_id))
                    measurements[index, repeat] = seconds
                    sample_writer.writerow({"case": case, "trajectory_id": record.trajectory_id, "repeat": repeat + 1, "loading_steps": steps, "prediction_seconds": seconds})
                    sample_file.flush()
                    if repeat == 0:
                        # Validate outside the timing interval and only once per record.
                        with h5py.File(data_path, "r") as handle:
                            reference = handle["trajectories"][record.trajectory_id]["displacement"][...]
                        mask = np.broadcast_to(store.geometry(record.geometry_id)["node_mask"][:, None], reference.shape[1:])
                        errors = np.array([relative_l2(prediction["displacement"][step], reference[step], mask) for step in range(1, steps + 1)])
                        if not np.isfinite(errors).all():
                            raise ValueError("Nonfinite prediction error: {}".format(record.trajectory_id))
                        matches = np.isclose(errors, history["initial_errors"], rtol=1e-3, atol=1e-6)
                        validation_mismatches[index] = np.count_nonzero(~matches)
                        if not matches.all():
                            detail = {
                                "trajectory_id": record.trajectory_id,
                                "steps": [
                                    {"step": int(step + 1), "historical_initial_error": float(history["initial_errors"][step]), "current_initial_error": float(errors[step])}
                                    for step in np.flatnonzero(~matches)
                                ],
                                "max_absolute_error_difference": float(np.abs(errors - history["initial_errors"]).max()),
                            }
                            case_metadata.setdefault("initial_error_audit_differences", []).append(detail)
                            print("Initial-error audit difference: {} ({} of {} steps)".format(record.trajectory_id, np.count_nonzero(~matches), steps), flush=True)
                            if args.require_prediction_match:
                                raise ValueError("Prediction differs from stored initial errors: {}".format(detail))
                        validation_differences[index] = np.abs(errors - history["initial_errors"]).max()
                        del reference
                    del prediction
                    if (index + 1) % 10 == 0 or index + 1 == len(records):
                        print("{} repeat {}/{}: {}/{} trajectories, latest {:.4f} s".format(case, repeat + 1, args.repeats, index + 1, len(records), seconds), flush=True)
            prediction_seconds = measurements.mean(axis=1)
            fem_seconds = np.array([history["strategies"]["fem"]["total_seconds"] for history in histories])
            neural_seconds = np.array([history["strategies"]["neural"]["total_seconds"] for history in histories])
            combined = prediction_seconds + neural_seconds
            for index, history in enumerate(histories):
                trajectory_rows.append({
                    "case": case,
                    "trajectory_id": history["trajectory_id"],
                    "loading_steps": len(history["initial_errors"]),
                    "prediction_repeats": args.repeats,
                    "prediction_mean_seconds": prediction_seconds[index],
                    "prediction_repeat_std_seconds": mean_std(measurements[index])[1],
                    "historical_fem_newton_seconds": fem_seconds[index],
                    "historical_plasolver_newton_seconds": neural_seconds[index],
                    "plasolver_prediction_plus_newton_seconds": combined[index],
                    "time_reduction_percent": 100 * (1 - combined[index] / fem_seconds[index]),
                    "speedup_including_prediction": fem_seconds[index] / combined[index],
                    "max_initial_error_difference": validation_differences[index],
                    "initial_error_audit_passed": bool(validation_mismatches[index] == 0),
                    "initial_error_audit_mismatched_steps": int(validation_mismatches[index]),
                })
            row = {"case": case, "trajectory_count": len(histories), "loading_steps": len(histories[0]["initial_errors"]), "prediction_repeats": args.repeats}
            for prefix, values in (("fem", fem_seconds), ("prediction", prediction_seconds), ("newton_correction", neural_seconds), ("prediction_plus_newton", combined)):
                row[prefix + "_mean_seconds"], row[prefix + "_std_seconds"] = mean_std(values)
            row["time_reduction_percent"] = 100 * (1 - combined.sum() / fem_seconds.sum())
            row["speedup_including_prediction"] = fem_seconds.sum() / combined.sum()
            row["timing_basis"] = "new synchronized prediction measurement + matched historical Newton time"
            summary_rows.append(row)
            case_metadata["max_initial_error_difference"] = float(validation_differences.max())
            case_metadata["initial_error_audit_mismatched_trajectories"] = int(np.count_nonzero(validation_mismatches))
            case_metadata["initial_error_audit_mismatched_steps"] = int(validation_mismatches.sum())
            case_metadata["mean_prediction_seconds_by_repeat"] = measurements.mean(axis=0).tolist()
            case_metadata["summary"] = row
            manifest["cases"].append(case_metadata)
            manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
            write_csv(output / "wall_clock_with_prediction.csv", summary_rows)
            write_csv(output / "per_trajectory_wall_clock.csv", trajectory_rows)
            print(json.dumps(row), flush=True)
            del bundle, store
            if device.type == "cuda":
                torch.cuda.empty_cache()
    manifest["completed_utc"] = datetime.now(timezone.utc).isoformat()
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("Saved timing results to {}".format(output), flush=True)


if __name__ == "__main__":
    main()
