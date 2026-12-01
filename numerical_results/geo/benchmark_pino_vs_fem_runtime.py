"""Benchmark Transolver-PINO vs FEM wall time on full 40-step trajectories.

For each sampled case (default 10):
  1. Time one Transolver rollout (model + incremental plasticity update).
  2. Re-solve the same geometry/load path with the FEM Newton solver.

Hyperparameters are taken from the checkpoint / dataset generation defaults
and written next to the timing tables.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import time
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import torch

from data import TrajectoryStore
from evaluate import model_from_config, predict
from fem import solve_trajectory
from geometry import MeshData
from mechanics import Material
from physics import IncrementalPlasticity


DEFAULT_FEM_HYPERPARAMS = {
    "max_iterations": 25,
    "tolerance": 1e-7,
    "max_substep_depth": 5,
}


def summarize(values):
    data = np.asarray(values, dtype=np.float64)
    if data.size == 0:
        raise ValueError("Empty timing list.")
    return {
        "count": int(data.size),
        "mean": float(data.mean()),
        "std": float(data.std(ddof=1)) if data.size > 1 else 0.0,
        "min": float(data.min()),
        "max": float(data.max()),
        "total": float(data.sum()),
    }


def load_schedule(store, record):
    fields = store.fem_fields(record)
    if "load_schedule" in fields:
        return np.asarray(fields["load_schedule"], dtype=np.float64)
    if record.loading_mode == "force" and "force_schedule" in fields:
        return np.asarray(fields["force_schedule"], dtype=np.float64)
    return np.asarray(fields["displacement_schedule"], dtype=np.float64)


def load_bundle(checkpoint_path, store, device):
    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False,
    )
    model = model_from_config(checkpoint["model_config"]).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    material = Material(**checkpoint["material"])
    physics = IncrementalPlasticity(
        store.mesh,
        material,
        checkpoint.get("length", 4.0),
        checkpoint.get("height", 4.0),
    ).to(device)
    return {
        "checkpoint": checkpoint,
        "model": model,
        "physics": physics,
        "material": material,
        "displacement_mode": checkpoint.get("displacement_mode") or "incremental",
        "boundary_ansatz": checkpoint.get("boundary_ansatz", "direct"),
        "loading_mode": checkpoint.get(
            "loading_mode",
            getattr(store, "loading_mode", "displacement"),
        ),
        "length": float(checkpoint.get("length", 4.0)),
        "height": float(checkpoint.get("height", 4.0)),
    }


def sync_device(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def time_pino(bundle, store, record, device, repeats):
    batch = store.physics_batch([record], device)
    samples = []
    with torch.no_grad():
        for _ in range(repeats):
            sync_device(device)
            started = time.perf_counter()
            prediction = predict(
                bundle["model"],
                bundle["physics"],
                batch,
                bundle["displacement_mode"],
                bundle["boundary_ansatz"],
                bundle["loading_mode"],
            )
            sync_device(device)
            samples.append(time.perf_counter() - started)
    n_steps = int(len(prediction["displacement"]) - 1)
    return float(np.mean(samples)), samples, n_steps


def time_fem(mesh, geometry, schedule, material, args, loading_mode, length, height):
    started = time.perf_counter()
    result = solve_trajectory(
        mesh,
        geometry,
        schedule,
        material,
        args.max_iterations,
        args.tolerance,
        args.max_substep_depth,
        length,
        height,
        loading_mode,
    )
    elapsed = time.perf_counter() - started
    n_steps = int(len(result["displacement"]) - 1)
    newton_iters = float(np.sum(result["convergence"][:, 0]))
    return elapsed, n_steps, newton_iters


def collect_hyperparams(bundle, args, store, device):
    checkpoint = bundle["checkpoint"]
    return {
        "device": str(device),
        "data": str(args.data),
        "checkpoint": str(args.checkpoint),
        "n_cases": int(args.n_cases),
        "pino_repeats": int(args.pino_repeats),
        "warmup": int(args.warmup),
        "model_config": dict(checkpoint.get("model_config", {})),
        "material": {
            key: float(value) for key, value in checkpoint["material"].items()
        },
        "length": bundle["length"],
        "height": bundle["height"],
        "loading_mode": bundle["loading_mode"],
        "displacement_mode": bundle["displacement_mode"],
        "boundary_ansatz": bundle["boundary_ansatz"],
        "training_mode": checkpoint.get("training_mode"),
        "evaluation_step": checkpoint.get("evaluation_step"),
        "mesh_nodes": int(len(store.mesh["coordinates"])),
        "mesh_elements": int(len(store.mesh["connectivity"])),
        "fem": {
            "max_iterations": int(args.max_iterations),
            "tolerance": float(args.tolerance),
            "max_substep_depth": int(args.max_substep_depth),
        },
    }


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def print_hyperparams(hyperparams):
    model = hyperparams["model_config"]
    fem = hyperparams["fem"]
    print("=== Hyperparameters ===", flush=True)
    print(
        "Transolver: hidden_dim={hidden_dim}, layers={layers}, heads={heads}, "
        "slice_num={slice_num}, mlp_ratio={mlp_ratio}, dropout={dropout}, "
        "feature_dim={feature_dim}".format(**model),
        flush=True,
    )
    print(
        "Rollout: loading_mode={loading_mode}, displacement_mode={displacement_mode}, "
        "boundary_ansatz={boundary_ansatz}".format(**hyperparams),
        flush=True,
    )
    print(
        "FEM: max_iterations={max_iterations}, tolerance={tolerance}, "
        "max_substep_depth={max_substep_depth}".format(**fem),
        flush=True,
    )
    print(
        "Mesh: nodes={}, elements={}, device={}".format(
            hyperparams["mesh_nodes"],
            hyperparams["mesh_elements"],
            hyperparams["device"],
        ),
        flush=True,
    )


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Compare Transolver-PINO vs FEM wall-clock time on N full trajectories "
            "(default: 10 cases x 40 load steps)."
        )
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("data") / "100" / "displacement_cycling_plasticity.h5",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=(
            Path("runs")
            / "transolver_pino_material_nodes"
            / "100"
            / "displacement_cycling_plasticity"
            / "checkpoint_latest.pt"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("figures") / "runtime_pino_vs_fem",
    )
    parser.add_argument(
        "--n-cases",
        type=int,
        default=10,
        help="Number of trajectories to time. Default 10.",
    )
    parser.add_argument(
        "--start-index",
        type=int,
        default=0,
        help="First trajectory index in the HDF5 record list.",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=1,
        help="Number of discarded PINO warm-up rollouts before timing.",
    )
    parser.add_argument(
        "--pino-repeats",
        type=int,
        default=3,
        help="Timed PINO repeats per case; report the mean.",
    )
    parser.add_argument(
        "--max-iterations",
        type=int,
        default=DEFAULT_FEM_HYPERPARAMS["max_iterations"],
    )
    parser.add_argument(
        "--tolerance",
        type=float,
        default=DEFAULT_FEM_HYPERPARAMS["tolerance"],
    )
    parser.add_argument(
        "--max-substep-depth",
        type=int,
        default=DEFAULT_FEM_HYPERPARAMS["max_substep_depth"],
    )
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument(
        "--skip-fem",
        action="store_true",
        help="Only time Transolver (skip FEM re-solve).",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    if args.n_cases < 1:
        raise ValueError("--n-cases must be at least 1.")
    if args.pino_repeats < 1:
        raise ValueError("--pino-repeats must be at least 1.")

    device = torch.device(
        "cpu" if args.cpu or not torch.cuda.is_available() else "cuda"
    )
    store = TrajectoryStore(args.data)
    end = args.start_index + args.n_cases
    if end > len(store.records):
        raise ValueError(
            "Requested trajectories [{}:{}] but only {} are available.".format(
                args.start_index, end, len(store.records)
            )
        )
    records = store.records[args.start_index : end]

    bundle = load_bundle(args.checkpoint, store, device)
    hyperparams = collect_hyperparams(bundle, args, store, device)
    print_hyperparams(hyperparams)

    mesh = MeshData(**{key: np.asarray(value) for key, value in store.mesh.items()})
    material = Material(
        **{key: float(value) for key, value in store.material.items()}
    )

    # Warm-up PINO once so CUDA kernels / caches are ready.
    if args.warmup > 0:
        print("Warming up PINO ({} rollout(s))...".format(args.warmup), flush=True)
        warm_batch = store.physics_batch([records[0]], device)
        with torch.no_grad():
            for _ in range(args.warmup):
                predict(
                    bundle["model"],
                    bundle["physics"],
                    warm_batch,
                    bundle["displacement_mode"],
                    bundle["boundary_ansatz"],
                    bundle["loading_mode"],
                )
        sync_device(device)

    rows = []
    for index, record in enumerate(records, start=1):
        schedule = load_schedule(store, record)
        geometry = store.geometry(record.geometry_id)

        pino_seconds, pino_samples, pino_steps = time_pino(
            bundle, store, record, device, args.pino_repeats
        )

        if args.skip_fem:
            fem_seconds = float("nan")
            fem_steps = pino_steps
            fem_newton_iters = float("nan")
            speedup = float("nan")
        else:
            fem_seconds, fem_steps, fem_newton_iters = time_fem(
                mesh,
                geometry,
                schedule,
                material,
                args,
                bundle["loading_mode"],
                bundle["length"],
                bundle["height"],
            )
            speedup = fem_seconds / pino_seconds if pino_seconds > 0 else float("nan")

        if pino_steps != len(schedule) - 1:
            raise RuntimeError(
                "PINO steps {} != schedule steps {} for {}.".format(
                    pino_steps, len(schedule) - 1, record.trajectory_id
                )
            )

        row = {
            "case_index": index,
            "trajectory_id": record.trajectory_id,
            "geometry_id": record.geometry_id,
            "path_type": record.path_type,
            "n_steps": pino_steps,
            "pino_seconds": pino_seconds,
            "pino_seconds_per_step": pino_seconds / pino_steps,
            "pino_repeat_samples": json.dumps(pino_samples),
            "fem_seconds": fem_seconds,
            "fem_seconds_per_step": (
                fem_seconds / fem_steps if fem_steps else float("nan")
            ),
            "fem_newton_iterations_total": fem_newton_iters,
            "speedup_fem_over_pino": speedup,
        }
        rows.append(row)
        print(
            "[{}/{}] {} | steps={} | PINO={:.4f}s | FEM={:.4f}s | speedup={:.1f}x".format(
                index,
                len(records),
                record.trajectory_id,
                pino_steps,
                pino_seconds,
                fem_seconds,
                speedup,
            ),
            flush=True,
        )

    pino_stats = summarize([row["pino_seconds"] for row in rows])
    summary = {
        "hyperparameters": hyperparams,
        "pino_seconds": pino_stats,
    }
    if not args.skip_fem:
        fem_stats = summarize([row["fem_seconds"] for row in rows])
        speedups = [row["speedup_fem_over_pino"] for row in rows]
        summary["fem_seconds"] = fem_stats
        summary["speedup_fem_over_pino"] = summarize(speedups)
        summary["mean_pino_seconds_per_step"] = float(
            np.mean([row["pino_seconds_per_step"] for row in rows])
        )
        summary["mean_fem_seconds_per_step"] = float(
            np.mean([row["fem_seconds_per_step"] for row in rows])
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / "runtime_per_case.csv"
    json_path = args.output_dir / "runtime_summary.json"
    hyper_path = args.output_dir / "hyperparameters.json"
    write_csv(csv_path, rows)
    with open(json_path, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    with open(hyper_path, "w", encoding="utf-8") as handle:
        json.dump(hyperparams, handle, indent=2)

    print("=== Summary ({} cases, {} steps each) ===".format(
        len(rows), rows[0]["n_steps"]
    ), flush=True)
    print(
        "PINO: mean={:.4f}s  std={:.4f}s  min={:.4f}s  max={:.4f}s".format(
            pino_stats["mean"],
            pino_stats["std"],
            pino_stats["min"],
            pino_stats["max"],
        ),
        flush=True,
    )
    if not args.skip_fem:
        print(
            "FEM : mean={:.4f}s  std={:.4f}s  min={:.4f}s  max={:.4f}s".format(
                fem_stats["mean"],
                fem_stats["std"],
                fem_stats["min"],
                fem_stats["max"],
            ),
            flush=True,
        )
        print(
            "Speedup (FEM/PINO): mean={:.1f}x  std={:.1f}x".format(
                summary["speedup_fem_over_pino"]["mean"],
                summary["speedup_fem_over_pino"]["std"],
            ),
            flush=True,
        )
    print("Saved {}".format(csv_path), flush=True)
    print("Saved {}".format(json_path), flush=True)


if __name__ == "__main__":
    main()
