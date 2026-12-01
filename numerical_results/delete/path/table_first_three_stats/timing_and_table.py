import csv
import json
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from data import TrajectoryStore
from evaluate import mises, model_from_config, predict, relative_l2
from fem import solve_trajectory
from geometry import MeshData
from mechanics import Material
from physics import IncrementalPlasticity


CASES = [
    ("nonproportional", "Different loading paths: non-proportional loading"),
    ("loading_unloading", "Different loading paths: loading-unloading"),
    ("cycling", "Different loading paths: cyclic loading"),
]
ERROR_STEP = 20
STEP_ERROR_FIELDS = (
    "displacement_rel_l2",
    "mises_rel_l2",
    "peeq_rel_l2",
    "reaction_abs_error",
)


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def load_schedule_from_group(group):
    if "load_schedule" in group:
        return group["load_schedule"][...]
    if "force_schedule" in group:
        return group["force_schedule"][...]
    return group["displacement_schedule"][...]


def csv_stats(path, field):
    values = []
    with open(path, newline="") as handle:
        for row in csv.DictReader(handle):
            values.append(float(row[field]))
    data = np.asarray(values, dtype=np.float64)
    return {
        "count": int(data.size),
        "mean": float(data.mean()),
        "std": float(data.std(ddof=1)) if data.size > 1 else 0.0,
        "std_population": float(data.std(ddof=0)),
    }


def value_stats(values):
    data = np.asarray(values, dtype=np.float64)
    if data.size == 0:
        raise ValueError("Cannot compute statistics for an empty value list.")
    return {
        "count": int(data.size),
        "mean": float(data.mean()),
        "std": float(data.std(ddof=1)) if data.size > 1 else 0.0,
        "std_population": float(data.std(ddof=0)),
    }


def csv_step_stats(path, fields, step):
    values = {field: [] for field in fields}
    with open(path, newline="") as handle:
        for row in csv.DictReader(handle):
            if int(row["step"]) != step:
                continue
            for field in fields:
                values[field].append(float(row[field]))
    stats = {}
    for field, field_values in values.items():
        data = np.asarray(field_values, dtype=np.float64)
        if data.size == 0:
            raise ValueError("No rows found for step {} in {}".format(step, path))
        stats[field] = value_stats(data)
    return stats


def load_case_config(data_path):
    with h5py.File(data_path, "r") as handle:
        config = json.loads(handle.attrs["config_json"])
        material = Material(**dict(handle["material"].attrs))
    return config, material


def make_mesh(store):
    return MeshData(**store.mesh)


def time_pino(case, device):
    data_path = Path("data") / "100" / f"displacement_{case}_plasticity.h5"
    run_dir = Path("runs") / "transolver_pino_material_nodes" / "100" / f"distance_{case}_plasticity"
    checkpoint = torch.load(
        run_dir / "checkpoint_latest.pt",
        map_location=device,
        weights_only=False,
    )
    store = TrajectoryStore(data_path)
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
    displacement_mode = checkpoint.get("displacement_mode") or "incremental"
    boundary_ansatz = checkpoint.get("boundary_ansatz", "direct")
    loading_mode = checkpoint.get("loading_mode", getattr(store, "loading_mode", "displacement"))
    records = store.records[:10]

    # Warm up kernels/allocations so the reported operator time is not dominated by setup.
    warmup_batch = store.physics_batch([records[0]], device)
    with torch.no_grad():
        predict(model, physics, warmup_batch, displacement_mode, boundary_ansatz, loading_mode)
    synchronize(device)

    times = []
    back_stress_mises_errors = []
    for record in records:
        batch = store.physics_batch([record], device)
        synchronize(device)
        start = time.perf_counter()
        with torch.no_grad():
            prediction = predict(
                model,
                physics,
                batch,
                displacement_mode,
                boundary_ansatz,
                loading_mode,
            )
        synchronize(device)
        times.append(time.perf_counter() - start)
        fem = store.fem_fields(record)
        if ERROR_STEP >= len(prediction["back_stress"]):
            raise ValueError(
                "Step {} is outside prediction length for {}".format(
                    ERROR_STEP,
                    record.trajectory_id,
                )
            )
        gp_mask = np.broadcast_to(
            store.geometry(record.geometry_id)["element_mask"][:, None],
            prediction["back_stress"][ERROR_STEP].shape[:-1],
        )
        back_stress_mises_errors.append(
            relative_l2(
                mises(prediction["back_stress"][ERROR_STEP]),
                mises(fem["back_stress"][ERROR_STEP]),
                gp_mask,
            )
        )

    model_config = checkpoint["model_config"]
    return {
        "times": times,
        "mean": float(np.mean(times)),
        "std": float(np.std(times, ddof=1)) if len(times) > 1 else 0.0,
        "back_stress_mises_rel_l2": value_stats(back_stress_mises_errors),
        "model_config": model_config,
        "lr": float(checkpoint["optimizer_state"]["param_groups"][0]["lr"]),
        "initial_lr": 2e-4,
        "optimizer": checkpoint["optimizer_state"].get("defaults", {}).get("name", "AdamW"),
        "displacement_mode": displacement_mode,
        "boundary_ansatz": boundary_ansatz,
        "loading_mode": loading_mode,
    }


def time_fem(case):
    data_path = Path("data") / "100" / f"displacement_{case}_plasticity.h5"
    store = TrajectoryStore(data_path)
    config, material = load_case_config(data_path)
    mesh = make_mesh(store)
    records = store.records[:10]
    times = []
    total_iterations = []
    total_substeps = []
    with h5py.File(data_path, "r") as handle:
        for record in records:
            group = handle["trajectories"][record.trajectory_id]
            schedule = load_schedule_from_group(group)
            geometry = store.geometry(record.geometry_id)
            start = time.perf_counter()
            result = solve_trajectory(
                mesh,
                geometry,
                schedule,
                material,
                int(config.get("max_iterations", 25)),
                float(config.get("tolerance", 1e-7)),
                int(config.get("max_substep_depth", 5)),
                float(config.get("length", 4.0)),
                float(config.get("height", 4.0)),
                str(config.get("loading_mode", "displacement")),
            )
            times.append(time.perf_counter() - start)
            convergence = np.asarray(result["convergence"])
            total_iterations.append(float(convergence[:, 0].sum()))
            total_substeps.append(float(convergence[:, 1].sum()))
    return {
        "times": times,
        "mean": float(np.mean(times)),
        "std": float(np.std(times, ddof=1)) if len(times) > 1 else 0.0,
        "total_iterations_mean": float(np.mean(total_iterations)),
        "total_iterations_std": float(np.std(total_iterations, ddof=1)) if len(total_iterations) > 1 else 0.0,
        "total_substeps_mean": float(np.mean(total_substeps)),
        "total_substeps_std": float(np.std(total_substeps, ddof=1)) if len(total_substeps) > 1 else 0.0,
        "solver_tolerance": float(config.get("tolerance", 1e-7)),
    }


def main():
    output_dir = Path("table_first_three_stats")
    output_dir.mkdir(exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = []
    details = {"device": str(device), "cases": {}}
    for case, problem in CASES:
        run_dir = Path("runs") / "transolver_pino_material_nodes" / "100" / f"distance_{case}_plasticity"
        error = csv_step_stats(
            run_dir / "evaluation" / "step_metrics.csv",
            STEP_ERROR_FIELDS,
            ERROR_STEP,
        )
        pino = time_pino(case, device)
        fem = time_fem(case)
        config = pino["model_config"]
        row = {
            "Problem": problem,
            "Layer": config.get("layers"),
            "Slice": config.get("slice_num"),
            "Learning rate": pino["initial_lr"],
            "Error step": ERROR_STEP,
            "Displacement rel L2 mean": error["displacement_rel_l2"]["mean"],
            "Displacement rel L2 std": error["displacement_rel_l2"]["std"],
            "Mises rel L2 mean": error["mises_rel_l2"]["mean"],
            "Mises rel L2 std": error["mises_rel_l2"]["std"],
            "PEEQ rel L2 mean": error["peeq_rel_l2"]["mean"],
            "PEEQ rel L2 std": error["peeq_rel_l2"]["std"],
            "Reaction abs error mean": error["reaction_abs_error"]["mean"],
            "Reaction abs error std": error["reaction_abs_error"]["std"],
            "Back stress Mises rel L2 mean": pino["back_stress_mises_rel_l2"]["mean"],
            "Back stress Mises rel L2 std": pino["back_stress_mises_rel_l2"]["std"],
            "PINO time mean s": pino["mean"],
            "PINO time std s": pino["std"],
            "FEM time mean s": fem["mean"],
            "FEM time std s": fem["std"],
            "Optimizer": "AdamW",
        }
        rows.append(row)
        details["cases"][case] = {
            "problem": problem,
            "error_step": ERROR_STEP,
            "step_error_stats": error,
            "back_stress_mises_rel_l2": pino["back_stress_mises_rel_l2"],
            "pino_time": pino,
            "fem_time": fem,
            "table_row": row,
        }
        print(json.dumps(row, indent=2), flush=True)

    with open(output_dir / "first_three_rows_stats.json", "w") as handle:
        json.dump(details, handle, indent=2)
    with open(output_dir / "first_three_rows_stats.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
