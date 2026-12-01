"""Time Plasolver prediction on the nx=1000 plate-with-hole mesh.

Uses the same Hole.inp as the FEM/DEM step-20 resolution sweep, the trained
resolution-100 Plasolver checkpoint, and the same 20-step uniaxial schedule.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "dem"))

from FEM_J2_Validation import make_plate_hole_mesh
from evaluate import (
    apply_model_displacement,
    full_model_output,
    model_from_config,
    model_node_features,
    prepare_model_inputs,
)
from geometry import precompute_q4
from mechanics import Material
from physics import IncrementalPlasticity

CHECKPOINT = (
    ROOT
    / "runs"
    / "transolver_pino_material_nodes"
    / "100"
    / "displacement_loading_unloading_plasticity"
    / "checkpoint_best.pt"
)
INP_PATH = ROOT / "dem" / "resolution_step20_max100" / "nx_1000" / "fem" / "Hole.inp"
OUTPUT_DIR = ROOT / "dem" / "resolution_step20_max100" / "nx_1000" / "plasolver"
NX = 1000
WARMUP = 1
REPEATS = 2


def load_inp(path: Path):
    points = []
    cells = []
    mode = None
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped:
                continue
            if stripped.startswith("*Node"):
                mode = "node"
                continue
            if stripped.startswith("*Element"):
                mode = "elem"
                continue
            if stripped.startswith("*"):
                mode = None
                continue
            parts = [part.strip() for part in stripped.split(",")]
            if mode == "node":
                points.append([float(parts[1]), float(parts[2])])
            elif mode == "elem":
                cells.append([int(value) - 1 for value in parts[1:]])
    return np.asarray(points, dtype=np.float64), np.asarray(cells, dtype=np.int64)


def uniaxial_schedule():
    uy = [0.0]
    uy.extend(0.3 * i for i in range(1, 11))
    uy.extend(3.0 - 0.6 * i for i in range(1, 11))
    uy = np.asarray(uy, dtype=np.float64)
    return np.stack((np.zeros_like(uy), uy), axis=-1)


def gpu_mem():
    if not torch.cuda.is_available():
        return {}
    torch.cuda.synchronize()
    return {
        "allocated_gb": round(torch.cuda.memory_allocated() / 1024**3, 3),
        "reserved_gb": round(torch.cuda.memory_reserved() / 1024**3, 3),
        "max_allocated_gb": round(torch.cuda.max_memory_allocated() / 1024**3, 3),
    }


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def build_batch(n_nodes, n_elements, schedule, device):
    node_mask = np.ones(n_nodes, dtype=np.float64)
    element_mask = np.ones(n_elements, dtype=np.float64)
    indices = np.arange(n_nodes, dtype=np.int64)
    return {
        "schedule": torch.as_tensor(schedule[None], dtype=torch.float64, device=device),
        "node_mask": torch.as_tensor(node_mask[None], dtype=torch.float64, device=device),
        "active_node_indices": torch.as_tensor(
            indices[None], dtype=torch.long, device=device
        ),
        "token_mask": torch.ones((1, n_nodes), dtype=torch.float32, device=device),
        "element_mask": torch.as_tensor(
            element_mask[None], dtype=torch.float64, device=device
        ),
    }


def rollout(
    model,
    physics,
    batch,
    model_device,
    physics_device,
    displacement_mode,
    boundary_ansatz,
    loading_mode,
    record_steps=False,
):
    schedule = batch["schedule"]
    steps = int(schedule.shape[1] - 1)
    nodes = len(physics.coordinates)
    displacement = torch.zeros(
        1, nodes, 2, dtype=torch.float64, device=physics_device
    )
    state = physics.zero_state(1)
    coordinates, node_indices, token_mask = prepare_model_inputs(model, physics, batch)
    coordinates_model = coordinates.to(model_device)
    node_indices_model = node_indices.to(model_device)
    token_mask_model = token_mask.to(model_device)
    split_devices = model_device != physics_device
    step_times = []

    model.eval()
    with torch.no_grad():
        for step in range(steps):
            sync(model_device)
            started = time.perf_counter()
            current = schedule[:, step]
            delta = schedule[:, step + 1] - current
            features = model_node_features(
                model,
                physics,
                displacement,
                state,
                batch,
                node_indices,
                token_mask,
                current,
                delta,
                loading_mode,
            )
            raw = model(
                coordinates_model,
                features.to(device=model_device, dtype=torch.float32),
                token_mask_model,
            )
            if split_devices:
                raw = raw.to(physics_device)
            raw = full_model_output(
                model, physics, raw.double(), batch, node_indices, token_mask
            )
            displacement = apply_model_displacement(
                physics,
                raw,
                batch,
                displacement,
                schedule[:, step + 1],
                delta,
                displacement_mode,
                boundary_ansatz,
                loading_mode,
            )
            _, state, _fields = physics.step(
                displacement, state, batch["element_mask"]
            )
            displacement = displacement.detach()
            state = state.detach()
            del _fields, raw, features
            sync(model_device)
            elapsed = time.perf_counter() - started
            step_times.append(elapsed)
            if record_steps:
                print(
                    "  step {:02d}/{:02d}  {:.3f} s  gpu={}".format(
                        step + 1, steps, elapsed, gpu_mem()
                    ),
                    flush=True,
                )
    return step_times


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    model_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Model device:", model_device, flush=True)
    if model_device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0), gpu_mem(), flush=True)

    if INP_PATH.exists():
        print("Loading mesh from", INP_PATH, flush=True)
        points, cells = load_inp(INP_PATH)
    else:
        print("Generating plate-hole mesh nx={}".format(NX), flush=True)
        points, cells = make_plate_hole_mesh(NX, NX, 4.0, 4.0, 0.65)
    n_nodes = len(points)
    n_elements = len(cells)
    print("Mesh: {} nodes, {} elements, {} DOFs".format(n_nodes, n_elements, 2 * n_nodes), flush=True)

    print("Precomputing Q4 operators...", flush=True)
    t0 = time.perf_counter()
    gauss_b, det_j, _gauss_xy = precompute_q4(points, cells)
    element_dofs = np.stack((2 * cells, 2 * cells + 1), axis=-1).reshape(n_elements, 8)
    print("Q4 operators ready in {:.1f} s".format(time.perf_counter() - t0), flush=True)

    mesh = {
        "coordinates": points,
        "connectivity": cells,
        "element_dofs": element_dofs,
        "gauss_b": gauss_b,
        "det_j": det_j,
    }
    del gauss_b, det_j, _gauss_xy

    checkpoint = torch.load(CHECKPOINT, map_location=model_device, weights_only=False)
    model = model_from_config(checkpoint["model_config"]).to(model_device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    material = Material(**checkpoint["material"])
    displacement_mode = checkpoint.get("displacement_mode") or "incremental"
    boundary_ansatz = checkpoint.get("boundary_ansatz", "distance")
    loading_mode = checkpoint.get("loading_mode", "displacement")
    print(
        "Checkpoint: displacement_mode={}, boundary={}, loading={}".format(
            displacement_mode, boundary_ansatz, loading_mode
        ),
        flush=True,
    )

    def place_physics(device):
        module = IncrementalPlasticity(
            mesh, material, checkpoint.get("length", 4.0), checkpoint.get("height", 4.0)
        ).to(device)
        data = build_batch(n_nodes, n_elements, uniaxial_schedule(), device)
        print("Physics on", device, gpu_mem(), flush=True)
        return module, data

    physics_device = model_device
    try:
        physics, batch = place_physics(physics_device)
    except torch.cuda.OutOfMemoryError:
        print("GPU OOM placing physics; falling back to CPU physics.", flush=True)
        torch.cuda.empty_cache()
        physics_device = torch.device("cpu")
        physics, batch = place_physics(physics_device)

    print("Starting rollout on physics_device={}".format(physics_device), flush=True)

    def run_once(record_steps):
        return rollout(
            model,
            physics,
            batch,
            model_device,
            physics_device,
            displacement_mode,
            boundary_ansatz,
            loading_mode,
            record_steps=record_steps,
        )

    def timed_runs():
        local_samples = []
        local_steps = []
        if WARMUP > 0:
            print("Warm-up rollout...", flush=True)
            warm_times = run_once(record_steps=True)
            print("Warm-up total: {:.3f} s".format(sum(warm_times)), flush=True)
            if model_device.type == "cuda":
                torch.cuda.empty_cache()
        for repeat in range(REPEATS):
            print("Timed rollout {}/{}...".format(repeat + 1, REPEATS), flush=True)
            sync(model_device)
            started = time.perf_counter()
            step_times = run_once(record_steps=True)
            sync(model_device)
            total = time.perf_counter() - started
            local_samples.append(total)
            local_steps.append(step_times)
            print("Repeat {} total: {:.3f} s".format(repeat + 1, total), flush=True)
            if model_device.type == "cuda":
                torch.cuda.empty_cache()
        return local_samples, local_steps

    try:
        samples, per_step = timed_runs()
    except torch.cuda.OutOfMemoryError:
        if physics_device.type == "cpu":
            raise
        print("GPU OOM during rollout; retrying with CPU physics.", flush=True)
        torch.cuda.empty_cache()
        physics_device = torch.device("cpu")
        physics, batch = place_physics(physics_device)
        samples, per_step = timed_runs()
    del mesh

    step_times_mean = np.mean(np.asarray(per_step, dtype=np.float64), axis=0)
    payload = {
        "nx": NX,
        "nodes": int(n_nodes),
        "elements": int(n_elements),
        "dofs": int(2 * n_nodes),
        "n_steps": 20,
        "applied_disp_final": -3.0,
        "checkpoint": str(CHECKPOINT),
        "model_device": str(model_device),
        "physics_device": str(physics_device),
        "gpu_name": torch.cuda.get_device_name(0) if model_device.type == "cuda" else None,
        "warmup": WARMUP,
        "repeats": REPEATS,
        "samples_seconds": [float(v) for v in samples],
        "mean_seconds": float(np.mean(samples)),
        "std_seconds": float(np.std(samples, ddof=1) if len(samples) > 1 else 0.0),
        "min_seconds": float(np.min(samples)),
        "step20_seconds": float(step_times_mean[-1]),
        "mean_seconds_per_step": float(np.mean(step_times_mean)),
        "per_step_mean_seconds": [float(v) for v in step_times_mean],
        "gpu_memory": gpu_mem(),
        "displacement_mode": displacement_mode,
        "boundary_ansatz": boundary_ansatz,
        "loading_mode": loading_mode,
        "note": (
            "Plasolver pretrained 20-step rollout on the FEM/DEM nx=1000 "
            "plate-with-hole mesh. Times exclude mesh precomputation."
        ),
    }
    out_json = OUTPUT_DIR / "plasolver_step20_timing.json"
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("Saved", out_json, flush=True)
    print(
        "Plasolver nx=1000: mean {:.3f} s for 20 steps; step 20 {:.3f} s; "
        "{:.3f} s/step".format(
            payload["mean_seconds"],
            payload["step20_seconds"],
            payload["mean_seconds_per_step"],
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
