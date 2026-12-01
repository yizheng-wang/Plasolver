"""Fast GPU evaluation of selected 3D FEM field errors."""
import argparse
import csv
from pathlib import Path

import h5py
import numpy as np
import torch

from data import TrajectoryStore
from evaluate import apply_model_displacement, full_model_output, model_from_config, model_node_features, prepare_model_inputs
from mechanics import Material, voigt_inner_torch
from physics import IncrementalPlasticity


def vm(value):
    mean = value[..., :3].mean(dim=-1, keepdim=True)
    dev = value.clone(); dev[..., :3] -= mean
    return torch.sqrt(torch.clamp(1.5 * voigt_inner_torch(dev, dev), min=0.0))


def rel(prediction, reference, weight):
    return float(torch.linalg.vector_norm((prediction-reference)*weight) /
                 torch.linalg.vector_norm(reference*weight).clamp_min(1e-30))


def evaluate_record(model, physics, store, record, checkpoint, device, selected_steps):
    batch = store.physics_batch([record], device)
    schedule = batch["schedule"]
    displacement = torch.zeros(1, len(physics.coordinates), 3, dtype=torch.float64, device=device)
    state = physics.zero_state(1)
    coordinates, indices, tokens = prepare_model_inputs(model, physics, batch)
    mode = checkpoint.get("displacement_mode") or "incremental"
    ansatz = checkpoint.get("boundary_ansatz", "direct")
    loading = checkpoint.get("loading_mode", store.loading_mode)
    selected = set(selected_steps); rows = []
    node_weight = batch["node_mask"][0, :, None]
    element_weight = batch["element_mask"][0, :, None]
    tensor_element_weight = batch["element_mask"][0, :, None, None]
    model.eval()
    with h5py.File(store.path, "r") as handle, torch.inference_mode():
        fem = handle["trajectories"][record.trajectory_id]
        for step in range(1, max(selected_steps)+1):
            current = schedule[:, step-1]; delta = schedule[:, step]-current
            features = model_node_features(model, physics, displacement, state, batch, indices, tokens, current, delta, loading)
            raw = full_model_output(model, physics, model(coordinates, features, tokens), batch, indices, tokens)
            displacement = apply_model_displacement(physics, raw, batch, displacement, schedule[:, step], delta, mode, ansatz, loading)
            _, state, fields = physics.step(displacement, state, batch["element_mask"])
            if step in selected:
                u = torch.as_tensor(fem["displacement"][step], dtype=torch.float64, device=device)
                stress = torch.as_tensor(fem["stress"][step], dtype=torch.float64, device=device)
                peeq = torch.as_tensor(fem["peeq"][step], dtype=torch.float64, device=device)
                alpha = torch.as_tensor(fem["back_stress"][step], dtype=torch.float64, device=device)
                rows.append({
                    "trajectory_id": record.trajectory_id, "geometry_id": record.geometry_id, "step": step,
                    "displacement_rel_l2": rel(displacement[0], u, node_weight),
                    "stress_rel_l2": rel(fields["stress"][0], stress, tensor_element_weight),
                    "von_mises_rel_l2": rel(vm(fields["stress"][0]), vm(stress), element_weight),
                    "peeq_rel_l2": rel(state.peeq[0], peeq, element_weight),
                    "back_stress_rel_l2": rel(state.back_stress[0], alpha, tensor_element_weight),
                    "back_stress_mises_rel_l2": rel(vm(state.back_stress[0]), vm(alpha), element_weight),
                })
            displacement = displacement.detach(); state = state.detach()
    return rows


def main(args):
    device = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")
    steps = tuple(int(value) for value in args.steps.split(","))
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    store = TrajectoryStore(args.data)
    model = model_from_config(checkpoint["model_config"]).to(device)
    model.load_state_dict(checkpoint["model_state"])
    physics = IncrementalPlasticity(store.mesh, Material(**checkpoint["material"]), checkpoint.get("length",4.0), checkpoint.get("height",4.0), checkpoint.get("depth",4.0)).to(device)
    rows=[]
    for index, record in enumerate(store.records, 1):
        rows += evaluate_record(model, physics, store, record, checkpoint, device, steps)
        print("[{}/{}] {}".format(index, len(store.records), record.trajectory_id), flush=True)
    output = Path(args.output); output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="") as handle:
        writer=csv.DictWriter(handle, fieldnames=tuple(rows[0])); writer.writeheader(); writer.writerows(rows)
    keys=(
        "displacement_rel_l2",
        "stress_rel_l2",
        "von_mises_rel_l2",
        "peeq_rel_l2",
        "back_stress_rel_l2",
        "back_stress_mises_rel_l2",
    )
    summary=[]
    for step in steps:
        values=[row for row in rows if row["step"]==step]
        item={"step":step,"count":len(values)}
        for key in keys:
            vector=np.asarray([row[key] for row in values]); item[key+"_mean"]=float(vector.mean()); item[key+"_std"]=float(vector.std())
        summary.append(item)
    summary_path=output.with_name(output.stem+"_summary.csv")
    with summary_path.open("w", newline="") as handle:
        writer=csv.DictWriter(handle, fieldnames=tuple(summary[0])); writer.writeheader(); writer.writerows(summary)
    print("Saved {}".format(summary_path), flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--data", required=True); parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True); parser.add_argument("--steps", default="10,20,30,40"); parser.add_argument("--cpu", action="store_true")
    main(parser.parse_args())
