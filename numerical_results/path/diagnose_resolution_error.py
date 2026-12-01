"""Diagnose resolution-dependent Transolver errors on one shared trajectory.

The script separates one-step (FEM teacher-forced) error from rollout error,
measures whether displacement error is amplified by the FEM strain operator,
and compares predictions on nodes shared with the 100x100 mesh.
"""

import argparse
import csv
import json
from pathlib import Path

import h5py
import numpy as np
import torch

from data import TrajectoryStore
from evaluate import (
    apply_model_displacement,
    full_model_output,
    model_from_config,
    model_node_features,
    prepare_model_inputs,
)
from mechanics import Material
from physics import IncrementalPlasticity, PlasticState


def tensor_step(dataset, step, device):
    array = np.asarray(dataset[step])
    return torch.as_tensor(array, dtype=torch.float64, device=device)[None]


def masked_relative(prediction, target, mask):
    difference = (prediction - target)[mask]
    reference = target[mask]
    return float(
        torch.linalg.vector_norm(difference)
        / torch.linalg.vector_norm(reference).clamp_min(1e-12)
    )


def rms(tensor):
    return torch.sqrt(torch.mean(tensor.square())).clamp_min(1e-30)


def error_metrics(physics, prediction_u, prediction_state, prediction_fields,
                  fem_u, fem_peeq, fem_reaction, node_mask, element_mask):
    fem_strain = physics.strains(fem_u)
    displacement_error = (prediction_u - fem_u)[0, node_mask]
    strain_error = (prediction_fields["strain"] - fem_strain)[0, element_mask]
    displacement_rms = rms(displacement_error)
    strain_rms = rms(strain_error)
    return {
        "displacement_rel_l2": masked_relative(
            prediction_u[0], fem_u[0], node_mask
        ),
        "strain_rel_l2": masked_relative(
            prediction_fields["strain"][0], fem_strain[0], element_mask
        ),
        "peeq_rel_l2": masked_relative(
            prediction_state.peeq[0], fem_peeq[0], element_mask
        ),
        "reaction_rel_l2": float(
            torch.linalg.vector_norm(prediction_fields["reaction"][0] - fem_reaction)
            / torch.linalg.vector_norm(fem_reaction).clamp_min(1e-12)
        ),
        "displacement_error_rms": float(displacement_rms),
        "strain_error_rms": float(strain_rms),
        "derivative_gain": float(strain_rms / displacement_rms),
    }


def infer_one_step(model, physics, batch, coordinates, node_indices, token_mask,
                   displacement, state, current, delta, displacement_mode,
                   boundary_ansatz, loading_mode):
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
    raw = model(coordinates, features, token_mask)
    raw = full_model_output(
        model, physics, raw, batch, node_indices, token_mask
    )
    displacement_new = apply_model_displacement(
        physics,
        raw,
        batch,
        displacement,
        current + delta,
        delta,
        displacement_mode,
        boundary_ansatz,
        loading_mode,
    )
    _, state_new, fields = physics.step(
        displacement_new, state, batch["element_mask"]
    )
    return displacement_new, state_new, fields, features


def boundary_slice_statistics(model, coordinates, features, boundary_mask):
    net = model.net
    hidden = net.preprocess(torch.cat((coordinates, features), dim=-1))
    hidden = hidden + net.placeholder[None, None]
    block = net.blocks[0]
    attention = block.Attn
    normalized = block.ln_1(hidden)
    batch, nodes, _ = normalized.shape
    projected = attention.in_project_x(normalized)
    projected = projected.reshape(
        batch, nodes, attention.heads, attention.dim_head
    ).permute(0, 2, 1, 3)
    weights = attention.softmax(
        attention.in_project_slice(projected) / attention.temperature
    )
    boundary = boundary_mask[None, None, :, None].to(weights.dtype)
    share = (weights * boundary).sum(dim=2) / weights.sum(dim=2).clamp_min(1e-12)
    flat = share.flatten()
    return {
        "boundary_node_fraction": float(boundary_mask.float().mean()),
        "slice_boundary_share_mean": float(flat.mean()),
        "slice_boundary_share_p95": float(torch.quantile(flat, 0.95)),
        "slice_boundary_share_max": float(flat.max()),
    }


def shared_node_indices(nx, base_nx=100):
    if nx % base_nx:
        return None
    factor = nx // base_nx
    ix = np.arange(base_nx + 1) * factor
    iy = np.arange(base_nx + 1) * factor
    return (iy[:, None] * (nx + 1) + ix[None, :]).ravel()


def write_csv(path, rows):
    if not rows:
        return
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint",
        default=(
            "runs/transolver_pino_material_nodes/100/"
            "displacement_nonproportional_plasticity/checkpoint_best.pt"
        ),
    )
    parser.add_argument("--resolutions", nargs="+", type=int,
                        default=[100, 150, 200, 300, 400, 500])
    parser.add_argument("--output-dir", default="resolution_error_diagnostics")
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(
        "cpu" if args.cpu or not torch.cuda.is_available() else "cuda"
    )
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model = model_from_config(checkpoint["model_config"]).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    material = Material(**checkpoint["material"])
    displacement_mode = checkpoint.get("displacement_mode", "incremental")
    boundary_ansatz = checkpoint.get("boundary_ansatz", "direct")
    loading_mode = checkpoint.get("loading_mode", "displacement")

    step_rows = []
    slice_rows = []
    shared_rows = []
    base = None

    with torch.no_grad():
        for nx in args.resolutions:
            data_path = Path("data") / str(nx) / "displacement_nonproportional_plasticity.h5"
            print("Starting nx={} from {}".format(nx, data_path), flush=True)
            store = TrajectoryStore(data_path)
            record = next(
                item for item in store.records
                if item.trajectory_id.startswith("geometry_0000__")
            )
            batch = store.physics_batch([record], device)
            physics = IncrementalPlasticity(
                store.mesh,
                material,
                checkpoint.get("length", 4.0),
                checkpoint.get("height", 4.0),
            ).to(device)
            coordinates, node_indices, token_mask = prepare_model_inputs(
                model, physics, batch
            )
            schedule = batch["schedule"]
            node_mask = batch["node_mask"][0].bool()
            element_mask = batch["element_mask"][0].bool()
            _, right, _, top = physics.boundary_masks()
            compact_boundary = physics.gather_active_nodes(
                (right | top)[None, :, None].to(torch.float32),
                batch["active_node_indices"],
                batch["token_mask"],
            )[0, :, 0].bool()

            rollout_u = torch.zeros(
                1, len(physics.coordinates), 2,
                dtype=torch.float64, device=device,
            )
            rollout_state = physics.zero_state(1)
            trajectory_name = record.trajectory_id
            with h5py.File(data_path, "r") as handle:
                group = handle["trajectories"][trajectory_name]
                total_steps = schedule.shape[1] - 1
                final_fem_u_cpu = None
                first_features = None
                for step in range(total_steps):
                    current = schedule[:, step]
                    delta = schedule[:, step + 1] - current

                    fem_u_current = tensor_step(group["displacement"], step, device)
                    fem_state = PlasticState(
                        tensor_step(group["plastic_strain"], step, device),
                        tensor_step(group["peeq"], step, device),
                        tensor_step(group["back_stress"], step, device),
                    )
                    fem_u_target = tensor_step(group["displacement"], step + 1, device)
                    fem_peeq_target = tensor_step(group["peeq"], step + 1, device)
                    fem_reaction = torch.as_tensor(
                        np.asarray(group["reaction"][step + 1]),
                        dtype=torch.float64,
                        device=device,
                    )

                    teacher_u, teacher_state, teacher_fields, teacher_features = infer_one_step(
                        model, physics, batch, coordinates, node_indices, token_mask,
                        fem_u_current, fem_state, current, delta, displacement_mode,
                        boundary_ansatz, loading_mode,
                    )
                    rollout_u, rollout_state, rollout_fields, rollout_features = infer_one_step(
                        model, physics, batch, coordinates, node_indices, token_mask,
                        rollout_u, rollout_state, current, delta, displacement_mode,
                        boundary_ansatz, loading_mode,
                    )
                    if step == 0:
                        first_features = rollout_features
                    for mode, prediction in (
                        ("teacher", (teacher_u, teacher_state, teacher_fields)),
                        ("rollout", (rollout_u, rollout_state, rollout_fields)),
                    ):
                        metrics = error_metrics(
                            physics, *prediction, fem_u_target, fem_peeq_target,
                            fem_reaction, node_mask, element_mask,
                        )
                        step_rows.append({
                            "resolution": nx,
                            "mode": mode,
                            "step": step + 1,
                            **metrics,
                        })
                    if (step + 1) % 5 == 0 or step + 1 == total_steps:
                        latest = step_rows[-1]
                        print(
                            "nx={} step={}/{} rollout u={:.4e} strain={:.4e} peeq={:.4e}".format(
                                nx, step + 1, total_steps,
                                latest["displacement_rel_l2"],
                                latest["strain_rel_l2"],
                                latest["peeq_rel_l2"],
                            ),
                            flush=True,
                        )
                    if step + 1 == total_steps:
                        final_fem_u_cpu = fem_u_target[0].cpu().numpy()

                slice_rows.append({
                    "resolution": nx,
                    **boundary_slice_statistics(
                        model, coordinates, first_features, compact_boundary
                    ),
                })

                indices = shared_node_indices(nx)
                if indices is not None:
                    prediction_common = rollout_u[0, indices].cpu().numpy()
                    fem_common = final_fem_u_cpu[indices]
                    mask_common = np.asarray(
                        store.geometry(record.geometry_id)["node_mask"]
                    )[indices]
                    if nx == 100:
                        base = {
                            "prediction": prediction_common,
                            "fem": fem_common,
                            "mask": mask_common,
                        }
                    elif base is not None:
                        common = mask_common & base["mask"]
                        pred_reference = base["prediction"][common]
                        fem_reference = base["fem"][common]
                        shared_rows.append({
                            "resolution": nx,
                            "common_nodes": int(common.sum()),
                            "prediction_vs_100_rel_l2": float(
                                np.linalg.norm(prediction_common[common] - pred_reference)
                                / max(np.linalg.norm(pred_reference), 1e-12)
                            ),
                            "fem_vs_100_rel_l2": float(
                                np.linalg.norm(fem_common[common] - fem_reference)
                                / max(np.linalg.norm(fem_reference), 1e-12)
                            ),
                        })

            del physics, batch, coordinates, node_indices, token_mask
            if device.type == "cuda":
                torch.cuda.empty_cache()

    write_csv(output_dir / "step_metrics.csv", step_rows)
    write_csv(output_dir / "slice_boundary_statistics.csv", slice_rows)
    write_csv(output_dir / "shared_node_consistency.csv", shared_rows)

    summary = []
    for nx in args.resolutions:
        for mode in ("teacher", "rollout"):
            selected = [
                row for row in step_rows
                if row["resolution"] == nx and row["mode"] == mode
            ]
            final = selected[-1]
            summary.append({
                "resolution": nx,
                "mode": mode,
                "mean_displacement_rel_l2": float(np.mean([
                    row["displacement_rel_l2"] for row in selected
                ])),
                "final_displacement_rel_l2": final["displacement_rel_l2"],
                "mean_strain_rel_l2": float(np.mean([
                    row["strain_rel_l2"] for row in selected
                ])),
                "final_strain_rel_l2": final["strain_rel_l2"],
                "mean_derivative_gain": float(np.mean([
                    row["derivative_gain"] for row in selected
                ])),
                "final_derivative_gain": final["derivative_gain"],
                "final_peeq_rel_l2": final["peeq_rel_l2"],
                "final_reaction_rel_l2": final["reaction_rel_l2"],
            })
    write_csv(output_dir / "summary.csv", summary)
    with open(output_dir / "run_config.json", "w") as handle:
        json.dump({
            "checkpoint": args.checkpoint,
            "resolutions": args.resolutions,
            "device": str(device),
            "trajectory": "geometry_0000",
        }, handle, indent=2)
    print("Saved diagnostics to {}".format(output_dir), flush=True)


if __name__ == "__main__":
    main()
