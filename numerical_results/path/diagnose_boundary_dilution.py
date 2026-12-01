"""Test whether boundary-token dilution causes the 500-grid prediction shift.

For FEM teacher-forced states, compare the normal 500-grid prediction with
one where boundary tokens are repeated five times, restoring approximately
the boundary-token fraction seen during 100-grid training.  No weights or
features are changed.
"""

import argparse
import csv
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


def as_step(dataset, step, device):
    return torch.as_tensor(
        np.asarray(dataset[step]), dtype=torch.float64, device=device
    )[None]


def physical_displacement(raw, coordinates, target):
    x = coordinates[..., 0]
    y = coordinates[..., 1]
    ux = x * target[:, None, 0] + x * (1.0 - x) * raw[..., 0]
    uy = y * target[:, None, 1] + y * (1.0 - y) * raw[..., 1]
    return torch.stack((ux, uy), dim=-1).to(torch.float64)


def relative(prediction, target):
    return float(
        torch.linalg.vector_norm(prediction - target)
        / torch.linalg.vector_norm(target).clamp_min(1e-12)
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint",
        default=(
            "runs/transolver_pino_material_nodes/100/"
            "displacement_nonproportional_plasticity/checkpoint_best.pt"
        ),
    )
    parser.add_argument("--resolution", type=int, default=500)
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--steps", nargs="+", type=int, default=[10, 15, 20, 25, 30, 35, 40])
    parser.add_argument(
        "--output", default="resolution_error_diagnostics/boundary_dilution.csv"
    )
    parser.add_argument(
        "--rollout-output",
        default="resolution_error_diagnostics/boundary_repeat_rollout.csv",
    )
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model = model_from_config(checkpoint["model_config"]).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    store = TrajectoryStore(
        Path("data") / str(args.resolution) / "displacement_nonproportional_plasticity.h5"
    )
    record = next(r for r in store.records if r.trajectory_id.startswith("geometry_0000__"))
    batch = store.physics_batch([record], device)
    physics = IncrementalPlasticity(
        store.mesh,
        Material(**checkpoint["material"]),
        checkpoint.get("length", 4.0),
        checkpoint.get("height", 4.0),
    ).to(device)
    coordinates, node_indices, token_mask = prepare_model_inputs(model, physics, batch)
    _, right, _, top = physics.boundary_masks()
    compact_boundary = physics.gather_active_nodes(
        (right | top)[None, :, None].float(),
        batch["active_node_indices"],
        batch["token_mask"],
    )[0, :, 0].bool()
    boundary_positions = torch.nonzero(compact_boundary, as_tuple=False).flatten()
    original_count = coordinates.shape[1]
    duplicated_count = original_count + (args.repeat - 1) * len(boundary_positions)

    rows = []
    rollout_rows = []
    data_path = Path(store.path)
    with torch.no_grad(), h5py.File(data_path, "r") as handle:
        group = handle["trajectories"][record.trajectory_id]
        for target_step in args.steps:
            step = target_step - 1
            current = batch["schedule"][:, step]
            delta = batch["schedule"][:, step + 1] - current
            fem_u = as_step(group["displacement"], step, device)
            fem_state = PlasticState(
                as_step(group["plastic_strain"], step, device),
                as_step(group["peeq"], step, device),
                as_step(group["back_stress"], step, device),
            )
            features = model_node_features(
                model, physics, fem_u, fem_state, batch, node_indices,
                token_mask, current, delta, checkpoint.get("loading_mode", "displacement")
            )
            raw_normal = model(coordinates, features)

            extra_positions = boundary_positions.repeat(args.repeat - 1)
            coordinates_repeat = torch.cat(
                (coordinates, coordinates[:, extra_positions]), dim=1
            )
            features_repeat = torch.cat(
                (features, features[:, extra_positions]), dim=1
            )
            raw_repeat = model(coordinates_repeat, features_repeat)[:, :original_count]

            target = batch["schedule"][:, target_step].to(torch.float32)
            prediction_normal = physical_displacement(raw_normal, coordinates, target)
            prediction_repeat = physical_displacement(raw_repeat, coordinates, target)
            fem_target = as_step(group["displacement"], target_step, device)
            fem_compact = physics.gather_active_nodes(
                fem_target, batch["active_node_indices"], batch["token_mask"]
            )
            rows.append({
                "step": target_step,
                "original_tokens": original_count,
                "repeated_tokens": duplicated_count,
                "original_boundary_fraction": float(compact_boundary.float().mean()),
                "repeated_boundary_fraction": float(
                    args.repeat * len(boundary_positions) / duplicated_count
                ),
                "normal_displacement_rel_l2": relative(prediction_normal, fem_compact),
                "repeated_boundary_displacement_rel_l2": relative(
                    prediction_repeat, fem_compact
                ),
                "prediction_change_rel_l2": relative(
                    prediction_repeat, prediction_normal
                ),
            })
            print(rows[-1], flush=True)

        rollout_u = torch.zeros(
            1, len(physics.coordinates), 2, dtype=torch.float64, device=device
        )
        rollout_state = physics.zero_state(1)
        for step in range(batch["schedule"].shape[1] - 1):
            current = batch["schedule"][:, step]
            delta = batch["schedule"][:, step + 1] - current
            features = model_node_features(
                model, physics, rollout_u, rollout_state, batch, node_indices,
                token_mask, current, delta, checkpoint.get("loading_mode", "displacement")
            )
            extra_positions = boundary_positions.repeat(args.repeat - 1)
            raw_repeat = model(
                torch.cat((coordinates, coordinates[:, extra_positions]), dim=1),
                torch.cat((features, features[:, extra_positions]), dim=1),
            )[:, :original_count]
            raw_full = full_model_output(
                model, physics, raw_repeat, batch, node_indices, token_mask
            )
            rollout_u = apply_model_displacement(
                physics, raw_full, batch, rollout_u,
                batch["schedule"][:, step + 1], delta,
                checkpoint.get("displacement_mode", "incremental"),
                checkpoint.get("boundary_ansatz", "direct"),
                checkpoint.get("loading_mode", "displacement"),
            )
            _, rollout_state, fields = physics.step(
                rollout_u, rollout_state, batch["element_mask"]
            )
            fem_u_target = as_step(group["displacement"], step + 1, device)
            fem_peeq_target = as_step(group["peeq"], step + 1, device)
            fem_strain = physics.strains(fem_u_target)
            active_nodes = batch["node_mask"][0].bool()
            active_elements = batch["element_mask"][0].bool()
            rollout_rows.append({
                "step": step + 1,
                "displacement_rel_l2": relative(
                    rollout_u[0, active_nodes], fem_u_target[0, active_nodes]
                ),
                "strain_rel_l2": relative(
                    fields["strain"][0, active_elements],
                    fem_strain[0, active_elements],
                ),
                "peeq_rel_l2": relative(
                    rollout_state.peeq[0, active_elements],
                    fem_peeq_target[0, active_elements],
                ),
            })
            if (step + 1) % 5 == 0:
                print("repeat rollout", rollout_rows[-1], flush=True)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    rollout_output = Path(args.rollout_output)
    rollout_output.parent.mkdir(parents=True, exist_ok=True)
    with open(rollout_output, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rollout_rows[0]))
        writer.writeheader()
        writer.writerows(rollout_rows)
    print("Saved {}".format(output), flush=True)
    print("Saved {}".format(rollout_output), flush=True)


if __name__ == "__main__":
    main()
