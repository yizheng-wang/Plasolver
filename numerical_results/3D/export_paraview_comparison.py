"""Export FEM vs Plasolver ParaView VTU fields on labeled FEM trajectories.

Writes displacement, von Mises stress, equivalent plastic strain, and
von Mises back-stress for both FEM and Plasolver at selected load steps,
plus relative-L2 statistics CSV.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import h5py
import numpy as np
import pyvista as pv
import torch

from data import TrajectoryStore
from evaluate import (
    apply_model_displacement,
    full_model_output,
    load_schedule,
    mises,
    model_from_config,
    model_node_features,
    prepare_model_inputs,
    relative_l2,
)
from mechanics import Material
from physics import IncrementalPlasticity


VTK_HEXAHEDRON = 12


def von_mises_cell(field):
    """Gauss-point average of von Mises over each element."""
    return mises(field).mean(axis=-1)


def peeq_cell(field):
    return np.asarray(field, dtype=np.float64).mean(axis=-1)


def load_fem_steps(path, trajectory_id, steps):
    """Load only the requested trajectory steps from HDF5."""
    steps = [int(step) for step in steps]
    with h5py.File(path, "r") as handle:
        group = handle["trajectories"][trajectory_id]
        output = {}
        for key in (
            "displacement",
            "stress",
            "peeq",
            "back_stress",
            "reaction",
        ):
            output[key] = {
                step: group[key][step][...] for step in steps
            }
        if "load_schedule" in group:
            output["load_schedule"] = group["load_schedule"][...]
        elif "displacement_schedule" in group:
            output["displacement_schedule"] = group["displacement_schedule"][...]
        if "force_schedule" in group:
            output["force_schedule"] = group["force_schedule"][...]
        return output


def predict_selected_steps(
    model,
    physics,
    batch,
    model_device,
    selected_steps,
    displacement_mode,
    boundary_ansatz,
    loading_mode,
):
    """Roll out Plasolver and retain only selected steps (plus step 0)."""
    schedule = batch["schedule"]
    steps = schedule.shape[1] - 1
    selected = {0, *[int(step) for step in selected_steps]}
    nodes = len(physics.coordinates)
    elements = len(physics.connectivity)
    n_gauss = int(physics.gauss_b.shape[1])
    space_dim = int(physics.coordinates.shape[-1])
    stress_dim = int(physics.gauss_b.shape[2])
    cpu = schedule.device

    displacement = torch.zeros(
        1, nodes, space_dim, dtype=torch.float64, device=cpu
    )
    state = physics.zero_state(1)
    coordinates, node_indices, model_token_mask = prepare_model_inputs(
        model, physics, batch
    )
    coordinates_gpu = coordinates.to(model_device)
    node_indices_gpu = node_indices.to(model_device)
    token_mask_gpu = model_token_mask.to(model_device)

    outputs = {
        0: {
            "displacement": displacement[0].cpu().numpy(),
            "stress": np.zeros((elements, n_gauss, stress_dim), dtype=np.float64),
            "peeq": state.peeq[0].cpu().numpy(),
            "back_stress": state.back_stress[0].cpu().numpy(),
            "reaction": np.zeros(space_dim, dtype=np.float64),
        }
    }

    model.eval()
    with torch.no_grad():
        for step in range(steps):
            current = schedule[:, step]
            delta = schedule[:, step + 1] - current
            features = model_node_features(
                model,
                physics,
                displacement,
                state,
                batch,
                node_indices,
                model_token_mask,
                current,
                delta,
                loading_mode,
            )
            raw = model(
                coordinates_gpu,
                features.to(model_device, dtype=torch.float32),
                token_mask_gpu,
            )
            raw = full_model_output(
                model,
                physics,
                raw.cpu().double(),
                batch,
                node_indices,
                model_token_mask,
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
            _, state, fields = physics.step(
                displacement, state, batch["element_mask"]
            )
            next_step = step + 1
            if next_step in selected:
                outputs[next_step] = {
                    "displacement": displacement[0].detach().cpu().numpy(),
                    "stress": fields["stress"][0].detach().cpu().numpy(),
                    "peeq": state.peeq[0].detach().cpu().numpy(),
                    "back_stress": state.back_stress[0].detach().cpu().numpy(),
                    "reaction": fields["reaction"][0].detach().cpu().numpy(),
                }
            displacement = displacement.detach()
            state = state.detach()
            if model_device.type == "cuda":
                torch.cuda.empty_cache()
    return outputs


def build_active_grid(coordinates, connectivity, element_mask):
    active_elements = np.flatnonzero(np.asarray(element_mask, dtype=bool))
    cells = connectivity[active_elements]
    # Compact unused background nodes so ParaView files stay smaller.
    used = np.unique(cells.reshape(-1))
    remap = -np.ones(len(coordinates), dtype=np.int64)
    remap[used] = np.arange(len(used), dtype=np.int64)
    points = np.asarray(coordinates[used], dtype=np.float64)
    local_cells = remap[cells]
    n_cells = len(local_cells)
    vtk_cells = np.empty((n_cells, 9), dtype=np.int64)
    vtk_cells[:, 0] = 8
    vtk_cells[:, 1:] = local_cells
    grid = pv.UnstructuredGrid(
        vtk_cells.ravel(),
        np.full(n_cells, VTK_HEXAHEDRON, dtype=np.uint8),
        points,
    )
    return grid, used, active_elements


def save_comparison_vtu(
    path,
    coordinates,
    connectivity,
    node_mask,
    element_mask,
    fem_step,
    pred_step,
):
    grid, used_nodes, active_elements = build_active_grid(
        coordinates, connectivity, element_mask
    )
    node_mask = np.asarray(node_mask, dtype=bool)

    u_fem = np.asarray(fem_step["displacement"], dtype=np.float64)[used_nodes]
    u_pred = np.asarray(pred_step["displacement"], dtype=np.float64)[used_nodes]
    # Zero out inactive background DOFs that may still touch active cells.
    active_used = node_mask[used_nodes]
    u_fem = np.where(active_used[:, None], u_fem, 0.0)
    u_pred = np.where(active_used[:, None], u_pred, 0.0)

    grid.point_data["displacement_FEM"] = u_fem
    grid.point_data["displacement_Plasolver"] = u_pred
    grid.point_data["displacement_error"] = u_pred - u_fem
    grid.point_data["displacement_mag_FEM"] = np.linalg.norm(u_fem, axis=-1)
    grid.point_data["displacement_mag_Plasolver"] = np.linalg.norm(u_pred, axis=-1)
    grid.point_data["displacement_mag_error"] = np.abs(
        grid.point_data["displacement_mag_Plasolver"]
        - grid.point_data["displacement_mag_FEM"]
    )

    vm_fem = von_mises_cell(fem_step["stress"])[active_elements]
    vm_pred = von_mises_cell(pred_step["stress"])[active_elements]
    peeq_fem = peeq_cell(fem_step["peeq"])[active_elements]
    peeq_pred = peeq_cell(pred_step["peeq"])[active_elements]
    alpha_fem = von_mises_cell(fem_step["back_stress"])[active_elements]
    alpha_pred = von_mises_cell(pred_step["back_stress"])[active_elements]

    grid.cell_data["von_mises_FEM"] = vm_fem
    grid.cell_data["von_mises_Plasolver"] = vm_pred
    grid.cell_data["von_mises_error"] = np.abs(vm_pred - vm_fem)
    grid.cell_data["peeq_FEM"] = peeq_fem
    grid.cell_data["peeq_Plasolver"] = peeq_pred
    grid.cell_data["peeq_error"] = np.abs(peeq_pred - peeq_fem)
    grid.cell_data["back_stress_mises_FEM"] = alpha_fem
    grid.cell_data["back_stress_mises_Plasolver"] = alpha_pred
    grid.cell_data["back_stress_mises_error"] = np.abs(alpha_pred - alpha_fem)

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    grid.save(str(path))
    return path


def write_pvd(path, entries):
    """entries: list of (time, relative_vtu_path)."""
    lines = [
        '<?xml version="1.0"?>',
        '<VTKFile type="Collection" version="0.1" byte_order="LittleEndian">',
        "  <Collection>",
    ]
    for time, vtu_path in entries:
        lines.append(
            '    <DataSet timestep="{}" group="" part="0" file="{}"/>'.format(
                time, Path(vtu_path).name
            )
        )
    lines.extend(["  </Collection>", "</VTKFile>", ""])
    Path(path).write_text("\n".join(lines), encoding="utf-8")


def step_metrics(pred_step, fem_step, geometry):
    node_mask = geometry["node_mask"]
    element_mask = geometry["element_mask"]
    gp_mask = np.broadcast_to(element_mask[:, None], pred_step["peeq"].shape)
    return {
        "displacement_rel_l2": relative_l2(
            pred_step["displacement"],
            fem_step["displacement"],
            np.broadcast_to(node_mask[:, None], pred_step["displacement"].shape),
        ),
        "von_mises_rel_l2": relative_l2(
            mises(pred_step["stress"]),
            mises(fem_step["stress"]),
            gp_mask,
        ),
        "peeq_rel_l2": relative_l2(
            pred_step["peeq"],
            fem_step["peeq"],
            gp_mask,
        ),
        "back_stress_mises_rel_l2": relative_l2(
            mises(pred_step["back_stress"]),
            mises(fem_step["back_stress"]),
            gp_mask,
        ),
    }


def summarize_rows(rows, keys):
    summary = []
    steps = sorted({int(row["step"]) for row in rows})
    for step in steps:
        subset = [row for row in rows if int(row["step"]) == step]
        item = {"step": step, "count": len(subset)}
        for key in keys:
            values = np.asarray([row[key] for row in subset], dtype=np.float64)
            item["{}_mean".format(key)] = float(values.mean())
            item["{}_std".format(key)] = (
                float(values.std(ddof=1)) if values.size > 1 else 0.0
            )
        summary.append(item)
    return summary


def write_csv(path, rows):
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Predict with Plasolver on FEM-labeled trajectories and export "
            "ParaView VTU comparisons."
        )
    )
    parser.add_argument(
        "--data",
        default="data/80/fem_test_seed9026_10.h5",
        help="FEM-labeled HDF5 with trajectories to evaluate.",
    )
    parser.add_argument(
        "--checkpoint",
        default=(
            "runs/transolver_pino_material_nodes/50/physics_cycling_inputs/"
            "checkpoint_latest.pt"
        ),
    )
    parser.add_argument(
        "--output-dir",
        default=(
            "runs/transolver_pino_material_nodes/50/physics_cycling_inputs/"
            "paraview_fem_test_seed9026_10"
        ),
    )
    parser.add_argument(
        "--field-steps",
        nargs="+",
        type=int,
        default=[10, 20, 30, 40],
    )
    parser.add_argument(
        "--max-records",
        type=int,
        default=0,
        help="Use first N trajectories only. 0 means all.",
    )
    parser.add_argument(
        "--trajectory-id",
        default="",
        help="Export only this exact trajectory id. Empty means all trajectories.",
    )
    parser.add_argument(
        "--no-vtu",
        action="store_true",
        help="Compute selected-step metrics without writing ParaView files.",
    )
    parser.add_argument("--cpu", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    vtu_dir = output_dir / "vtu"
    if not args.no_vtu:
        vtu_dir.mkdir(parents=True, exist_ok=True)

    model_device = torch.device(
        "cpu" if args.cpu or not torch.cuda.is_available() else "cuda"
    )
    physics_device = torch.device("cpu")

    store = TrajectoryStore(args.data)
    checkpoint = torch.load(
        args.checkpoint, map_location=model_device, weights_only=False
    )
    model = model_from_config(checkpoint["model_config"]).to(model_device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    material = Material(**checkpoint["material"])
    physics = IncrementalPlasticity(
        store.mesh,
        material,
        checkpoint.get("length", 4.0),
        checkpoint.get("height", 4.0),
        checkpoint.get("depth", 4.0),
    ).to(physics_device)

    displacement_mode = checkpoint.get("displacement_mode") or "incremental"
    boundary_ansatz = checkpoint.get("boundary_ansatz", "direct")
    loading_mode = checkpoint.get(
        "loading_mode", getattr(store, "loading_mode", "displacement")
    )
    field_steps = [int(step) for step in args.field_steps]
    records = list(store.records)
    if args.trajectory_id:
        records = [
            record
            for record in records
            if record.trajectory_id == args.trajectory_id
        ]
        if not records:
            raise ValueError(
                "Trajectory was not found in the dataset: {}".format(
                    args.trajectory_id
                )
            )
    if args.max_records > 0:
        records = records[: args.max_records]

    metric_keys = (
        "displacement_rel_l2",
        "von_mises_rel_l2",
        "peeq_rel_l2",
        "back_stress_mises_rel_l2",
    )
    step_rows = []
    manifest = {
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "data": str(Path(args.data).resolve()),
        "field_steps": field_steps,
        "displacement_mode": displacement_mode,
        "boundary_ansatz": boundary_ansatz,
        "loading_mode": loading_mode,
        "model_device": str(model_device),
        "physics_device": str(physics_device),
        "trajectories": [],
    }

    for index, record in enumerate(records, start=1):
        print(
            "[{}/{}] Predicting {}".format(index, len(records), record.trajectory_id),
            flush=True,
        )
        batch = store.physics_batch([record], physics_device)
        prediction = predict_selected_steps(
            model,
            physics,
            batch,
            model_device,
            field_steps,
            displacement_mode,
            boundary_ansatz,
            loading_mode,
        )
        fem = load_fem_steps(args.data, record.trajectory_id, field_steps)
        geometry = store.geometry(record.geometry_id)
        schedule = load_schedule(fem)
        case_dir = vtu_dir / record.trajectory_id
        if not args.no_vtu:
            case_dir.mkdir(parents=True, exist_ok=True)
        pvd_entries = []
        valid_steps = [
            step for step in field_steps if 0 < step < len(schedule)
        ]
        for step in valid_steps:
            if not args.no_vtu:
                vtu_name = "step_{:04d}_fem_vs_plasolver.vtu".format(step)
                vtu_path = case_dir / vtu_name
                save_comparison_vtu(
                    vtu_path,
                    store.mesh["coordinates"],
                    store.mesh["connectivity"],
                    geometry["node_mask"],
                    geometry["element_mask"],
                    {
                        "displacement": fem["displacement"][step],
                        "stress": fem["stress"][step],
                        "peeq": fem["peeq"][step],
                        "back_stress": fem["back_stress"][step],
                    },
                    prediction[step],
                )
                pvd_entries.append((float(step), vtu_name))
            metrics = step_metrics(
                prediction[step],
                {
                    "displacement": fem["displacement"][step],
                    "stress": fem["stress"][step],
                    "peeq": fem["peeq"][step],
                    "back_stress": fem["back_stress"][step],
                },
                geometry,
            )
            row = {
                "trajectory_id": record.trajectory_id,
                "geometry_id": record.geometry_id,
                "step": step,
                **metrics,
            }
            step_rows.append(row)
            print(
                "  step {:02d}: u={:.3e} vm={:.3e} peeq={:.3e} alpha={:.3e}".format(
                    step,
                    metrics["displacement_rel_l2"],
                    metrics["von_mises_rel_l2"],
                    metrics["peeq_rel_l2"],
                    metrics["back_stress_mises_rel_l2"],
                ),
                flush=True,
            )
        if not args.no_vtu:
            write_pvd(case_dir / "fem_vs_plasolver.pvd", pvd_entries)
        manifest["trajectories"].append(
            {
                "trajectory_id": record.trajectory_id,
                "geometry_id": record.geometry_id,
                "pvd": (
                    str((case_dir / "fem_vs_plasolver.pvd").resolve())
                    if not args.no_vtu else None
                ),
                "steps": valid_steps,
            }
        )

    write_csv(output_dir / "step_metrics.csv", step_rows)
    summary_rows = summarize_rows(step_rows, metric_keys)
    write_csv(output_dir / "step_metrics_summary.csv", summary_rows)
    with open(output_dir / "manifest.json", "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)

    print("Saved ParaView files to {}".format(output_dir.resolve()), flush=True)
    for row in summary_rows:
        print(
            "step {:02d} mean rel-L2 | u={:.3e} vm={:.3e} peeq={:.3e} alpha={:.3e}".format(
                int(row["step"]),
                row["displacement_rel_l2_mean"],
                row["von_mises_rel_l2_mean"],
                row["peeq_rel_l2_mean"],
                row["back_stress_mises_rel_l2_mean"],
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
