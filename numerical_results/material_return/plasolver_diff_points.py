"""Test Plasolver cross-point capability by thinning active mesh tokens.

Mirrors the PFEM ``PFEM_diff_points.py`` protocol for this plasticity stack:
for one trajectory, keep 10%%..100%% of active nodes as Transolver tokens,
nearest-neighbour fill the remaining active nodes, roll out the incremental
plasticity loop, and compare against FEM on the subsampled points.
"""

from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib import gridspec
from scipy.spatial import cKDTree

from data import TrajectoryStore
from evaluate import (
    apply_model_displacement,
    full_model_output,
    model_from_config,
    model_node_features,
    prepare_model_inputs,
    relative_l2,
)
from mechanics import Material
from physics import IncrementalPlasticity, material_from_batch

DEFAULT_RATIOS = tuple(round(index / 100.0, 2) for index in range(1, 101))
FIELD_CMAP = "viridis"
ERROR_CMAP = "magma"


def load_bundle(checkpoint_path, store, device):
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model = model_from_config(checkpoint["model_config"]).to(device)
    model.load_state_dict(checkpoint["model_state"])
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
        "displacement_mode": checkpoint.get("displacement_mode") or "incremental",
        "boundary_ansatz": checkpoint.get("boundary_ansatz", "direct"),
        "loading_mode": checkpoint.get(
            "loading_mode", getattr(store, "loading_mode", "displacement")
        ),
        "evaluation_step": int(checkpoint.get("evaluation_step", 20)),
    }


def select_record(store, trajectory_id=None, geometry_id=None):
    if trajectory_id is not None:
        for record in store.records:
            if record.trajectory_id == trajectory_id:
                return record
        raise ValueError("Unknown trajectory_id: {}".format(trajectory_id))
    if geometry_id is not None:
        for record in store.records:
            if record.geometry_id == geometry_id:
                return record
        raise ValueError("Unknown geometry_id: {}".format(geometry_id))
    return store.records[0]


def thin_active_tokens(batch, ratio, seed):
    """Return a copy of ``batch`` with randomly thinned active Transolver tokens."""
    ratio = float(ratio)
    active = batch["active_node_indices"][0].detach().cpu().numpy()
    token_mask = batch["token_mask"][0].detach().cpu().numpy().astype(bool)
    active = active[token_mask]
    if active.size == 0:
        raise ValueError("Batch has no active nodes to subsample.")

    keep = active.size if ratio >= 0.999 else max(1, int(round(active.size * ratio)))
    keep = min(keep, active.size)
    rng = np.random.default_rng(seed)
    chosen = np.sort(rng.choice(active.size, size=keep, replace=False))
    kept_nodes = active[chosen].astype(np.int64)

    device = batch["schedule"].device
    thinned = dict(batch)
    thinned["active_node_indices"] = torch.as_tensor(
        kept_nodes[None], dtype=torch.long, device=device
    )
    thinned["token_mask"] = torch.ones(
        (1, keep), dtype=torch.float32, device=device
    )
    thinned["kept_node_indices"] = kept_nodes
    return thinned


def fill_unsampled_active_nodes(field, coordinates, node_mask, known_indices):
    """Nearest-neighbour fill of active nodes that were not model tokens."""
    output = field.clone()
    node_mask = np.asarray(node_mask, dtype=bool)
    known = np.asarray(known_indices, dtype=np.int64)
    if known.size == 0:
        return output

    active = np.flatnonzero(node_mask)
    unknown = active[~np.isin(active, known)]
    if unknown.size == 0:
        return output

    coords = coordinates.detach().cpu().numpy()
    tree = cKDTree(coords[known])
    _, neighbour = tree.query(coords[unknown], k=1)
    source = known[np.asarray(neighbour, dtype=np.int64)]
    output[0, unknown] = output[0, source]
    return output


def predict_with_token_ratio(
    model,
    physics,
    batch,
    ratio,
    seed,
    displacement_mode="incremental",
    boundary_ansatz="distance",
    loading_mode="displacement",
):
    thinned = thin_active_tokens(batch, ratio, seed)
    kept = thinned["kept_node_indices"]
    schedule = thinned["schedule"]
    steps = schedule.shape[1] - 1
    nodes = len(physics.coordinates)
    displacement = torch.zeros(
        1, nodes, 2, dtype=torch.float64, device=schedule.device
    )
    state = physics.zero_state(1)
    coordinates, node_indices, model_token_mask = prepare_model_inputs(
        model, physics, thinned
    )
    node_mask_np = thinned["node_mask"][0].detach().cpu().numpy().astype(bool)

    displacements = [displacement[0].cpu().numpy()]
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
                thinned,
                node_indices,
                model_token_mask,
                current,
                delta,
                loading_mode,
            )
            raw = model(coordinates, features, model_token_mask)
            raw = full_model_output(
                model,
                physics,
                raw,
                thinned,
                node_indices,
                model_token_mask,
            )
            if ratio < 0.999:
                raw = fill_unsampled_active_nodes(
                    raw,
                    physics.coordinates,
                    node_mask_np,
                    kept,
                )
            displacement = apply_model_displacement(
                physics,
                raw,
                thinned,
                displacement,
                schedule[:, step + 1],
                delta,
                displacement_mode,
                boundary_ansatz,
                loading_mode,
            )
            _, state, _fields = physics.step(
                displacement,
                state,
                thinned["element_mask"],
                material=material_from_batch(thinned),
            )
            displacements.append(displacement[0].cpu().numpy())
            displacement = displacement.detach()
            state = state.detach()

    return {
        "displacement": np.asarray(displacements),
        "kept_node_indices": kept,
        "num_points": int(kept.size),
    }


def displacement_errors(prediction, reference, node_indices):
    node_indices = np.asarray(node_indices, dtype=np.int64)
    pred = np.asarray(prediction)[node_indices]
    ref = np.asarray(reference)[node_indices]
    err = pred - ref
    mag_pred = np.linalg.norm(pred, axis=-1)
    mag_ref = np.linalg.norm(ref, axis=-1)
    mag_err = np.abs(mag_pred - mag_ref)
    return {
        "u_pred": pred[:, 0],
        "v_pred": pred[:, 1],
        "u_ref": ref[:, 0],
        "v_ref": ref[:, 1],
        "u_err": err[:, 0],
        "v_err": err[:, 1],
        "mag_pred": mag_pred,
        "mag_ref": mag_ref,
        "mag_err": mag_err,
        "rel_l2_u": relative_l2(pred[:, 0], ref[:, 0]),
        "rel_l2_v": relative_l2(pred[:, 1], ref[:, 1]),
        "rel_l2_mag": relative_l2(mag_pred, mag_ref),
        "rel_l2_vec": relative_l2(pred, ref),
    }


def create_4row_grid_plot_points(
    x_list,
    y_list,
    point_count_list,
    ref_list,
    pred_list,
    err_list,
    filename,
    cmap=FIELD_CMAP,
    error_cmap=ERROR_CMAP,
    dpi=150,
):
    n_samples = len(x_list)
    fig = plt.figure(figsize=(2.1 * n_samples + 1.0, 7.0))
    gs = gridspec.GridSpec(
        4,
        n_samples + 1,
        figure=fig,
        width_ratios=[1] * n_samples + [0.08],
        height_ratios=[0.45, 1, 1, 1],
        wspace=0.05,
        hspace=0.08,
    )

    for col_idx in range(n_samples):
        ax = fig.add_subplot(gs[0, col_idx])
        ax.text(
            0.5,
            0.5,
            "{} pts".format(point_count_list[col_idx]),
            fontsize=11,
            ha="center",
            va="center",
            transform=ax.transAxes,
            fontweight="bold",
        )
        ax.set_aspect("equal")
        ax.axis("off")

    row_data = (
        (1, ref_list, cmap, True),
        (2, pred_list, cmap, True),
        (3, err_list, error_cmap, False),
    )
    for row_idx, values, row_cmap, share_scale in row_data:
        if share_scale:
            vmin = min(float(np.min(item)) for item in values)
            vmax = max(float(np.max(item)) for item in values)
        else:
            vmin = min(float(np.min(item)) for item in values)
            vmax = max(float(np.max(item)) for item in values)
        if abs(vmax - vmin) < 1e-15:
            vmax = vmin + 1e-12
        for col_idx in range(n_samples):
            ax = fig.add_subplot(gs[row_idx, col_idx])
            ax.scatter(
                x_list[col_idx],
                y_list[col_idx],
                c=values[col_idx],
                s=2.5,
                cmap=row_cmap,
                vmin=vmin,
                vmax=vmax,
                edgecolors="none",
            )
            ax.set_aspect("equal")
            ax.axis("off")
        cax = fig.add_subplot(gs[row_idx, n_samples])
        sm = plt.cm.ScalarMappable(
            cmap=row_cmap, norm=plt.Normalize(vmin=vmin, vmax=vmax)
        )
        sm.set_array([])
        cbar = plt.colorbar(sm, cax=cax)
        cbar.ax.tick_params(labelsize=9)

    Path(filename).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(filename, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("Saved {}".format(filename))


def run_single(args):
    device = torch.device(
        "cpu" if args.cpu or not torch.cuda.is_available() else "cuda"
    )
    store = TrajectoryStore(args.data)
    record = select_record(
        store,
        trajectory_id=args.trajectory_id,
        geometry_id=args.geometry_id,
    )
    bundle = load_bundle(args.checkpoint, store, device)
    batch = store.physics_batch([record], device)
    fem = store.fem_fields(record)
    coordinates = store.mesh["coordinates"]
    step = (
        args.step
        if args.step is not None
        else bundle["evaluation_step"]
    )
    schedule_len = len(fem.get("load_schedule", fem.get("displacement_schedule")))
    if step <= 0 or step >= schedule_len:
        raise ValueError(
            "Step {} out of range for {} (len={}).".format(
                step, record.trajectory_id, schedule_len
            )
        )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    ratios = list(args.ratios) if args.ratios else list(DEFAULT_RATIOS)

    print("trajectory:", record.trajectory_id)
    print("device:", device)
    print("step:", step)
    print("ratios:", ratios)

    rows = []
    x_list, y_list, counts = [], [], []
    ux_ref, ux_pred, ux_err = [], [], []
    uy_ref, uy_pred, uy_err = [], [], []
    um_ref, um_pred, um_err = [], [], []

    for index, ratio in enumerate(ratios):
        prediction = predict_with_token_ratio(
            bundle["model"],
            bundle["physics"],
            batch,
            ratio,
            seed=args.seed + index,
            displacement_mode=bundle["displacement_mode"],
            boundary_ansatz=bundle["boundary_ansatz"],
            loading_mode=bundle["loading_mode"],
        )
        kept = prediction["kept_node_indices"]
        metrics = displacement_errors(
            prediction["displacement"][step],
            fem["displacement"][step],
            kept,
        )
        xy = coordinates[kept]
        print(
            "[{}/{}] ratio={:.0%} points={} rel_l2_mag={:.3e}".format(
                index + 1,
                len(ratios),
                ratio,
                prediction["num_points"],
                metrics["rel_l2_mag"],
            ),
            flush=True,
        )
        rows.append(
            {
                "trajectory_id": record.trajectory_id,
                "geometry_id": record.geometry_id,
                "sampling_ratio": ratio,
                "num_points": prediction["num_points"],
                "step": step,
                "rel_l2_u": metrics["rel_l2_u"],
                "rel_l2_v": metrics["rel_l2_v"],
                "rel_l2_mag": metrics["rel_l2_mag"],
                "rel_l2_vec": metrics["rel_l2_vec"],
            }
        )
        x_list.append(xy[:, 0])
        y_list.append(xy[:, 1])
        counts.append(prediction["num_points"])
        ux_ref.append(metrics["u_ref"])
        ux_pred.append(metrics["u_pred"])
        ux_err.append(np.abs(metrics["u_err"]))
        uy_ref.append(metrics["v_ref"])
        uy_pred.append(metrics["v_pred"])
        uy_err.append(np.abs(metrics["v_err"]))
        um_ref.append(metrics["mag_ref"])
        um_pred.append(metrics["mag_pred"])
        um_err.append(metrics["mag_err"])

    create_4row_grid_plot_points(
        x_list,
        y_list,
        counts,
        um_ref,
        um_pred,
        um_err,
        output_dir / "umag_4row_grid_points_comparison.png",
        dpi=args.dpi,
    )
    create_4row_grid_plot_points(
        x_list,
        y_list,
        counts,
        ux_ref,
        ux_pred,
        ux_err,
        output_dir / "ux_4row_grid_points_comparison.png",
        dpi=args.dpi,
    )
    create_4row_grid_plot_points(
        x_list,
        y_list,
        counts,
        uy_ref,
        uy_pred,
        uy_err,
        output_dir / "uy_4row_grid_points_comparison.png",
        dpi=args.dpi,
    )

    csv_path = output_dir / "summary_metrics.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print("Saved {}".format(csv_path))
    print("Results under {}".format(output_dir))


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Plasolver cross-point test on one trajectory "
            "(token subsampling 10%%-100%%)."
        )
    )
    parser.add_argument(
        "--data",
        default=str(Path("data") / "100" / "displacement_cycling_plasticity.h5"),
    )
    parser.add_argument(
        "--checkpoint",
        default=str(
            Path("runs")
            / "transolver_pino_material_nodes"
            / "100"
            / "displacement_cycling_plasticity"
            / "checkpoint_latest.pt"
        ),
    )
    parser.add_argument(
        "--output-dir",
        default=str(
            Path("figures")
            / "plasolver_diff_points"
            / "single_example"
        ),
    )
    parser.add_argument("--trajectory-id", default=None)
    parser.add_argument("--geometry-id", default="geometry_0000")
    parser.add_argument("--step", type=int, default=None)
    parser.add_argument(
        "--ratios",
        nargs="+",
        type=float,
        default=None,
        help="Sampling ratios. Default: 0.01 0.02 ... 1.00 (1%% steps).",
    )
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--dpi", type=int, default=150)
    parser.add_argument("--cpu", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    run_single(parse_args())
