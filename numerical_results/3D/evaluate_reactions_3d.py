"""Compare three-axis Plasolver reaction forces with FEM trajectories."""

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
from physics import IncrementalPlasticity


AXES = ("Rx", "Ry", "Rz")
COLORS = ("#155E9B", "#C45A2A", "#7557A8")


def rollout_reaction(model, physics, store, record, checkpoint, device):
    batch = store.physics_batch([record], device)
    schedule = batch["schedule"]
    displacement = torch.zeros(1, len(physics.coordinates), 3, dtype=torch.float64, device=device)
    state = physics.zero_state(1)
    coordinates, node_indices, token_mask = prepare_model_inputs(model, physics, batch)
    displacement_mode = checkpoint.get("displacement_mode") or "incremental"
    boundary_ansatz = checkpoint.get("boundary_ansatz", "direct")
    loading_mode = checkpoint.get("loading_mode", store.loading_mode)
    prediction = [np.zeros(3, dtype=np.float64)]
    model.eval()
    with torch.inference_mode():
        for step in range(1, schedule.shape[1]):
            current = schedule[:, step - 1]
            delta = schedule[:, step] - current
            features = model_node_features(
                model, physics, displacement, state, batch, node_indices, token_mask,
                current, delta, loading_mode,
            )
            raw = model(coordinates, features, token_mask)
            raw = full_model_output(model, physics, raw, batch, node_indices, token_mask)
            displacement = apply_model_displacement(
                physics, raw, batch, displacement, schedule[:, step], delta,
                displacement_mode, boundary_ansatz, loading_mode,
            )
            _, state, fields = physics.step(displacement, state, batch["element_mask"])
            prediction.append(fields["reaction"][0].detach().cpu().numpy())
            displacement = displacement.detach()
            state = state.detach()
    with h5py.File(store.path, "r") as handle:
        fem = np.asarray(handle["trajectories"][record.trajectory_id]["reaction"])
    return np.asarray(prediction), fem


def configure_matplotlib():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
        "svg.fonttype": "none", "pdf.fonttype": 42, "font.size": 7,
        "axes.linewidth": 0.8, "axes.spines.right": False, "axes.spines.top": False,
        "legend.frameon": False,
    })
    return plt


def save_all(fig, base, tiff=False):
    fig.savefig(base.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(base.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(base.with_suffix(".svg"), bbox_inches="tight")
    if tiff:
        fig.savefig(base.with_suffix(".tiff"), dpi=600, bbox_inches="tight")


def _short_case_label(trajectory_id):
    return trajectory_id.replace("geometry_", "g").replace(
        "__path_0000__cycling__mixed", ""
    )


def _equal_3d_limits(axis, *curves):
    stacked = np.concatenate([np.asarray(curve) for curve in curves], axis=0)
    lo = stacked.min(axis=0)
    hi = stacked.max(axis=0)
    center = 0.5 * (lo + hi)
    half = 0.5 * np.max(hi - lo)
    half = max(float(half), 1e-6)
    pad = 0.08 * half
    half = half + pad
    axis.set_xlim(center[0] - half, center[0] + half)
    axis.set_ylim(center[1] - half, center[1] + half)
    axis.set_zlim(center[2] - half, center[2] + half)


def plot_histories(histories, output_base):
    """Plot Rx–Ry–Rz reaction paths in 3D: FEM solid vs Plasolver dashed."""
    plt = configure_matplotlib()
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

    n_cases = len(histories)
    n_cols = min(5, max(n_cases, 1))
    n_rows = int(np.ceil(n_cases / n_cols))
    figure = plt.figure(figsize=(2.55 * n_cols, 2.45 * n_rows))
    for index, item in enumerate(histories):
        axis = figure.add_subplot(n_rows, n_cols, index + 1, projection="3d")
        fem = np.asarray(item["fem"], dtype=np.float64)
        pred = np.asarray(item["prediction"], dtype=np.float64)
        axis.plot(
            fem[:, 0],
            fem[:, 1],
            fem[:, 2],
            color="#2E4057",
            lw=1.45,
            label="FEM",
        )
        axis.plot(
            pred[:, 0],
            pred[:, 1],
            pred[:, 2],
            color="#C84C3A",
            lw=1.25,
            ls="--",
            label="Plasolver",
        )
        axis.scatter(
            fem[0, 0],
            fem[0, 1],
            fem[0, 2],
            c="#3A7D44",
            s=14,
            depthshade=False,
            label="Start",
            zorder=5,
        )
        axis.scatter(
            fem[-1, 0],
            fem[-1, 1],
            fem[-1, 2],
            c="#B23A48",
            s=14,
            depthshade=False,
            label="End",
            zorder=5,
        )
        _equal_3d_limits(axis, fem, pred)
        axis.set_xlabel(r"$R_x$", labelpad=-2, fontsize=7)
        axis.set_ylabel(r"$R_y$", labelpad=-2, fontsize=7)
        axis.set_zlabel(r"$R_z$", labelpad=-2, fontsize=7)
        axis.tick_params(labelsize=5.5, pad=-2)
        axis.set_title(_short_case_label(item["trajectory_id"]), fontsize=7, pad=2)
        axis.view_init(elev=22, azim=-55)
        axis.xaxis.pane.fill = False
        axis.yaxis.pane.fill = False
        axis.zaxis.pane.fill = False
        axis.grid(True, linewidth=0.4, alpha=0.45)
    handles, labels = figure.axes[0].get_legend_handles_labels()
    figure.legend(
        handles,
        labels,
        loc="upper center",
        ncol=4,
        fontsize=7,
        bbox_to_anchor=(0.5, 1.02),
    )
    figure.suptitle(
        "Three-axis reaction path: FEM (solid) vs Plasolver (dashed)",
        fontsize=10,
        y=1.06,
    )
    figure.tight_layout(pad=0.8, rect=(0, 0, 1, 0.96))
    save_all(figure, output_base)
    plt.close(figure)


def plot_errors(summary, selected_steps, output_base):
    plt = configure_matplotlib()
    figure, axes = plt.subplots(1, 3, figsize=(8.5, 2.7), sharex=True)
    for component, (axis, label, color) in enumerate(zip(axes, AXES, COLORS)):
        values = np.asarray([row["relative_l2_" + label] for row in summary]) * 100.0
        steps = np.asarray([row["step"] for row in summary])
        axis.plot(steps, values, color=color, lw=1.6)
        mask = np.isin(steps, selected_steps)
        axis.scatter(steps[mask], values[mask], color=color, s=20, zorder=3)
        axis.set_title(label, fontsize=8)
        axis.set_xlabel("Load step")
        axis.set_ylabel("Relative $L_2$ error (%)")
        axis.grid(axis="y", color="#D8D8D8", lw=0.55)
    figure.suptitle("Global reaction-force error across 10 held-out FEM trajectories", fontsize=9)
    figure.tight_layout(pad=1.2)
    save_all(figure, output_base, tiff=True)
    plt.close(figure)


def main(args):
    device = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    store = TrajectoryStore(args.data)
    model = model_from_config(checkpoint["model_config"]).to(device)
    model.load_state_dict(checkpoint["model_state"])
    material = Material(**checkpoint["material"])
    physics = IncrementalPlasticity(
        store.mesh, material, checkpoint.get("length", 4.0), checkpoint.get("height", 4.0),
        checkpoint.get("depth", 4.0),
    ).to(device)
    histories = []
    for index, record in enumerate(store.records, start=1):
        prediction, fem = rollout_reaction(model, physics, store, record, checkpoint, device)
        histories.append({"trajectory_id": record.trajectory_id, "prediction": prediction, "fem": fem})
        print("[{}/{}] {}".format(index, len(store.records), record.trajectory_id), flush=True)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    long_rows = []
    for item in histories:
        for step, (predicted, reference) in enumerate(zip(item["prediction"], item["fem"])):
            for component, label in enumerate(AXES):
                long_rows.append({
                    "trajectory_id": item["trajectory_id"], "step": step, "axis": label,
                    "fem_reaction": float(reference[component]),
                    "plasolver_reaction": float(predicted[component]),
                    "absolute_error": float(abs(predicted[component] - reference[component])),
                })
    with (output_dir / "reaction_histories.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=tuple(long_rows[0]))
        writer.writeheader(); writer.writerows(long_rows)

    summary = []
    for step in range(histories[0]["fem"].shape[0]):
        row = {"step": step}
        for component, label in enumerate(AXES):
            prediction = np.asarray([item["prediction"][step, component] for item in histories])
            reference = np.asarray([item["fem"][step, component] for item in histories])
            row["relative_l2_" + label] = float(np.linalg.norm(prediction - reference) / max(np.linalg.norm(reference), 1e-30))
            row["mean_absolute_error_" + label] = float(np.mean(np.abs(prediction - reference)))
        summary.append(row)
    with (output_dir / "reaction_error_summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=tuple(summary[0]))
        writer.writeheader(); writer.writerows(summary)
    selected = tuple(int(value) for value in args.selected_steps.split(","))
    plot_histories(histories, output_dir / "reaction_histories_fem_vs_plasolver")
    plot_errors(summary, selected, output_dir / "reaction_relative_error")
    print("Saved reaction comparison to {}".format(output_dir), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Compare three-axis Plasolver reaction forces with FEM trajectories."
    )
    parser.add_argument(
        "--data",
        default="data/80/fem_test_seed9026_10.h5",
        help="FEM-labeled HDF5 used for reaction comparison.",
    )
    parser.add_argument(
        "--checkpoint",
        default=(
            "runs/transolver_pino_material_nodes/50/physics_cycling_inputs/"
            "checkpoint_best.pt"
        ),
        help="Plasolver checkpoint.",
    )
    parser.add_argument(
        "--output-dir",
        default=(
            "runs/transolver_pino_material_nodes/50/physics_cycling_inputs/"
            "reaction_comparison"
        ),
        help="Directory for CSV tables and reaction-path figures.",
    )
    parser.add_argument(
        "--selected-steps",
        default="10,20,30,40",
        help="Comma-separated load steps marked on the error plot.",
    )
    parser.add_argument("--cpu", action="store_true")
    main(parser.parse_args())
