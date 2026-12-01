"""Export orthogonal internal displacement slices for FEM--Plasolver comparison."""
import argparse
from pathlib import Path

import h5py
import numpy as np
import torch

from data import TrajectoryStore
from evaluate import apply_model_displacement, full_model_output, model_from_config, model_node_features, prepare_model_inputs
from mechanics import Material
from physics import IncrementalPlasticity


def predict_selected(model, physics, store, record, checkpoint, device, selected_steps):
    batch = store.physics_batch([record], device)
    schedule = batch["schedule"]
    displacement = torch.zeros(1, len(physics.coordinates), 3, dtype=torch.float64, device=device)
    state = physics.zero_state(1)
    coordinates, indices, tokens = prepare_model_inputs(model, physics, batch)
    mode = checkpoint.get("displacement_mode") or "incremental"
    ansatz = checkpoint.get("boundary_ansatz", "direct")
    loading = checkpoint.get("loading_mode", store.loading_mode)
    outputs = {}
    model.eval()
    with torch.inference_mode():
        for step in range(1, max(selected_steps) + 1):
            current = schedule[:, step - 1]; delta = schedule[:, step] - current
            features = model_node_features(model, physics, displacement, state, batch, indices, tokens, current, delta, loading)
            raw = full_model_output(model, physics, model(coordinates, features, tokens), batch, indices, tokens)
            displacement = apply_model_displacement(physics, raw, batch, displacement, schedule[:, step], delta, mode, ansatz, loading)
            _, state, _ = physics.step(displacement, state, batch["element_mask"])
            if step in selected_steps:
                outputs[step] = torch.linalg.vector_norm(displacement[0], dim=-1).cpu().numpy()
            displacement = displacement.detach(); state = state.detach()
    return outputs


def internal_indices(element_mask):
    solid = np.asarray(element_mask, dtype=bool)
    nz, ny, nx = solid.shape
    candidates = {
        "x": (~solid).sum(axis=(0, 1)),
        "y": (~solid).sum(axis=(0, 2)),
        "z": (~solid).sum(axis=(1, 2)),
    }
    out = {}
    for axis, counts in candidates.items():
        valid = counts.copy(); valid[0] = -1; valid[-1] = -1
        index = int(np.argmax(valid))
        out[axis] = index if valid[index] >= 0 else len(counts) // 2
    return out


def slice_data(volume, node_mask, plane, index):
    if plane == "x":
        values, mask, xlabel, ylabel = volume[:, :, index], node_mask[:, :, index], "y", "z"
    elif plane == "y":
        values, mask, xlabel, ylabel = volume[:, index, :], node_mask[:, index, :], "x", "z"
    else:
        values, mask, xlabel, ylabel = volume[index, :, :], node_mask[index, :, :], "x", "y"
    result = np.asarray(values, dtype=np.float64).copy()
    result[~mask] = np.nan
    return result, xlabel, ylabel


def make_plot(record, fem, predicted, geometry, selected_steps, node_shape, indices, output_base):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family":"sans-serif", "font.sans-serif":["Arial","DejaVu Sans"], "font.size":7, "svg.fonttype":"none", "pdf.fonttype":42})
    node_mask = geometry["node_mask"].reshape(node_shape)
    plane_names = ("x", "y", "z")
    figure, axes = plt.subplots(3, 2 * len(selected_steps), figsize=(16.0, 6.2))
    for row, plane in enumerate(plane_names):
        all_values = []
        for step in selected_steps:
            for values in (fem[step], predicted[step]):
                cut, _, _ = slice_data(values.reshape(node_shape), node_mask, plane, indices[plane])
                all_values.append(cut[np.isfinite(cut)])
        concatenated = np.concatenate(all_values)
        vmin = max(0.0, float(np.quantile(concatenated, 0.005)))
        vmax = float(np.quantile(concatenated, 0.995))
        if vmax <= vmin: vmax = vmin + 1e-12
        image = None
        for step_col, step in enumerate(selected_steps):
            for source_col, (source, values) in enumerate((("FEM", fem[step]), ("Plasolver", predicted[step]))):
                axis = axes[row, 2 * step_col + source_col]
                cut, xlabel, ylabel = slice_data(values.reshape(node_shape), node_mask, plane, indices[plane])
                image = axis.imshow(cut, origin="lower", cmap="viridis", vmin=vmin, vmax=vmax, interpolation="nearest")
                axis.set_xticks([]); axis.set_yticks([])
                for spine in axis.spines.values(): spine.set_visible(False)
                if row == 0:
                    axis.set_title("Step {}\n{}".format(step, source), fontsize=7)
                if source_col == 0:
                    axis.set_ylabel("{}-slice ({}={})\n{}".format(plane, plane, indices[plane], ylabel), fontsize=7)
        color_axis = figure.add_axes([0.95, 0.70 - 0.30 * row, 0.008, 0.18])
        colorbar = figure.colorbar(image, cax=color_axis)
        colorbar.ax.tick_params(labelsize=5.5, length=2)
        colorbar.set_label("|u|", fontsize=6)
    figure.suptitle("{} | internal orthogonal displacement slices".format(record.trajectory_id), fontsize=10, y=0.995)
    figure.subplots_adjust(left=0.06, right=0.94, top=0.91, bottom=0.04, wspace=0.06, hspace=0.16)
    for suffix, options in (("png", {"dpi":300}), ("pdf", {}), ("svg", {})):
        figure.savefig(output_base.with_suffix("." + suffix), bbox_inches="tight", **options)
    plt.close(figure)


def main(args):
    device = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")
    selected_steps = tuple(args.steps)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    store = TrajectoryStore(args.data)
    model = model_from_config(checkpoint["model_config"]).to(device)
    model.load_state_dict(checkpoint["model_state"])
    physics = IncrementalPlasticity(store.mesh, Material(**checkpoint["material"]), checkpoint.get("length",4.0), checkpoint.get("height",4.0), checkpoint.get("depth",4.0)).to(device)
    coords = store.mesh["coordinates"]
    nx, ny, nz = (len(np.unique(coords[:, i])) - 1 for i in range(3))
    node_shape = (nz + 1, ny + 1, nx + 1)
    out = Path(args.output_dir); out.mkdir(parents=True, exist_ok=True)
    records = store.records[:args.max_records] if args.max_records else store.records
    with h5py.File(store.path, "r") as handle:
        for number, record in enumerate(records, 1):
            predicted = predict_selected(model, physics, store, record, checkpoint, device, selected_steps)
            group = handle["trajectories"][record.trajectory_id]
            fem = {step: np.linalg.norm(group["displacement"][step], axis=-1) for step in selected_steps}
            geometry = store.geometry(record.geometry_id)
            indices = internal_indices(geometry["element_mask"].reshape(nz, ny, nx))
            make_plot(record, fem, predicted, geometry, selected_steps, node_shape, indices, out / "case_{:02d}_displacement_internal_slices".format(number))
            print("[{}/{}] {} | planes {}".format(number, len(records), record.trajectory_id, indices), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True); parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output-dir", default="evaluation/displacement_internal_slices")
    parser.add_argument("--steps", nargs="+", type=int, default=[10,20,30,40])
    parser.add_argument("--max-records", type=int, default=0); parser.add_argument("--cpu", action="store_true")
    main(parser.parse_args())
