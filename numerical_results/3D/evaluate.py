import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np
import torch
from matplotlib.collections import PolyCollection

matplotlib.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
        "font.size": 7,
        "axes.titlesize": 8,
        "axes.labelsize": 7,
        "axes.linewidth": 0.7,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.labelsize": 6.5,
        "ytick.labelsize": 6.5,
        "xtick.major.size": 3,
        "ytick.major.size": 3,
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "legend.fontsize": 6.5,
        "legend.frameon": False,
        "lines.linewidth": 1.35,
        "lines.markersize": 3,
        "savefig.dpi": 400,
        "savefig.facecolor": "white",
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
    }
)

NATURE_COLORS = {
    "fem": "#2E4057",
    "prediction": "#C84C3A",
    "x": "#3A6EA5",
    "y": "#D98C3F",
    "start": "#3A7D44",
    "end": "#B23A48",
    "grid": "#D8DDE6",
}
PATH_COLORS = ("#3A6EA5", "#D98C3F", "#3A7D44", "#B23A48", "#6F4E7C")
NATURE_FIELD_CMAP = "viridis"
NATURE_ERROR_CMAP = "magma"
NATURE_DPI = 400


def _style_axis(axis, grid=True):
    axis.tick_params(direction="out", length=3, width=0.7, pad=2)
    if grid:
        axis.grid(True, color=NATURE_COLORS["grid"], linewidth=0.45, alpha=0.65)
        axis.set_axisbelow(True)


def _style_path_axis(axis):
    axis.title.set_fontsize(10.0)
    axis.xaxis.label.set_size(9.2)
    axis.yaxis.label.set_size(9.2)
    axis.tick_params(labelsize=8.5)


def _legend(axis, *args, fontsize=8.5, **kwargs):
    legend = axis.legend(*args, **kwargs)
    for text in legend.get_texts():
        text.set_fontsize(fontsize)
    return legend


def _style_field_axis(axis):
    axis.set_aspect("equal")
    axis.set_xticks([])
    axis.set_yticks([])
    for spine in axis.spines.values():
        spine.set_visible(False)


def _add_colorbar(figure, image, axis, tick_labelsize=6):
    colorbar = figure.colorbar(
        image,
        ax=axis,
        fraction=0.038,
        pad=0.018,
        shrink=0.88,
    )
    colorbar.outline.set_linewidth(0.5)
    colorbar.ax.tick_params(labelsize=tick_labelsize, length=2.5, width=0.55, pad=1.5)
    return colorbar


def _save_figure(figure, path, dpi=NATURE_DPI):
    figure.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")


if __package__:
    from .data import TrajectoryStore
    from .mechanics import Material, voigt_inner_np, voigt_inner_torch
    from .model import FNO, Transolver
    from .physics import IncrementalPlasticity, make_node_features
else:
    from data import TrajectoryStore
    from mechanics import Material, voigt_inner_np, voigt_inner_torch
    from model import FNO, Transolver
    from physics import IncrementalPlasticity, make_node_features


def relative_l2(prediction, target, mask=None):
    prediction = np.asarray(prediction)
    target = np.asarray(target)
    if mask is not None:
        mask = np.asarray(mask, dtype=bool)
        prediction = prediction[mask]
        target = target[mask]
    return float(
        np.linalg.norm(prediction - target)
        / max(np.linalg.norm(target), 1e-12)
    )


def schedule_axis(schedule):
    schedule = np.asarray(schedule)
    if schedule.ndim == 1:
        return schedule
    return np.linalg.norm(schedule, axis=-1)


def reaction_work(reaction, schedule):
    reaction = np.asarray(reaction)
    schedule = np.asarray(schedule)
    trapezoid = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    if schedule.ndim == 1 or reaction.ndim == 1:
        return float(trapezoid(reaction, schedule_axis(schedule)))
    return float(
        sum(
            trapezoid(reaction[:, component], schedule[:, component])
            for component in range(schedule.shape[1])
        )
    )


def displacement_payload(value):
    values = np.asarray(value).reshape(-1)
    if len(values) == 1:
        return float(values[0])
    return [float(item) for item in values]


def model_from_config(config):
    config = dict(config)
    architecture = config.pop("architecture", None)
    source = config.pop("source", "")
    if architecture == "fno" or source == "model/Fno_Mesh.py":
        for key in ("heads", "slice_num", "mlp_ratio", "dropout"):
            config.pop(key, None)
        return FNO(**config)
    for key in ("modes1", "modes2"):
        config.pop(key, None)
    return Transolver(**config)


def prepare_model_inputs(model, physics, batch):
    full_coordinates = (physics.coordinates[None] / physics.length).to(torch.float32)
    if getattr(model, "model_kind", "transolver") == "fno":
        node_count = len(physics.coordinates)
        node_indices = torch.arange(
            node_count,
            dtype=torch.long,
            device=full_coordinates.device,
        )[None]
        token_mask = batch["node_mask"].to(torch.float32)
        return full_coordinates, node_indices, token_mask
    coordinates = physics.gather_active_nodes(
        full_coordinates,
        batch["active_node_indices"],
        batch["token_mask"],
    )
    return coordinates, batch["active_node_indices"], batch["token_mask"]


def model_node_features(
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
):
    features = make_node_features(
        physics,
        displacement,
        state,
        batch["element_mask"],
        node_indices,
        token_mask,
        current,
        delta,
        loading_mode,
    ).float()
    if getattr(model, "model_kind", "transolver") == "fno":
        features = torch.cat(
            (features, batch["node_mask"][..., None].to(features.dtype)),
            dim=-1,
        )
    return features


def full_model_output(model, physics, raw, batch, node_indices, token_mask):
    if getattr(model, "model_kind", "transolver") == "fno":
        return raw.double()
    return physics.scatter_active_nodes(
        raw.double(),
        node_indices,
        token_mask,
    )


def load_schedule(fem):
    if "load_schedule" in fem:
        return fem["load_schedule"]
    if "force_schedule" in fem:
        return fem["force_schedule"]
    return fem["displacement_schedule"]


def apply_model_displacement(
    physics,
    raw,
    batch,
    previous_displacement,
    target_load,
    delta_load,
    displacement_mode,
    boundary_ansatz,
    loading_mode,
):
    if loading_mode == "force":
        if displacement_mode == "total":
            return physics.apply_force_displacement(raw, batch["node_mask"])
        increment = physics.apply_force_increment(raw, batch["node_mask"])
        return previous_displacement + increment
    if displacement_mode == "total":
        return physics.apply_boundary_displacement(
            raw,
            batch["node_mask"],
            target_load,
            boundary_ansatz,
        )
    increment = physics.apply_boundary_increment(
        raw,
        batch["node_mask"],
        delta_load,
        boundary_ansatz,
    )
    return previous_displacement + increment


def predict(
    model,
    physics,
    batch,
    displacement_mode="incremental",
    boundary_ansatz="distance",
    loading_mode="displacement",
):
    schedule = batch["schedule"]
    steps = schedule.shape[1] - 1
    nodes = len(physics.coordinates)
    elements = len(physics.connectivity)
    n_gauss = int(physics.gauss_b.shape[1])
    space_dim = int(physics.coordinates.shape[-1])
    stress_dim = int(physics.gauss_b.shape[2])
    displacement = torch.zeros(
        1, nodes, space_dim, dtype=torch.float64, device=schedule.device
    )
    state = physics.zero_state(1)
    coordinates, node_indices, model_token_mask = prepare_model_inputs(
        model,
        physics,
        batch,
    )
    outputs = {
        "displacement": [displacement[0].cpu().numpy()],
        "stress": [np.zeros((elements, n_gauss, stress_dim))],
        "plastic_strain": [state.plastic_strain[0].cpu().numpy()],
        "peeq": [state.peeq[0].cpu().numpy()],
        "back_stress": [state.back_stress[0].cpu().numpy()],
        "reaction": [np.zeros(space_dim)],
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
            raw = model(coordinates, features, model_token_mask)
            raw = full_model_output(
                model,
                physics,
                raw,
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
            outputs["displacement"].append(displacement[0].cpu().numpy())
            outputs["stress"].append(fields["stress"][0].cpu().numpy())
            outputs["plastic_strain"].append(
                state.plastic_strain[0].cpu().numpy()
            )
            outputs["peeq"].append(state.peeq[0].cpu().numpy())
            outputs["back_stress"].append(state.back_stress[0].cpu().numpy())
            outputs["reaction"].append(fields["reaction"][0].cpu().numpy())
            displacement = displacement.detach()
            state = state.detach()
    return {key: np.asarray(value) for key, value in outputs.items()}


def mises(stress):
    """3D von Mises equivalent from Voigt stress/back-stress (6 components)."""
    stress = np.asarray(stress, dtype=np.float64)
    mean = stress[..., :3].mean(axis=-1, keepdims=True)
    deviatoric = stress.copy()
    deviatoric[..., :3] -= mean
    return np.sqrt(np.maximum(1.5 * voigt_inner_np(deviatoric, deviatoric), 0.0))


def trajectory_metrics(prediction, fem, geometry):
    node_mask = np.broadcast_to(
        geometry["node_mask"][None, :, None], prediction["displacement"].shape
    )
    gp_mask = np.broadcast_to(
        geometry["element_mask"][None, :, None, None],
        prediction["stress"].shape,
    )
    peeq_mask = np.broadcast_to(
        geometry["element_mask"][None, :, None], prediction["peeq"].shape
    )
    reaction_scale = max(np.linalg.norm(fem["reaction"]), 1e-12)
    schedule = load_schedule(fem)
    fem_area = reaction_work(fem["reaction"], schedule)
    pred_area = reaction_work(prediction["reaction"], schedule)
    return {
        "displacement_rel_l2": relative_l2(
            prediction["displacement"], fem["displacement"], node_mask
        ),
        "displacement_max_abs": float(
            np.max(
                np.abs(
                    prediction["displacement"][node_mask]
                    - fem["displacement"][node_mask]
                )
            )
        ),
        "stress_rel_l2": relative_l2(
            prediction["stress"], fem["stress"], gp_mask
        ),
        "mises_rel_l2": relative_l2(
            mises(prediction["stress"]),
            mises(fem["stress"]),
            np.broadcast_to(
                geometry["element_mask"][None, :, None],
                prediction["peeq"].shape,
            ),
        ),
        "plastic_strain_rel_l2": relative_l2(
            prediction["plastic_strain"], fem["plastic_strain"], gp_mask
        ),
        "peeq_rel_l2": relative_l2(
            prediction["peeq"], fem["peeq"], peeq_mask
        ),
        "reaction_rel_l2": float(
            np.linalg.norm(prediction["reaction"] - fem["reaction"])
            / reaction_scale
        ),
        "reaction_peak_rel": float(
            abs(
                np.max(np.abs(prediction["reaction"]))
                - np.max(np.abs(fem["reaction"]))
            )
            / max(np.max(np.abs(fem["reaction"])), 1e-12)
        ),
        "hysteresis_area_rel": abs(pred_area - fem_area)
        / max(abs(fem_area), 1e-12),
    }


def write_csv(path, rows):
    if not rows:
        return
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows):
    metric_names = [
        key
        for key in rows[0]
        if key
        not in {"trajectory_id", "geometry_id", "split", "path_type", "law_name"}
    ]
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["split"], row["law_name"], row["path_type"])].append(row)
    summary = []
    for group_key, values in sorted(grouped.items()):
        output = {
            "split": group_key[0],
            "law_name": group_key[1],
            "path_type": group_key[2],
            "count": len(values),
        }
        for metric in metric_names:
            data = np.asarray([float(row[metric]) for row in values])
            output[metric + "_mean"] = float(np.mean(data))
            output[metric + "_median"] = float(np.median(data))
            output[metric + "_p95"] = float(np.percentile(data, 95))
        summary.append(output)
    return summary


def plot_worst(output_dir, store, record, prediction, fem):
    geometry = store.geometry(record.geometry_id)
    coordinates = store.mesh["coordinates"]
    active = geometry["node_mask"]
    error = np.linalg.norm(
        prediction["displacement"][-1] - fem["displacement"][-1], axis=-1
    )
    figure, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), constrained_layout=True)
    scatter = _plot_nodal_field(
        axes[0],
        coordinates,
        store.mesh["connectivity"],
        geometry["element_mask"],
        error,
        "Final displacement error (XY section)",
        (0.0, max(float(error[active].max()), 1e-12)),
        NATURE_ERROR_CMAP,
    )
    _style_field_axis(axes[0])
    _add_colorbar(figure, scatter, axes[0])
    schedule = load_schedule(fem)
    path = schedule_axis(schedule)
    if np.asarray(fem["reaction"]).ndim == 1:
        axes[1].plot(path, fem["reaction"], color=NATURE_COLORS["fem"], label="FEM")
        axes[1].plot(
            path,
            prediction["reaction"],
            "--",
            color=NATURE_COLORS["prediction"],
            label="Transolver-PINO",
        )
    else:
        axes[1].plot(path, fem["reaction"][:, 0], color=NATURE_COLORS["x"], label="FEM Right Rx")
        axes[1].plot(path, fem["reaction"][:, 1], color=NATURE_COLORS["y"], label="FEM Top Ry")
        axes[1].plot(
            path,
            prediction["reaction"][:, 0],
            "--",
            color=NATURE_COLORS["x"],
            label="Pred Right Rx",
        )
        axes[1].plot(
            path,
            prediction["reaction"][:, 1],
            "--",
            color=NATURE_COLORS["y"],
            label="Pred Top Ry",
        )
    axes[1].set_xlabel("Applied Load")
    axes[1].set_ylabel("Reaction")
    _style_axis(axes[1])
    axes[1].legend()
    _save_figure(figure, output_dir / "worst_case.png")
    plt.close(figure)


def _format_error(value):
    if np.isfinite(value):
        return "Relative L2 = {:.3f}".format(value)
    return "Relative L2 = N/A"


def _xy_slice(coordinates, connectivity, element_mask):
    """Select the active H8 layer nearest mid-depth and its mid-plane quads.

    This uses the bottom/top vertex ordering of geometry.make_background_mesh.
    Nodal fields are linearly interpolated between those faces; element fields
    retain the selected elements' quadrature averages.
    """
    active_ids = np.flatnonzero(element_mask)
    if connectivity.shape[1] != 8 or not len(active_ids):
        raise ValueError("XY sections require at least one active H8 element.")
    centers = coordinates[connectivity[active_ids], 2].mean(axis=1)
    mid_depth = 0.5 * (coordinates[:, 2].min() + coordinates[:, 2].max())
    slice_z = float(centers[np.argmin(np.abs(centers - mid_depth))])
    element_ids = active_ids[np.isclose(centers, slice_z)]
    lower = connectivity[element_ids, :4]
    upper = connectivity[element_ids, 4:]
    vertices = 0.5 * (coordinates[lower, :2] + coordinates[upper, :2])
    return vertices, lower, upper, element_ids, slice_z


def _plot_nodal_field(
    axis,
    coordinates,
    connectivity,
    element_mask,
    values,
    title,
    value_range,
    cmap="viridis",
):
    if coordinates.shape[1] == 3:
        vertices, lower, upper, _, _ = _xy_slice(
            coordinates, connectivity, element_mask
        )
        values = (0.5 * (values[lower] + values[upper])).reshape(-1)
        coordinates = vertices.reshape(-1, 2)
        active_connectivity = np.arange(len(coordinates)).reshape(-1, 4)
    else:
        active_connectivity = connectivity[element_mask]
    if active_connectivity.shape[1] == 3:
        triangles = active_connectivity
    else:
        triangles = np.concatenate(
            (
                active_connectivity[:, [0, 1, 2]],
                active_connectivity[:, [0, 2, 3]],
            ),
            axis=0,
        )
    triangulation = mtri.Triangulation(
        coordinates[:, 0], coordinates[:, 1], triangles
    )
    image = axis.tripcolor(
        triangulation,
        values,
        shading="gouraud",
        cmap=cmap,
        vmin=value_range[0],
        vmax=value_range[1],
    )
    axis.set_title(title)
    _style_field_axis(axis)
    return image


def _plot_element_field(
    axis,
    coordinates,
    connectivity,
    element_mask,
    values,
    title,
    value_range,
    cmap="viridis",
):
    if coordinates.shape[1] == 3:
        vertices, _, _, element_ids, _ = _xy_slice(
            coordinates, connectivity, element_mask
        )
        values = values[element_ids]
    else:
        vertices = coordinates[connectivity[element_mask]]
        values = values[element_mask]
    collection = PolyCollection(
        vertices,
        array=values,
        cmap=cmap,
        edgecolors="none",
    )
    collection.set_clim(*value_range)
    axis.add_collection(collection)
    axis.autoscale_view()
    axis.set_title(title)
    _style_field_axis(axis)
    return collection


def _positive_range(*fields):
    maximum = max(float(np.max(field)) for field in fields)
    return 0.0, max(maximum, 1e-12)


def _boundary_displacement_components(
    displacement,
    coordinates,
    node_mask,
    length,
    height,
):
    active = np.asarray(node_mask, dtype=bool)
    right = active & np.isclose(coordinates[:, 0], length)
    top = active & np.isclose(coordinates[:, 1], height)
    right_count = max(int(np.sum(right)), 1)
    top_count = max(int(np.sum(top)), 1)
    ux = displacement[:, right, 0].sum(axis=1) / right_count
    uy = displacement[:, top, 1].sum(axis=1) / top_count
    return np.stack((ux, uy), axis=-1)


def _plot_response_history(
    axis,
    schedule,
    prediction,
    fem,
    coordinates,
    node_mask,
    length,
    height,
    loading_mode,
):
    steps = np.arange(len(schedule))
    if loading_mode == "force":
        fem_values = _boundary_displacement_components(
            fem["displacement"], coordinates, node_mask, length, height
        )
        pred_values = _boundary_displacement_components(
            prediction["displacement"], coordinates, node_mask, length, height
        )
        ylabel = "Boundary Displacement"
        title = "FEM vs Plasolver X/Y Displacement Response"
    else:
        fem_values = np.asarray(fem["reaction"])
        pred_values = np.asarray(prediction["reaction"])
        if fem_values.ndim == 1:
            fem_values = fem_values[:, None]
            pred_values = pred_values[:, None]
        ylabel = "Reaction Force"
        title = "FEM vs Plasolver X/Y Force Response"

    component_labels = ("X", "Y") if fem_values.shape[-1] == 2 else ("Value",)
    for component, label in enumerate(component_labels):
        axis.plot(
            steps,
            fem_values[:, component],
            label="FEM {}".format(label),
        )
        axis.plot(
            steps,
            pred_values[:, component],
            "--",
            label="Plasolver {}".format(label),
        )
    axis.set_title(title)
    axis.set_xlabel("Step")
    axis.set_ylabel(ylabel)
    _style_axis(axis)
    axis.legend(ncol=2)


def _response_values(prediction, fem, coordinates, node_mask, length, height, loading_mode):
    if loading_mode == "force":
        fem_values = _boundary_displacement_components(
            fem["displacement"], coordinates, node_mask, length, height
        )
        pred_values = _boundary_displacement_components(
            prediction["displacement"], coordinates, node_mask, length, height
        )
        ylabel = "Boundary Displacement"
        title = "X/Y Displacement Response"
    else:
        fem_values = np.asarray(fem["reaction"])
        pred_values = np.asarray(prediction["reaction"])
        if fem_values.ndim == 1:
            fem_values = fem_values[:, None]
            pred_values = pred_values[:, None]
        ylabel = "Reaction Force"
        title = "X/Y Force Response"
    return fem_values, pred_values, ylabel, title


def _draw_applied_load_history(axis, steps, schedule, load_label):
    axis.plot(steps, schedule[:, 0], color=NATURE_COLORS["x"], label="X")
    axis.plot(steps, schedule[:, 1], color=NATURE_COLORS["y"], label="Y")
    axis.set_xlabel("Step")
    axis.set_ylabel("Applied {}".format(load_label))
    axis.set_title("X/Y Applied {} History".format(load_label))
    _style_axis(axis)
    _style_path_axis(axis)
    _legend(axis)


def _draw_applied_load_xy_path(axis, schedule, load_label):
    axis.plot(schedule[:, 0], schedule[:, 1], marker="o", markersize=2.3, color=NATURE_COLORS["fem"])
    axis.scatter(schedule[0, 0], schedule[0, 1], c=NATURE_COLORS["start"], s=18, label="Start", zorder=3)
    axis.scatter(schedule[-1, 0], schedule[-1, 1], c=NATURE_COLORS["end"], s=18, label="End", zorder=3)
    axis.set_xlabel("X")
    axis.set_ylabel("Y")
    axis.set_title("X-Y Applied {} Path".format(load_label))
    _style_axis(axis)
    _style_path_axis(axis)
    _legend(axis)


def _draw_combined_applied_load_histories(axis, path_entries, load_label):
    for index, (_, schedule) in enumerate(path_entries):
        steps = np.arange(len(schedule))
        color = PATH_COLORS[index % len(PATH_COLORS)]
        label = "Case {}".format(index + 1)
        axis.plot(steps, schedule[:, 0], color=color, label="{} X".format(label))
        axis.plot(steps, schedule[:, 1], "--", color=color, label="{} Y".format(label))
    axis.set_xlabel("Step", fontsize=13.0)
    axis.set_ylabel("Applied {}".format(load_label), fontsize=13.0)
    axis.set_title("X/Y Applied {} Histories".format(load_label))
    _style_axis(axis)
    _style_path_axis(axis)
    _legend(axis, ncol=2, fontsize=11.0)


def _draw_combined_applied_load_xy_paths(axis, path_entries, load_label):
    for index, (_, schedule) in enumerate(path_entries):
        color = PATH_COLORS[index % len(PATH_COLORS)]
        axis.plot(
            schedule[:, 0],
            schedule[:, 1],
            marker="o",
            markersize=2.0,
            color=color,
            label="Case {}".format(index + 1),
        )
    axis.set_xlabel("U_X", fontsize=13.0)
    axis.set_ylabel("U_Y", fontsize=13.0)
    axis.set_title("U_X-U_Y Applied {} Paths".format(load_label))
    _style_axis(axis)
    _style_path_axis(axis)
    _legend(axis, fontsize=11.0)


def plot_combined_applied_load_paths(output_dir, path_entries):
    if not path_entries:
        return

    field_plot_dir = output_dir / "field_plots"
    field_plot_dir.mkdir(parents=True, exist_ok=True)
    load_name = "force" if path_entries[0][0].loading_mode == "force" else "displacement"
    load_label = load_name.title()
    first_schedule = path_entries[0][1]

    if first_schedule.ndim == 1:
        figure, axis = plt.subplots(figsize=(4.6, 3.2), constrained_layout=True)
        for index, (_, schedule) in enumerate(path_entries):
            steps = np.arange(len(schedule))
            color = PATH_COLORS[index % len(PATH_COLORS)]
            axis.plot(
                steps,
                schedule,
                marker="o",
                markersize=2.3,
                color=color,
                label="Case {}".format(index + 1),
            )
        axis.set_xlabel("Step")
        axis.set_ylabel("Applied {}".format(load_label))
        axis.set_title("Applied {} Loading Paths".format(load_label))
        _style_axis(axis)
        _style_path_axis(axis)
        _legend(axis)
        _save_figure(figure, field_plot_dir / "applied_load_paths.png")
        plt.close(figure)
        return

    figure, axes = plt.subplots(1, 2, figsize=(8.2, 3.2), constrained_layout=True)
    _draw_combined_applied_load_histories(axes[0], path_entries, load_label)
    _draw_combined_applied_load_xy_paths(axes[1], path_entries, load_label)

    history_figure, history_axis = plt.subplots(figsize=(3.6, 3.6), constrained_layout=True)
    _draw_combined_applied_load_histories(history_axis, path_entries, load_label)
    _save_figure(history_figure, field_plot_dir / "applied_load_paths_history.png")
    plt.close(history_figure)

    xy_figure, xy_axis = plt.subplots(figsize=(3.6, 3.6), constrained_layout=True)
    _draw_combined_applied_load_xy_paths(xy_axis, path_entries, load_label)
    _save_figure(xy_figure, field_plot_dir / "applied_load_paths_xy.png")
    plt.close(xy_figure)

    _save_figure(figure, field_plot_dir / "applied_load_paths.png")
    plt.close(figure)


def plot_applied_load_path(output_dir, record, fem):
    schedule = np.asarray(load_schedule(fem))
    trajectory_dir = output_dir / "field_plots" / record.trajectory_id
    trajectory_dir.mkdir(parents=True, exist_ok=True)
    steps = np.arange(len(schedule))
    load_name = "force" if record.loading_mode == "force" else "displacement"
    load_label = load_name.title()
    if schedule.ndim == 1:
        figure, axis = plt.subplots(figsize=(3.6, 2.4), constrained_layout=True)
        axis.plot(steps, schedule, marker="o", markersize=2.5, color=NATURE_COLORS["fem"])
        axis.set_xlabel("Step")
        axis.set_ylabel("Applied {}".format(load_label))
        axis.set_title("Applied {} Loading Path".format(load_label))
        _style_axis(axis)
        _style_path_axis(axis)
    else:
        figure, axes = plt.subplots(1, 2, figsize=(7.2, 2.7), constrained_layout=True)
        _draw_applied_load_history(axes[0], steps, schedule, load_label)
        _draw_applied_load_xy_path(axes[1], schedule, load_label)

        history_figure, history_axis = plt.subplots(figsize=(3.6, 3.7), constrained_layout=True)
        _draw_applied_load_history(history_axis, steps, schedule, load_label)
        _save_figure(history_figure, trajectory_dir / "applied_load_path_history.png")
        plt.close(history_figure)

        xy_figure, xy_axis = plt.subplots(figsize=(3.6, 3.7), constrained_layout=True)
        _draw_applied_load_xy_path(xy_axis, schedule, load_label)
        _save_figure(xy_figure, trajectory_dir / "applied_load_path_xy.png")
        plt.close(xy_figure)
    # figure.suptitle("{} / {}".format(record.trajectory_id, record.path_type), fontsize=8.5)
    _save_figure(figure, trajectory_dir / "applied_load_path.png")
    plt.close(figure)


def plot_load_path(
    output_dir,
    store,
    record,
    prediction,
    fem,
):
    schedule = np.asarray(load_schedule(fem))
    geometry = store.geometry(record.geometry_id)
    coordinates = store.mesh["coordinates"]
    fem_values, pred_values, ylabel, title = _response_values(
        prediction,
        fem,
        coordinates,
        geometry["node_mask"],
        coordinates[:, 0].max(),
        coordinates[:, 1].max(),
        record.loading_mode,
    )
    trajectory_dir = output_dir / "field_plots" / record.trajectory_id
    trajectory_dir.mkdir(parents=True, exist_ok=True)
    plot_applied_load_path(output_dir, record, fem)
    steps = np.arange(len(schedule))
    if fem_values.shape[-1] == 1:
        figure, axis = plt.subplots(figsize=(3.6, 2.4), constrained_layout=True)
        axis.plot(steps, fem_values[:, 0], color=NATURE_COLORS["fem"], label="FEM")
        axis.plot(steps, pred_values[:, 0], "--", color=NATURE_COLORS["prediction"], label="Plasolver")
        axis.set_xlabel("Step")
        axis.set_ylabel(ylabel)
        axis.set_title(title)
        _style_axis(axis)
        _style_path_axis(axis)
        _legend(axis)
    else:
        figure, axes = plt.subplots(1, 2, figsize=(7.2, 2.7), constrained_layout=True)
        axes[0].plot(steps, fem_values[:, 0], color=NATURE_COLORS["x"], label="FEM X")
        axes[0].plot(steps, fem_values[:, 1], color=NATURE_COLORS["y"], label="FEM Y")
        axes[0].plot(steps, pred_values[:, 0], "--", color=NATURE_COLORS["x"], label="Plasolver X")
        axes[0].plot(steps, pred_values[:, 1], "--", color=NATURE_COLORS["y"], label="Plasolver Y")
        axes[0].set_xlabel("Step")
        axes[0].set_ylabel(ylabel)
        axes[0].set_title(title)
        _style_axis(axes[0])
        _style_path_axis(axes[0])
        _legend(axes[0], ncol=2)
        axes[1].plot(fem_values[:, 0], fem_values[:, 1], color=NATURE_COLORS["fem"], label="FEM")
        axes[1].plot(pred_values[:, 0], pred_values[:, 1], "--", color=NATURE_COLORS["prediction"], label="Plasolver")
        axes[1].scatter(fem_values[0, 0], fem_values[0, 1], c=NATURE_COLORS["start"], s=18, label="Start", zorder=3)
        axes[1].scatter(fem_values[-1, 0], fem_values[-1, 1], c=NATURE_COLORS["end"], s=18, label="End", zorder=3)
        axes[1].set_xlabel("X")
        axes[1].set_ylabel("Y")
        response_name = "displacement" if record.loading_mode == "force" else "force"
        axes[1].set_title("X-Y {} Response Path".format(response_name.title()))
        _style_axis(axes[1])
        _style_path_axis(axes[1])
        _legend(axes[1])
    # figure.suptitle("{} / {}".format(record.trajectory_id, record.path_type), fontsize=8.5)
    _save_figure(figure, trajectory_dir / "load_path.png")
    plt.close(figure)


def plot_field_comparisons(
    output_dir,
    store,
    record,
    prediction,
    fem,
    requested_steps,
):
    geometry = store.geometry(record.geometry_id)
    coordinates = store.mesh["coordinates"]
    connectivity = store.mesh["connectivity"]
    element_mask = geometry["element_mask"]
    node_mask = geometry["node_mask"]
    schedule = load_schedule(fem)
    steps = sorted(
        {
            int(step)
            for step in requested_steps
            if 0 < int(step) < len(schedule)
        }
    )
    if not steps:
        return

    trajectory_dir = output_dir / "field_plots" / record.trajectory_id
    trajectory_dir.mkdir(parents=True, exist_ok=True)
    plot_load_path(output_dir, store, record, prediction, fem)
    field_specs = (
        (
            "displacement_magnitude",
            lambda values: np.linalg.norm(values, axis=-1),
            "Abs. Displacement",
            True,
            "displacement",
        ),
        (
            "von_mises_stress",
            lambda values: mises(values).mean(axis=-1),
            "Mises Elastic Stress",
            False,
            "stress",
        ),
        (
            "peeq",
            lambda values: values.mean(axis=-1),
            "Eq. Plastic Strain",
            False,
            "peeq",
        ),
        (
            "back_stress_mises",
            lambda values: mises(values).mean(axis=-1),
            "Back-stress Mises",
            False,
            "back_stress",
        ),
    )

    for step in steps:
        figure, axes = plt.subplots(
            4,
            2,
            figsize=(4.8, 8.8),
            squeeze=False,
            constrained_layout=True,
            gridspec_kw={"wspace": 0.02, "hspace": 0.08},
        )
        figure.set_constrained_layout_pads(
            w_pad=0.02,
            h_pad=0.02,
            wspace=0.02,
            hspace=0.04,
        )

        for row, (field_name, transform, label, nodal, source) in enumerate(
            field_specs
        ):
            reference = transform(fem[source][step])
            predicted = transform(prediction[source][step])
            mask = node_mask if nodal else element_mask
            comparison_range = _positive_range(reference[mask], predicted[mask])
            relative_error = relative_l2(predicted, reference, mask)
            titles = (
                "FEM\n{}".format(label),
                "Plasolver\n{} ({})".format(label, _format_error(relative_error)),
            )
            plotter = _plot_nodal_field if nodal else _plot_element_field
            for column, (values, title) in enumerate(
                (
                    (reference, titles[0]),
                    (predicted, titles[1]),
                )
            ):
                image = plotter(
                    axes[row, column],
                    coordinates,
                    connectivity,
                    element_mask,
                    values,
                    title,
                    comparison_range,
                    NATURE_FIELD_CMAP,
                )
                axes[row, column].title.set_fontsize(9.0)
            axes[row, 0].set_anchor("E")
            axes[row, 1].set_anchor("W")
            _add_colorbar(figure, image, axes[row, :].tolist(), tick_labelsize=10.5)
            # axes[row, 0].set_ylabel(label, fontsize=13.8)
        slice_z = _xy_slice(coordinates, connectivity, element_mask)[-1]
        figure.suptitle(
            "XY section at z = {:.3g}; errors use the full 3D field".format(slice_z),
            fontsize=9,
        )
        applied = schedule[step]
        # figure.suptitle(
        #     "{}: Step {}, Applied = {}\nDataset / {} / {}".format(
        #         record.trajectory_id,
        #         step,
        #         displacement_payload(applied),
        #         record.path_type.title(),
        #         "Mixed",
        #     ),
        #     fontsize=8.5,
        # )
        _save_figure(
            figure,
            trajectory_dir / "step_{:04d}_fields.png".format(step),
        )
        plt.close(figure)

    metadata = {
        "trajectory_id": record.trajectory_id,
        "geometry_id": record.geometry_id,
        "split": record.split,
        "path_type": record.path_type,
        "law_name": "mixed",
        "steps": steps,
        "applied_loads": [displacement_payload(schedule[step]) for step in steps],
        "field_view": "XY section; nodal interpolation and element quadrature means",
        "slice_z": _xy_slice(coordinates, connectivity, element_mask)[-1],
    }
    with open(trajectory_dir / "metadata.json", "w") as handle:
        json.dump(metadata, handle, indent=2)


def plot_representative_fields(
    output_dir,
    store,
    records,
    rows,
    model,
    physics,
    device,
    field_steps,
    displacement_mode,
    boundary_ansatz,
    loading_mode,
):
    record_by_id = {record.trajectory_id: record for record in records}
    for split in sorted({row["split"] for row in rows}):
        split_rows = [row for row in rows if row["split"] == split]
        median = float(
            np.median([row["displacement_rel_l2"] for row in split_rows])
        )
        representative = min(
            split_rows,
            key=lambda row: abs(row["displacement_rel_l2"] - median),
        )
        record = record_by_id[representative["trajectory_id"]]
        batch = store.physics_batch([record], device)
        prediction = predict(
            model,
            physics,
            batch,
            displacement_mode,
            boundary_ansatz,
            loading_mode,
        )
        fem = store.fem_fields(record)
        plot_field_comparisons(
            output_dir,
            store,
            record,
            prediction,
            fem,
            field_steps,
        )
        print("Plotted representative fields for {}".format(split))


def evaluate(args):
    device = torch.device(
        "cpu" if args.cpu or not torch.cuda.is_available() else "cuda"
    )
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    store = TrajectoryStore(args.data)
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model = model_from_config(checkpoint["model_config"]).to(device)
    model.load_state_dict(checkpoint["model_state"])
    material = Material(**checkpoint["material"])
    physics = IncrementalPlasticity(
        store.mesh,
        material,
        checkpoint.get("length", 4.0),
        checkpoint.get("height", 4.0),
        checkpoint.get("depth", 4.0),
    ).to(device)
    displacement_mode = checkpoint.get("displacement_mode") or "incremental"
    boundary_ansatz = checkpoint.get("boundary_ansatz", "direct")
    loading_mode = checkpoint.get(
        "loading_mode", getattr(store, "loading_mode", "displacement")
    )
    records = store.records
    if args.max_records > 0:
        records = records[: args.max_records]
    rows = []
    step_rows = []
    combined_load_paths = []
    worst = None
    for index, record in enumerate(records, start=1):
        batch = store.physics_batch([record], device)
        prediction = predict(
            model,
            physics,
            batch,
            displacement_mode,
            boundary_ansatz,
            loading_mode,
        )
        fem = store.fem_fields(record)
        metrics = trajectory_metrics(
            prediction, fem, store.geometry(record.geometry_id)
        )
        row = {
            "trajectory_id": record.trajectory_id,
            "geometry_id": record.geometry_id,
            "split": record.split,
            "path_type": record.path_type,
            "law_name": "mixed",
            **metrics,
        }
        rows.append(row)
        node_mask = store.geometry(record.geometry_id)["node_mask"]
        schedule = load_schedule(fem)
        if (
            args.combined_load_path_count > 0
            and len(combined_load_paths) < args.combined_load_path_count
        ):
            combined_load_paths.append((record, np.asarray(schedule)))
        for step in range(1, len(schedule)):
            gp_mask = np.broadcast_to(
                store.geometry(record.geometry_id)["element_mask"][:, None],
                prediction["peeq"][step].shape,
            )
            step_rows.append(
                {
                    "trajectory_id": record.trajectory_id,
                    "split": record.split,
                    "path_type": record.path_type,
                    "law_name": "mixed",
                    "step": step,
                    "applied_load": displacement_payload(schedule[step]),
                    "displacement_rel_l2": relative_l2(
                        prediction["displacement"][step, node_mask],
                        fem["displacement"][step, node_mask],
                    ),
                    "mises_rel_l2": relative_l2(
                        mises(prediction["stress"][step]),
                        mises(fem["stress"][step]),
                        gp_mask,
                    ),
                    "peeq_rel_l2": relative_l2(
                        prediction["peeq"][step],
                        fem["peeq"][step],
                        gp_mask,
                    ),
                    "reaction_abs_error": float(
                        np.linalg.norm(
                            prediction["reaction"][step]
                            - fem["reaction"][step]
                        )
                    ),
                }
            )
        if worst is None or metrics["displacement_rel_l2"] > worst[0]:
            worst = (metrics["displacement_rel_l2"], record, prediction, fem)
        if args.field_steps:
            plot_field_comparisons(
                output_dir,
                store,
                record,
                prediction,
                fem,
                args.field_steps,
            )
        print("[{}/{}] {}".format(index, len(records), record.trajectory_id))
    write_csv(output_dir / "trajectory_metrics.csv", rows)
    write_csv(output_dir / "step_metrics.csv", step_rows)
    write_csv(output_dir / "summary_metrics.csv", summarize(rows))
    plot_combined_applied_load_paths(output_dir, combined_load_paths)
    if worst is not None:
        plot_worst(output_dir, store, worst[1], worst[2], worst[3])
        with open(output_dir / "worst_case.json", "w") as handle:
            json.dump(
                {
                    "trajectory_id": worst[1].trajectory_id,
                    "displacement_rel_l2": worst[0],
                },
                handle,
                indent=2,
            )
    evaluation_step = args.evaluation_step
    if evaluation_step is None:
        evaluation_step = int(checkpoint.get("evaluation_step", 20))
    step_disp_errors = [
        float(row["displacement_rel_l2"])
        for row in step_rows
        if int(row["step"]) == evaluation_step
    ]
    if step_disp_errors:
        step_disp_mean = float(np.mean(step_disp_errors))
        step_disp_std = float(np.std(step_disp_errors))
        step_summary = {
            "evaluation_step": int(evaluation_step),
            "count": len(step_disp_errors),
            "step_displacement_rel_l2_mean": step_disp_mean,
            "step_displacement_rel_l2_std": step_disp_std,
        }
        with open(output_dir / "step_displacement_summary.json", "w") as handle:
            json.dump(step_summary, handle, indent=2)
        print(
            "step {}: disp={:.3e}+/-{:.3e} (n={})".format(
                evaluation_step,
                step_disp_mean,
                step_disp_std,
                len(step_disp_errors),
            ),
            flush=True,
        )
    else:
        print(
            "No step-{} displacement errors available to summarize.".format(
                evaluation_step
            ),
            flush=True,
        )
    print("Saved evaluation to {}".format(output_dir))


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate an FNO-PINO or Transolver-PINO checkpoint against FEM fields."
    )
    parser.add_argument(
        "--model",
        choices=("fno", "transolver"),
        default="transolver",
        help="Model family used to choose default checkpoint and output paths.",
    )

    parser.add_argument(
        "--case",
        choices=("nonproportional", "loading_unloading", "cycling"),
        default="cycling",
        help=(
            "Load-path case. Defaults use data/displacement_<case>_plasticity.h5 "
            "and runs/<model>/distance_<case>_plasticity/."
        ),
    )
    parser.add_argument(
        "--data",
        default=None,
        help="Defaults to data/displacement_<case>_plasticity.h5.",
    )
    parser.add_argument(
        "--checkpoint",
        default=None,
        help="Defaults to the selected model/case checkpoint_latest.pt.",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Defaults to an evaluation directory under the selected model run.",
    )
    parser.add_argument(
        "--evaluation-step",
        type=int,
        default=None,
        help=(
            "Load step used for the printed mean displacement relative L2 error "
            "(same metric as train.py). Defaults to the checkpoint "
            "evaluation_step, or 20."
        ),
    )
    parser.add_argument(
        "--field-steps",
        nargs="+",
        type=int,
        default=[10, 20, 30, 40],
        help=(
            "Steps saved as 4x2 FEM/Plasolver field plots. Each plotted trajectory "
            "also gets a separate load_path.png."
        ),
    )
    parser.add_argument(
        "--max-records",
        type=int,
        default=0,
        help="Evaluate and plot only the first N records. Use 0 to evaluate all records.",
    )
    parser.add_argument(
        "--combined-load-path-count",
        type=int,
        default=3,
        help=(
            "Save one applied_load_paths.png with the first N evaluated load paths. "
            "Use 0 to disable."
        ),
    )
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    default_run_dirs = {
        "fno": "runs/fno_pino_material_nodes/100",
        "transolver": "runs/transolver_pino_material_nodes/100",
    }
    data_name = "displacement_{}_plasticity".format(args.case)
    run_name = "displacement_{}_plasticity".format(args.case)
    run_dir = Path(default_run_dirs[args.model]) / run_name
    if args.data is None:
        args.data = str(Path("data") / "100" / "{}.h5".format(data_name))
    if args.checkpoint is None:
        args.checkpoint = str(Path(run_dir) / "checkpoint_latest.pt")
    if args.output_dir is None:
        args.output_dir = str(Path(run_dir) / "evaluation")
    return args


if __name__ == "__main__":
    evaluate(parse_args())
