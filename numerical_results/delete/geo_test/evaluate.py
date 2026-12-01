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
    from .mechanics import Material, voigt_inner_torch
    from .model import FNO, Transolver
    from .physics import (
        IncrementalPlasticity,
        make_geometry_node_features,
        make_node_features,
    )
else:
    from data import TrajectoryStore
    from mechanics import Material, voigt_inner_torch
    from model import FNO, Transolver
    from physics import (
        IncrementalPlasticity,
        make_geometry_node_features,
        make_node_features,
    )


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
        for key in (
            "heads",
            "slice_num",
            "mlp_ratio",
            "dropout",
            "fourier_features",
            "disable_history_features",
            "history_feature_dim",
            "normalize_strain_features",
            "time_fourier_features",
            "time_one_hot_steps",
            "pointwise_decoder",
            "pointwise_time_steps",
            "separate_time_decoders",
            "nodal_grid_size",
            "nodal_time_steps",
        ):
            config.pop(key, None)
        return FNO(**config)
    for key in ("modes1", "modes2"):
        config.pop(key, None)
    # Compatibility with checkpoints written during the single-field fitting
    # experiment before the model-facing integer field was standardized.
    disable_history = config.pop("disable_history_features", False)
    if disable_history and "history_feature_dim" not in config:
        config["history_feature_dim"] = 11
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
    time_coordinate=None,
):
    strain_scale = 1.0
    if getattr(model, "normalize_strain_features", False):
        strain_scale = physics.material.yield_stress / physics.material.young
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
        strain_scale=strain_scale,
    ).float()
    if int(getattr(model, "geometry_feature_dim", 0)):
        geometry_features = make_geometry_node_features(
            physics,
            batch["node_mask"],
            node_indices,
            token_mask,
        )
        features = torch.cat((features, geometry_features), dim=-1)
    time_bands = int(getattr(model, "time_fourier_features", 0))
    time_one_hot_steps = int(getattr(model, "time_one_hot_steps", 0))
    if time_bands or time_one_hot_steps:
        if time_coordinate is None:
            raise ValueError("time_coordinate is required with time features")
        time_coordinate = time_coordinate.to(features.dtype)
    if time_bands:
        frequency = (2.0 ** torch.arange(
            time_bands,
            dtype=features.dtype,
            device=features.device,
        )) * (2.0 * np.pi)
        phase = time_coordinate[:, None] * frequency[None]
        time_features = torch.cat(
            (time_coordinate[:, None], phase.sin(), phase.cos()), dim=-1
        )
        features = torch.cat(
            (
                features,
                time_features[:, None, :].expand(-1, features.shape[1], -1),
            ),
            dim=-1,
        )
    if time_one_hot_steps:
        step_index = torch.round(
            time_coordinate * time_one_hot_steps
        ).to(torch.long).clamp(1, time_one_hot_steps) - 1
        one_hot = torch.nn.functional.one_hot(
            step_index, num_classes=time_one_hot_steps
        ).to(features.dtype)
        features = torch.cat(
            (features, one_hot[:, None, :].expand(-1, features.shape[1], -1)),
            dim=-1,
        )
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
    displacement = torch.zeros(
        1, nodes, 2, dtype=torch.float64, device=schedule.device
    )
    state = physics.zero_state(1)
    coordinates, node_indices, model_token_mask = prepare_model_inputs(
        model,
        physics,
        batch,
    )
    outputs = {
        "displacement": [displacement[0].cpu().numpy()],
        "stress": [np.zeros((elements, physics.gauss_b.shape[1], 4))],
        "plastic_strain": [state.plastic_strain[0].cpu().numpy()],
        "peeq": [state.peeq[0].cpu().numpy()],
        "back_stress": [state.back_stress[0].cpu().numpy()],
        "reaction": [np.zeros(2)],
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
                torch.full_like(
                    current[..., 0] if current.ndim > 1 else current,
                    (step + 1) / steps,
                ),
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
    tensor = torch.as_tensor(stress, dtype=torch.float64)
    mean = tensor[..., :3].mean(dim=-1, keepdim=True)
    dev = torch.cat((tensor[..., :3] - mean, tensor[..., 3:4]), dim=-1)
    return torch.sqrt(torch.clamp(1.5 * voigt_inner_torch(dev, dev), min=0)).numpy()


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
    scatter = axes[0].scatter(
        coordinates[active, 0],
        coordinates[active, 1],
        c=error[active],
        s=7,
        cmap=NATURE_ERROR_CMAP,
        linewidths=0,
        rasterized=True,
    )
    _style_field_axis(axes[0])
    axes[0].set_title("Final Displacement Error")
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
    # axis.set_title(title)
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
    collection = PolyCollection(
        coordinates[connectivity[element_mask]],
        array=values[element_mask],
        cmap=cmap,
        edgecolors="none",
    )
    collection.set_clim(*value_range)
    axis.add_collection(collection)
    axis.autoscale_view()
    # axis.set_title(title)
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
        title = "FEM vs PlasPINO X/Y Displacement Response"
    else:
        fem_values = np.asarray(fem["reaction"])
        pred_values = np.asarray(prediction["reaction"])
        if fem_values.ndim == 1:
            fem_values = fem_values[:, None]
            pred_values = pred_values[:, None]
        ylabel = "Reaction Force"
        title = "FEM vs PlasPINO X/Y Force Response"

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
            label="PlasPINO {}".format(label),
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
        axis.plot(steps, pred_values[:, 0], "--", color=NATURE_COLORS["prediction"], label="PlasPINO")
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
        axes[0].plot(steps, pred_values[:, 0], "--", color=NATURE_COLORS["x"], label="PlasPINO X")
        axes[0].plot(steps, pred_values[:, 1], "--", color=NATURE_COLORS["y"], label="PlasPINO Y")
        axes[0].set_xlabel("Step")
        axes[0].set_ylabel(ylabel)
        axes[0].set_title(title)
        _style_axis(axes[0])
        _style_path_axis(axes[0])
        _legend(axes[0], ncol=2)
        axes[1].plot(fem_values[:, 0], fem_values[:, 1], color=NATURE_COLORS["fem"], label="FEM")
        axes[1].plot(pred_values[:, 0], pred_values[:, 1], "--", color=NATURE_COLORS["prediction"], label="PlasPINO")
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
                "PlasPINO\n{} ({})".format(label, _format_error(relative_error)),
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


def select_records(records, max_records, selection):
    """Select trajectories either sequentially or with unique geometries."""
    if selection == "trajectory":
        selected = list(records)
    elif selection == "geometry":
        selected = []
        seen_geometry_ids = set()
        for record in records:
            if record.geometry_id in seen_geometry_ids:
                continue
            seen_geometry_ids.add(record.geometry_id)
            selected.append(record)
    else:
        raise ValueError("Unknown record selection: {}".format(selection))
    if max_records > 0:
        selected = selected[:max_records]
    return selected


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
    ).to(device)
    displacement_mode = checkpoint.get("displacement_mode") or "incremental"
    boundary_ansatz = checkpoint.get("boundary_ansatz", "direct")
    loading_mode = checkpoint.get(
        "loading_mode", getattr(store, "loading_mode", "displacement")
    )
    records = select_records(
        store.records,
        args.max_records,
        args.record_selection,
    )
    if not records:
        raise ValueError("No trajectories selected for evaluation.")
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
        "--training-mode",
        choices=("pdes", "data"),
        default="pdes",
        help="Training mode used to choose default checkpoint and output paths.",
    )
    parser.add_argument(
        "--resolution",
        type=int,
        default=50,
        help="Mesh resolution used in default data and run paths.",
    )

    parser.add_argument(
        "--case",
        choices=(
            "nonproportional",
            "loading_unloading",
            "cycling",
            "open_cycling",
            "butterfly",
            "clover",
            "apple",
        ),
        default="cycling",
        help=(
            "Load-path case. Defaults use data/displacement_<case>_plasticity.h5 "
            "and runs/<model>/<resolution>/<training-mode>/displacement_<case>_plasticity/."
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
        "--field-steps",
        nargs="+",
        type=int,
        default=[10, 20, 30, 40],
        help=(
            "Steps saved as 4x2 FEM/PlasPINO field plots. Each plotted trajectory "
            "also gets a separate load_path.png."
        ),
    )
    parser.add_argument(
        "--max-records",
        type=int,
        default=10,
        help=(
            "Evaluate and plot at most N selected records. Use 0 to evaluate all "
            "records allowed by --record-selection."
        ),
    )
    parser.add_argument(
        "--record-selection",
        choices=("geometry", "trajectory"),
        default="geometry",
        help=(
            "geometry selects one path per geometry; trajectory keeps the original "
            "sequential trajectory selection."
        ),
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
        "fno": Path("runs") / "fno_pino_material_nodes" / str(args.resolution),
        "transolver": Path("runs")
        / "transolver_pino_material_nodes"
        / str(args.resolution),
    }
    data_name = "displacement_{}_plasticity".format(args.case)
    run_dir = Path(default_run_dirs[args.model]) / args.training_mode / data_name
    if args.data is None:
        args.data = str(
            Path("data") / str(args.resolution) / "{}.h5".format(data_name)
        )
    if args.checkpoint is None:
        args.checkpoint = str(Path(run_dir) / "checkpoint_best.pt")
    if args.output_dir is None:
        args.output_dir = str(Path(run_dir) / "evaluation")
    return args


if __name__ == "__main__":
    evaluate(parse_args())
