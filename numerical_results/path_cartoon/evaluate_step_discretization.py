"""Compare Plasolver predictions under the same load path with different step counts.

The trained model saw 40-step schedules. This script re-discretizes each
trajectory schedule into 35 / 40 / 45 load steps (same endpoints and path
shape), rolls out Plasolver on each discretization, and measures whether the
predictions agree — primarily at the final state, and along a shared
path-parameter axis tau in [0, 1].
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

if __package__:
    from .data import TrajectoryStore
    from .evaluate import (
        NATURE_DPI,
        PATH_COLORS,
        _add_colorbar,
        _legend,
        _plot_element_field,
        _plot_nodal_field,
        _positive_range,
        _response_values,
        _save_figure,
        _style_axis,
        mises,
        model_from_config,
        predict,
        relative_l2,
        write_csv,
    )
    from .mechanics import Material
    from .physics import IncrementalPlasticity
else:
    from data import TrajectoryStore
    from evaluate import (
        NATURE_DPI,
        PATH_COLORS,
        _add_colorbar,
        _legend,
        _plot_element_field,
        _plot_nodal_field,
        _positive_range,
        _response_values,
        _save_figure,
        _style_axis,
        mises,
        model_from_config,
        predict,
        relative_l2,
        write_csv,
    )
    from mechanics import Material
    from physics import IncrementalPlasticity


DEFAULT_STEP_COUNTS = (20, 40, 60)

# Larger fonts for this script's comparison figures.
TITLE_FONTSIZE = 13.0
LABEL_FONTSIZE = 12.0
TICK_FONTSIZE = 11.0
LEGEND_FONTSIZE = 8.5
FIELD_TITLE_FONTSIZE = 11.0
FIELD_LABEL_FONTSIZE = 11.5
COLORBAR_TICK_FONTSIZE = 10.5


def _style_large_axis(axis, grid=True):
    _style_axis(axis, grid=grid)
    axis.title.set_fontsize(TITLE_FONTSIZE)
    axis.xaxis.label.set_size(LABEL_FONTSIZE)
    axis.yaxis.label.set_size(LABEL_FONTSIZE)
    axis.tick_params(labelsize=TICK_FONTSIZE)


def _legend_large(axis, *args, **kwargs):
    kwargs.setdefault("fontsize", LEGEND_FONTSIZE)
    return _legend(axis, *args, **kwargs)


def resample_schedule(schedule, n_steps):
    """Re-discretize a load schedule onto n_steps increments (n_steps + 1 points)."""
    schedule = np.asarray(schedule, dtype=float)
    control_t = np.linspace(0.0, 1.0, len(schedule))
    target_t = np.linspace(0.0, 1.0, int(n_steps) + 1)
    if schedule.ndim == 1:
        return np.interp(target_t, control_t, schedule)
    return np.stack(
        [
            np.interp(target_t, control_t, schedule[:, component])
            for component in range(schedule.shape[1])
        ],
        axis=-1,
    )


def override_batch_schedule(batch, schedule, device):
    overridden = dict(batch)
    overridden["schedule"] = torch.as_tensor(
        np.asarray(schedule)[None],
        dtype=torch.float64,
        device=device,
    )
    return overridden


def path_parameter(length):
    return np.linspace(0.0, 1.0, int(length))


def interpolate_along_path(values, source_tau, target_tau):
    values = np.asarray(values)
    source_tau = np.asarray(source_tau, dtype=float)
    target_tau = np.asarray(target_tau, dtype=float)
    flat = values.reshape(len(values), -1)
    interpolated = np.stack(
        [
            np.interp(target_tau, source_tau, flat[:, column])
            for column in range(flat.shape[1])
        ],
        axis=-1,
    )
    return interpolated.reshape((len(target_tau),) + values.shape[1:])


def final_field_metrics(prediction_a, prediction_b, geometry):
    node_mask = np.broadcast_to(
        geometry["node_mask"][:, None],
        prediction_a["displacement"][-1].shape,
    )
    gp_mask = np.broadcast_to(
        geometry["element_mask"][:, None, None],
        prediction_a["stress"][-1].shape,
    )
    peeq_mask = np.broadcast_to(
        geometry["element_mask"][:, None],
        prediction_a["peeq"][-1].shape,
    )
    reaction_a = np.asarray(prediction_a["reaction"][-1])
    reaction_b = np.asarray(prediction_b["reaction"][-1])
    reaction_scale = max(np.linalg.norm(reaction_b), 1e-12)
    return {
        "final_displacement_rel_l2": relative_l2(
            prediction_a["displacement"][-1],
            prediction_b["displacement"][-1],
            node_mask,
        ),
        "final_stress_rel_l2": relative_l2(
            prediction_a["stress"][-1],
            prediction_b["stress"][-1],
            gp_mask,
        ),
        "final_mises_rel_l2": relative_l2(
            mises(prediction_a["stress"][-1]),
            mises(prediction_b["stress"][-1]),
            peeq_mask,
        ),
        "final_plastic_strain_rel_l2": relative_l2(
            prediction_a["plastic_strain"][-1],
            prediction_b["plastic_strain"][-1],
            gp_mask,
        ),
        "final_peeq_rel_l2": relative_l2(
            prediction_a["peeq"][-1],
            prediction_b["peeq"][-1],
            peeq_mask,
        ),
        "final_reaction_rel_l2": float(
            np.linalg.norm(reaction_a - reaction_b) / reaction_scale
        ),
    }


def path_aligned_metrics(prediction_a, prediction_b, geometry, sample_points=81):
    """Compare full rollouts after interpolating both onto a common tau grid."""
    tau_a = path_parameter(len(prediction_a["displacement"]))
    tau_b = path_parameter(len(prediction_b["displacement"]))
    tau = np.linspace(0.0, 1.0, int(sample_points))
    aligned_a = {
        key: interpolate_along_path(prediction_a[key], tau_a, tau)
        for key in ("displacement", "stress", "peeq", "reaction", "plastic_strain")
    }
    aligned_b = {
        key: interpolate_along_path(prediction_b[key], tau_b, tau)
        for key in ("displacement", "stress", "peeq", "reaction", "plastic_strain")
    }
    node_mask = np.broadcast_to(
        geometry["node_mask"][None, :, None],
        aligned_a["displacement"].shape,
    )
    gp_mask = np.broadcast_to(
        geometry["element_mask"][None, :, None, None],
        aligned_a["stress"].shape,
    )
    peeq_mask = np.broadcast_to(
        geometry["element_mask"][None, :, None],
        aligned_a["peeq"].shape,
    )
    reaction_scale = max(np.linalg.norm(aligned_b["reaction"]), 1e-12)
    return {
        "path_displacement_rel_l2": relative_l2(
            aligned_a["displacement"], aligned_b["displacement"], node_mask
        ),
        "path_stress_rel_l2": relative_l2(
            aligned_a["stress"], aligned_b["stress"], gp_mask
        ),
        "path_peeq_rel_l2": relative_l2(
            aligned_a["peeq"], aligned_b["peeq"], peeq_mask
        ),
        "path_plastic_strain_rel_l2": relative_l2(
            aligned_a["plastic_strain"], aligned_b["plastic_strain"], gp_mask
        ),
        "path_reaction_rel_l2": float(
            np.linalg.norm(aligned_a["reaction"] - aligned_b["reaction"])
            / reaction_scale
        ),
    }


def pair_label(n_a, n_b):
    return "{}vs{}".format(n_a, n_b)


def summarize_pair_rows(rows):
    if not rows:
        return []
    metric_names = [
        key
        for key in rows[0]
        if key
        not in {
            "trajectory_id",
            "geometry_id",
            "split",
            "path_type",
            "pair",
            "steps_a",
            "steps_b",
        }
    ]
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["pair"]].append(row)
    summary = []
    for pair, values in sorted(grouped.items()):
        output = {"pair": pair, "count": len(values)}
        for metric in metric_names:
            data = np.asarray([float(row[metric]) for row in values])
            output[metric + "_mean"] = float(np.mean(data))
            output[metric + "_median"] = float(np.median(data))
            output[metric + "_p95"] = float(np.percentile(data, 95))
            output[metric + "_max"] = float(np.max(data))
        summary.append(output)
    return summary


def plot_schedule_discretizations(output_dir, record, schedules_by_steps):
    trajectory_dir = output_dir / "field_plots" / record.trajectory_id
    trajectory_dir.mkdir(parents=True, exist_ok=True)
    first = next(iter(schedules_by_steps.values()))
    if np.asarray(first).ndim == 1:
        figure, axis = plt.subplots(figsize=(4.6, 3.0), constrained_layout=True)
        for index, (n_steps, schedule) in enumerate(sorted(schedules_by_steps.items())):
            tau = path_parameter(len(schedule))
            axis.plot(
                tau,
                schedule,
                marker="o",
                markersize=2.0,
                color=PATH_COLORS[index % len(PATH_COLORS)],
                label="{} steps".format(n_steps),
            )
        axis.set_xlabel(r"Path parameter $\tau$")
        axis.set_ylabel("Applied load")
        axis.set_title("Same path, different step counts")
        _style_large_axis(axis)
        _legend_large(axis)
        _save_figure(figure, trajectory_dir / "schedule_discretizations.png")
        plt.close(figure)
        return

    figure, axes = plt.subplots(1, 2, figsize=(8.0, 3.2), constrained_layout=True)
    for index, (n_steps, schedule) in enumerate(sorted(schedules_by_steps.items())):
        color = PATH_COLORS[index % len(PATH_COLORS)]
        tau = path_parameter(len(schedule))
        label = "{} steps".format(n_steps)
        axes[0].plot(tau, schedule[:, 0], color=color, label="{} X".format(label))
        axes[0].plot(tau, schedule[:, 1], "--", color=color, label="{} Y".format(label))
        axes[1].plot(
            schedule[:, 0],
            schedule[:, 1],
            marker="o",
            markersize=2.0,
            color=color,
            label=label,
        )
    axes[0].set_xlabel(r"Path parameter $\tau$")
    axes[0].set_ylabel("Applied load")
    axes[0].set_title("X/Y load vs path parameter")
    axes[1].set_xlabel("U_X")
    axes[1].set_ylabel("U_Y")
    axes[1].set_title("Same X-Y path, different steps")
    for axis in axes:
        _style_large_axis(axis)
        _legend_large(axis, ncol=2 if axis is axes[0] else 1)
    _save_figure(figure, trajectory_dir / "schedule_discretizations.png")
    plt.close(figure)


def plot_response_agreement(
    output_dir,
    store,
    record,
    predictions_by_steps,
    schedules_by_steps,
    loading_mode,
):
    geometry = store.geometry(record.geometry_id)
    coordinates = store.mesh["coordinates"]
    trajectory_dir = output_dir / "field_plots" / record.trajectory_id
    trajectory_dir.mkdir(parents=True, exist_ok=True)

    figure, axes = plt.subplots(1, 2, figsize=(8.0, 3.2), constrained_layout=True)
    multi_component = False
    ylabel = "Response"
    for index, n_steps in enumerate(sorted(predictions_by_steps)):
        prediction = predictions_by_steps[n_steps]
        schedule = schedules_by_steps[n_steps]
        dummy_fem = {
            "displacement": prediction["displacement"],
            "reaction": prediction["reaction"],
        }
        _, pred_values, ylabel, _ = _response_values(
            prediction,
            dummy_fem,
            coordinates,
            geometry["node_mask"],
            coordinates[:, 0].max(),
            coordinates[:, 1].max(),
            loading_mode,
        )
        color = PATH_COLORS[index % len(PATH_COLORS)]
        tau = path_parameter(len(schedule))
        label = "{} steps".format(n_steps)
        if pred_values.shape[-1] == 1:
            axes[0].plot(tau, pred_values[:, 0], color=color, label=label)
        else:
            multi_component = True
            axes[0].plot(tau, pred_values[:, 0], color=color, label="{} X".format(label))
            axes[0].plot(
                tau, pred_values[:, 1], "--", color=color, label="{} Y".format(label)
            )
            axes[1].plot(
                pred_values[:, 0],
                pred_values[:, 1],
                color=color,
                label=label,
            )
    axes[0].set_xlabel(r"Path parameter $\tau$")
    axes[0].set_ylabel(ylabel)
    axes[0].set_title("Plasolver response vs path parameter")
    _style_large_axis(axes[0])
    _legend_large(axes[0], ncol=2)

    if not multi_component:
        axes[1].axis("off")
    else:
        axes[1].set_xlabel("X")
        axes[1].set_ylabel("Y")
        response_name = "displacement" if loading_mode == "force" else "force"
        axes[1].set_title("X-Y {} response".format(response_name))
        _style_large_axis(axes[1])
        _legend_large(axes[1])
    _save_figure(figure, trajectory_dir / "response_step_agreement.png")
    plt.close(figure)


def plot_final_field_agreement(
    output_dir,
    store,
    record,
    predictions_by_steps,
    reference_steps,
):
    ordered_steps = sorted(predictions_by_steps)
    if reference_steps not in predictions_by_steps:
        reference_steps = ordered_steps[len(ordered_steps) // 2]
    geometry = store.geometry(record.geometry_id)
    coordinates = store.mesh["coordinates"]
    connectivity = store.mesh["connectivity"]
    element_mask = geometry["element_mask"]
    node_mask = geometry["node_mask"]
    reference = predictions_by_steps[reference_steps]
    trajectory_dir = output_dir / "field_plots" / record.trajectory_id
    trajectory_dir.mkdir(parents=True, exist_ok=True)

    if len(ordered_steps) < 2:
        return

    field_specs = (
        (
            "displacement_magnitude",
            lambda values: np.linalg.norm(values, axis=-1),
            "Absolute Displacement",
            True,
            "displacement",
        ),
        (
            "von_mises_stress",
            lambda values: mises(values).mean(axis=-1),
            "Von Mises Elastic Stress",
            False,
            "stress",
        ),
        (
            "peeq",
            lambda values: values.mean(axis=-1),
            "Equivalent Plastic Strain",
            False,
            "peeq",
        ),
    )

    n_cols = len(ordered_steps)
    figure, axes = plt.subplots(
        len(field_specs),
        n_cols,
        figsize=(2.35 * n_cols, 2.45 * len(field_specs)),
        squeeze=False,
        constrained_layout=True,
    )
    for row, (_, transform, label, nodal, source) in enumerate(field_specs):
        ref_field = transform(reference[source][-1])
        mask = node_mask if nodal else element_mask
        plotter = _plot_nodal_field if nodal else _plot_element_field
        columns = []
        for n_steps in ordered_steps:
            pred_field = transform(predictions_by_steps[n_steps][source][-1])
            if n_steps == reference_steps:
                title = "{} steps".format(n_steps)
            else:
                rel = relative_l2(pred_field, ref_field, mask)
                title = "{} steps".format(n_steps, rel)
            columns.append((n_steps, pred_field, title))
        value_range = _positive_range(*[field[mask] for _, field, _ in columns])
        image = None
        for column, (_, values, title) in enumerate(columns):
            image = plotter(
                axes[row, column],
                coordinates,
                connectivity,
                element_mask,
                values,
                title,
                value_range,
            )
            axes[row, column].set_title(title, fontsize=FIELD_TITLE_FONTSIZE)
        axes[row, 0].set_ylabel(label, fontsize=FIELD_LABEL_FONTSIZE)
        _add_colorbar(
            figure,
            image,
            axes[row, :].tolist(),
            tick_labelsize=COLORBAR_TICK_FONTSIZE,
        )
    _save_figure(
        figure,
        trajectory_dir / "final_fields_step_agreement.png",
        dpi=NATURE_DPI,
    )
    plt.close(figure)


def evaluate_step_discretization(args):
    device = torch.device(
        "cpu" if args.cpu or not torch.cuda.is_available() else "cuda"
    )
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    step_counts = tuple(int(value) for value in args.step_counts)
    if len(step_counts) < 2:
        raise ValueError("Need at least two --step-counts to compare.")
    if any(value < 1 for value in step_counts):
        raise ValueError("--step-counts must be positive integers.")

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

    records = store.records
    if args.max_records > 0:
        records = records[: args.max_records]

    pair_rows = []
    for index, record in enumerate(records, start=1):
        batch = store.physics_batch([record], device)
        original_schedule = batch["schedule"][0].detach().cpu().numpy()
        schedules_by_steps = {
            n_steps: resample_schedule(original_schedule, n_steps)
            for n_steps in step_counts
        }
        predictions_by_steps = {}
        for n_steps, schedule in schedules_by_steps.items():
            prediction = predict(
                model,
                physics,
                override_batch_schedule(batch, schedule, device),
                displacement_mode,
                boundary_ansatz,
                loading_mode,
            )
            predictions_by_steps[n_steps] = prediction

        geometry = store.geometry(record.geometry_id)
        for i, n_a in enumerate(step_counts):
            for n_b in step_counts[i + 1 :]:
                metrics = {
                    **final_field_metrics(
                        predictions_by_steps[n_a],
                        predictions_by_steps[n_b],
                        geometry,
                    ),
                    **path_aligned_metrics(
                        predictions_by_steps[n_a],
                        predictions_by_steps[n_b],
                        geometry,
                        sample_points=args.path_sample_points,
                    ),
                }
                pair_rows.append(
                    {
                        "trajectory_id": record.trajectory_id,
                        "geometry_id": record.geometry_id,
                        "split": record.split,
                        "path_type": record.path_type,
                        "pair": pair_label(n_a, n_b),
                        "steps_a": n_a,
                        "steps_b": n_b,
                        **metrics,
                    }
                )

        if args.plot:
            plot_schedule_discretizations(output_dir, record, schedules_by_steps)
            plot_response_agreement(
                output_dir,
                store,
                record,
                predictions_by_steps,
                schedules_by_steps,
                loading_mode,
            )
            plot_final_field_agreement(
                output_dir,
                store,
                record,
                predictions_by_steps,
                reference_steps=args.reference_steps,
            )

        print(
            "[{}/{}] {} | pairs={}".format(
                index,
                len(records),
                record.trajectory_id,
                ", ".join(pair_label(a, b) for i, a in enumerate(step_counts) for b in step_counts[i + 1 :]),
            )
        )

    write_csv(output_dir / "pair_metrics.csv", pair_rows)
    summary_rows = summarize_pair_rows(pair_rows)
    write_csv(output_dir / "pair_summary.csv", summary_rows)
    with open(output_dir / "run_config.json", "w") as handle:
        json.dump(
            {
                "data": args.data,
                "checkpoint": args.checkpoint,
                "step_counts": list(step_counts),
                "reference_steps": args.reference_steps,
                "path_sample_points": args.path_sample_points,
                "max_records": args.max_records,
                "loading_mode": loading_mode,
                "displacement_mode": displacement_mode,
                "boundary_ansatz": boundary_ansatz,
                "n_records": len(records),
            },
            handle,
            indent=2,
        )

    print("Saved step-discretization evaluation to {}".format(output_dir))
    for row in summary_rows:
        print(
            "  {}: final_disp_mean={:.3e}, path_disp_mean={:.3e}, final_peeq_mean={:.3e}".format(
                row["pair"],
                row["final_displacement_rel_l2_mean"],
                row["path_displacement_rel_l2_mean"],
                row["final_peeq_rel_l2_mean"],
            )
        )


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Re-discretize the same load path into multiple step counts and "
            "check whether Plasolver predictions agree."
        )
    )
    parser.add_argument(
        "--model",
        choices=("fno", "transolver"),
        default="transolver",
        help="Model family used to choose default checkpoint and output paths.",
    )
    parser.add_argument(
        "--case",
        choices=(
            "nonproportional",
            "loading_unloading",
            "cycling",
            "cartoon",
            "open_cartoon",
        ),
        default="cartoon",
        help=(
            "Load-path case. Defaults use data/displacement_<case>_plasticity.h5 "
            "and runs/<model>/displacement_<case>_plasticity/."
        ),
    )
    parser.add_argument("--data", default=None)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument(
        "--step-counts",
        nargs="+",
        type=int,
        default=list(DEFAULT_STEP_COUNTS),
        help="Load-step counts used to re-discretize each schedule. Default: 35 40 45.",
    )
    parser.add_argument(
        "--reference-steps",
        type=int,
        default=40,
        help="Step count used as the visual reference in final-field comparison plots.",
    )
    parser.add_argument(
        "--path-sample-points",
        type=int,
        default=81,
        help="Common tau-grid size for path-aligned relative L2 comparisons.",
    )
    parser.add_argument(
        "--max-records",
        type=int,
        default=10,
        help="Evaluate only the first N records. Use 0 to evaluate all records.",
    )
    parser.add_argument(
        "--plot",
        action="store_true",
        default=True,
        help="Save schedule / response / final-field comparison plots (default: on).",
    )
    parser.add_argument(
        "--no-plot",
        action="store_false",
        dest="plot",
        help="Disable plot generation.",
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
        args.output_dir = str(Path(run_dir) / "evaluation_step_discretization")
    if args.reference_steps not in args.step_counts:
        args.reference_steps = args.step_counts[0]
    return args


if __name__ == "__main__":
    evaluate_step_discretization(parse_args())
