import argparse
import csv
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from data import TrajectoryStore
from evaluate import (
    mises,
    model_from_config,
    predict,
    relative_l2,
)
from mechanics import Material
from physics import IncrementalPlasticity


CASES = ("nonproportional", "loading_unloading", "cycling")
CASE_TITLES = {
    "nonproportional": "Non-proportional",
    "loading_unloading": "Loading-unloading",
    "cycling": "Cycling",
}
METRICS = (
    ("displacement_rel_l2", "Displacement"),
    ("von_mises_rel_l2", "von Mises stress"),
    ("peeq_rel_l2", "PEEQ"),
    ("back_stress_mises_rel_l2", "Back-stress"),
)
HISTORY_METRIC_PREFIXES = {
    "displacement_rel_l2": "step_displacement_rel_l2",
    "von_mises_rel_l2": "step_von_mises_rel_l2",
    "peeq_rel_l2": "step_peeq_rel_l2",
    "back_stress_mises_rel_l2": "step_back_stress_mises_rel_l2",
}
CHECKPOINT_PATTERN = re.compile(r"checkpoint_epoch_(\d+)\.pt$")
METRIC_STYLES = {
    "displacement_rel_l2": {
        "color": "#0072B2",
        "linestyle": "-",
        "marker": "o",
    },
    "von_mises_rel_l2": {
        "color": "#E69F00",
        "linestyle": "--",
        "marker": "s",
    },
    "peeq_rel_l2": {
        "color": "#CC79A7",
        "linestyle": "-.",
        "marker": "^",
    },
    "back_stress_mises_rel_l2": {
        "color": "#332288",
        "linestyle": ":",
        "marker": "D",
    },
}


def apply_publication_style():
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "font.size": 9,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.linewidth": 0.8,
            "axes.labelsize": 10,
            "axes.titlesize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 9,
            "legend.frameon": False,
        }
    )


def checkpoint_epoch(path):
    match = CHECKPOINT_PATTERN.match(path.name)
    if match is None:
        raise ValueError("Unexpected checkpoint name: {}".format(path))
    return int(match.group(1))


def checkpoint_paths(run_dir, stride, max_checkpoints):
    paths = sorted(
        run_dir.glob("checkpoint_epoch_*.pt"),
        key=checkpoint_epoch,
    )
    if stride > 1:
        paths = paths[::stride]
    if max_checkpoints > 0:
        paths = paths[:max_checkpoints]
    return paths


def summarize(values):
    data = np.asarray(values, dtype=np.float64)
    if data.size == 0:
        raise ValueError("Cannot summarize an empty value list.")
    return {
        "mean": float(data.mean()),
        "std": float(data.std(ddof=1)) if data.size > 1 else 0.0,
        "count": int(data.size),
    }


def error_step_suffix(error_step):
    return "step{:02d}".format(error_step)


def result_paths(case, output_dir, error_step):
    suffix = error_step_suffix(error_step)
    stem = "{}_{}_error_evolution".format(case, suffix)
    return output_dir / "{}.csv".format(stem), output_dir / "{}.json".format(stem)


def coerce_row(row):
    coerced = {}
    for key, value in row.items():
        if key in ("epoch", "error_step") or key.endswith("_count"):
            coerced[key] = int(value)
        else:
            coerced[key] = float(value)
    return coerced


def required_row_keys():
    keys = {"epoch", "error_step"}
    for metric_key, _ in METRICS:
        keys.update(
            {
                "{}_mean".format(metric_key),
                "{}_std".format(metric_key),
                "{}_count".format(metric_key),
            }
        )
    return keys


def available_metrics(rows):
    if not rows:
        return []
    row_keys = set(rows[0])
    return [
        (metric_key, label)
        for metric_key, label in METRICS
        if "{}_mean".format(metric_key) in row_keys
        and "{}_std".format(metric_key) in row_keys
    ]


def validate_rows(case, rows, error_step, source_path):
    if not rows:
        raise ValueError("Cached result file is empty: {}".format(source_path))

    for index, row in enumerate(rows, start=1):
        missing = {"epoch", "error_step"}.difference(row)
        if missing:
            raise ValueError(
                "Cached row {} for case {} is missing columns: {}".format(
                    index,
                    case,
                    ", ".join(sorted(missing)),
                )
            )
        if row["error_step"] != error_step:
            raise ValueError(
                "Cached row {} in {} has error_step {}, expected {}.".format(
                    index,
                    source_path,
                    row["error_step"],
                    error_step,
                )
            )
    if not available_metrics(rows):
        raise ValueError(
            "Cached result file has no plottable metric mean/std columns: {}".format(
                source_path
            )
        )


def read_case_rows(case, output_dir, error_step):
    csv_path, json_path = result_paths(case, output_dir, error_step)
    if csv_path.exists():
        with open(csv_path, "r", newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        source_path = csv_path
    elif json_path.exists():
        with open(json_path, "r", encoding="utf-8") as handle:
            rows = json.load(handle)
        source_path = json_path
    else:
        return None, None

    rows = [coerce_row(row) for row in rows]
    validate_rows(case, rows, error_step, source_path)
    rows.sort(key=lambda row: row["epoch"])
    return rows, source_path


def history_path(case, args):
    loading_mode = getattr(args, "loading_mode", "displacement")
    return (
        args.run_root
        / str(args.resolution)
        / "{}_{}_plasticity".format(loading_mode, case)
        / "history.json"
    )


def read_history_rows(case, args):
    path = history_path(case, args)
    if not path.exists():
        return None, None
    with open(path, "r", encoding="utf-8") as handle:
        history = json.load(handle)

    rows = []
    for entry in history:
        if int(entry.get("evaluation_step", args.error_step)) != args.error_step:
            continue
        row = {
            "epoch": int(entry["epoch"]),
            "error_step": args.error_step,
        }
        for metric_key, history_prefix in HISTORY_METRIC_PREFIXES.items():
            mean_key = "{}_mean".format(history_prefix)
            std_key = "{}_std".format(history_prefix)
            if mean_key not in entry or std_key not in entry:
                continue
            row["{}_mean".format(metric_key)] = float(entry[mean_key])
            row["{}_std".format(metric_key)] = float(entry[std_key])
            row["{}_count".format(metric_key)] = int(
                entry.get("test_trajectory_count", entry.get("train_trajectory_count", 0))
            )
        rows.append(row)

    validate_rows(case, rows, args.error_step, path)
    rows.sort(key=lambda row: row["epoch"])
    return rows, path


def metric_errors(prediction, fem, geometry, step):
    step = step if step >= 0 else len(prediction["displacement"]) + step
    if step < 0 or step >= len(prediction["displacement"]):
        raise ValueError("Requested error step is outside the trajectory length.")

    node_mask = np.broadcast_to(
        geometry["node_mask"][:, None],
        prediction["displacement"][step].shape,
    )
    gp_scalar_mask = np.broadcast_to(
        geometry["element_mask"][:, None],
        prediction["peeq"][step].shape,
    )
    gp_mises_mask = np.broadcast_to(
        geometry["element_mask"][:, None],
        prediction["stress"][step].shape[:-1],
    )

    return {
        "displacement_rel_l2": relative_l2(
            prediction["displacement"][step],
            fem["displacement"][step],
            node_mask,
        ),
        "von_mises_rel_l2": relative_l2(
            mises(prediction["stress"][step]),
            mises(fem["stress"][step]),
            gp_mises_mask,
        ),
        "peeq_rel_l2": relative_l2(
            prediction["peeq"][step],
            fem["peeq"][step],
            gp_scalar_mask,
        ),
        "back_stress_mises_rel_l2": relative_l2(
            mises(prediction["back_stress"][step]),
            mises(fem["back_stress"][step]),
            gp_mises_mask,
        ),
    }


def evaluate_checkpoint(
    model,
    physics,
    checkpoint_path,
    store,
    records,
    device,
    error_step,
):
    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False,
    )
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    displacement_mode = checkpoint.get("displacement_mode") or "incremental"
    boundary_ansatz = checkpoint.get("boundary_ansatz", "direct")
    loading_mode = checkpoint.get(
        "loading_mode",
        getattr(store, "loading_mode", "displacement"),
    )

    values = {key: [] for key, _ in METRICS}
    with torch.no_grad():
        for record in records:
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
            geometry = store.geometry(record.geometry_id)
            errors = metric_errors(prediction, fem, geometry, error_step)
            for key in values:
                values[key].append(errors[key])

    row = {
        "epoch": checkpoint_epoch(checkpoint_path),
        "error_step": error_step,
    }
    for key, _ in METRICS:
        stats = summarize(values[key])
        row["{}_mean".format(key)] = stats["mean"]
        row["{}_std".format(key)] = stats["std"]
        row["{}_count".format(key)] = stats["count"]
    return row


def evaluate_case(case, args, device):
    data_path = args.data_root / str(args.resolution) / (
        "displacement_{}_plasticity.h5".format(case)
    )
    run_dir = args.run_root / str(args.resolution) / (
        "distance_{}_plasticity".format(case)
    )
    checkpoints = checkpoint_paths(
        run_dir,
        args.checkpoint_stride,
        args.max_checkpoints,
    )
    if not checkpoints:
        raise FileNotFoundError(
            "No checkpoint_epoch_*.pt files found in {}".format(run_dir)
        )

    store = TrajectoryStore(data_path)
    records = store.records
    if args.max_records > 0:
        records = records[: args.max_records]
    if not records:
        raise ValueError("No records available for case {}.".format(case))

    first_checkpoint = torch.load(
        checkpoints[0],
        map_location=device,
        weights_only=False,
    )
    model = model_from_config(first_checkpoint["model_config"]).to(device)
    material = Material(**first_checkpoint["material"])
    physics = IncrementalPlasticity(
        store.mesh,
        material,
        first_checkpoint.get("length", 4.0),
        first_checkpoint.get("height", 4.0),
    ).to(device)

    rows = []
    for index, checkpoint_path in enumerate(checkpoints, start=1):
        row = evaluate_checkpoint(
            model,
            physics,
            checkpoint_path,
            store,
            records,
            device,
            args.error_step,
        )
        rows.append(row)
        print(
            "[{}] {}/{} epoch {}".format(
                case,
                index,
                len(checkpoints),
                row["epoch"],
            ),
            flush=True,
        )
    return rows


def format_axis(axis, ylabel):
    axis.set_xlabel("Epoch")
    axis.set_ylabel(ylabel)
    axis.set_yscale("log", nonpositive="clip")
    axis.grid(True, axis="y", which="major", linewidth=0.45, color="#D8D8D8", alpha=0.75)
    axis.grid(True, axis="y", which="minor", linewidth=0.25, color="#EEEEEE", alpha=0.45)
    axis.grid(True, axis="x", linewidth=0.35, color="#EEEEEE", alpha=0.5)
    axis.tick_params(direction="out", length=3, width=0.7, colors="#272727")
    axis.spines["left"].set_color("#272727")
    axis.spines["bottom"].set_color("#272727")
    axis.margins(x=0.015)


def add_metric_lines_with_std(axis, epochs, rows):
    marker_step = max(1, len(epochs) // 10)
    for key, label in available_metrics(rows):
        style = METRIC_STYLES[key]
        mean = np.asarray(
            [row["{}_mean".format(key)] for row in rows], dtype=np.float64
        )
        std = np.asarray(
            [row["{}_std".format(key)] for row in rows], dtype=np.float64
        )
        lower = np.maximum(mean - std, np.finfo(np.float64).tiny)
        upper = mean + std
        axis.fill_between(
            epochs,
            lower,
            upper,
            color=style["color"],
            alpha=0.18,
            linewidth=0.0,
            zorder=1,
        )
        axis.plot(
            epochs,
            mean,
            label=label,
            color=style["color"],
            linestyle=style["linestyle"],
            marker=style["marker"],
            markevery=marker_step,
            markersize=3.0,
            markerfacecolor="white",
            markeredgewidth=0.8,
            linewidth=1.35,
            zorder=2,
        )


def add_legend(axis):
    handles, labels = axis.get_legend_handles_labels()
    axis.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.2),
        ncol=min(2, len(labels)),
        handlelength=2.6,
        columnspacing=1.2,
        borderaxespad=0.0,
        frameon=False,
    )


def save_figure(figure, output_path):
    figure.savefig(
        output_path,
        dpi=600,
        bbox_inches="tight",
        facecolor="white",
    )
    figure.savefig(
        output_path.with_suffix(".svg"),
        bbox_inches="tight",
        facecolor="white",
    )
    figure.savefig(
        output_path.with_suffix(".pdf"),
        bbox_inches="tight",
        facecolor="white",
    )


def plot_case(case, rows, output_dir, error_step):
    output_dir.mkdir(parents=True, exist_ok=True)
    epochs = np.asarray([row["epoch"] for row in rows], dtype=int)
    suffix = error_step_suffix(error_step)

    figure, axis = plt.subplots(figsize=(4.1, 3.0), constrained_layout=True)
    add_metric_lines_with_std(axis, epochs, rows)
    format_axis(axis, "Relative error")
    add_legend(axis)
    save_figure(
        figure,
        output_dir / "{}_{}_relative_error_evolution.png".format(case, suffix),
    )
    plt.close(figure)


def write_case_rows(case, rows, output_dir, error_step):
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path, json_path = result_paths(case, output_dir, error_step)
    with open(csv_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    with open(json_path, "w", encoding="utf-8") as handle:
        json.dump(rows, handle, indent=2)


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Plot per-epoch relative-error mean/std evolution from saved checkpoints."
        )
    )
    parser.add_argument(
        "--cases",
        nargs="+",
        choices=CASES,
        default=["cycling"],
    )
    parser.add_argument("--resolution", type=int, default=100)
    parser.add_argument(
        "--loading-mode",
        choices=("displacement", "force"),
        default="displacement",
        help="Must match the trained run directory name prefix.",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path("data"),
    )
    parser.add_argument(
        "--run-root",
        type=Path,
        default=Path("runs") / "transolver_pino_material_nodes",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("error_evolution_plots"),
    )
    parser.add_argument(
        "--error-step",
        type=int,
        default=20,
        help="Trajectory step used for error computation. Default 20.",
    )
    parser.add_argument(
        "--max-records",
        type=int,
        default=0,
        help="Use only the first N records for faster testing. Default 0 uses all records.",
    )
    parser.add_argument(
        "--checkpoint-stride",
        type=int,
        default=1,
        help="Evaluate every Nth checkpoint to reduce cost.",
    )
    parser.add_argument(
        "--max-checkpoints",
        type=int,
        default=0,
        help="Evaluate only the first N checkpoints. Default 0 uses all checkpoints.",
    )
    parser.add_argument(
        "--recompute",
        action="store_true",
        help="Ignore cached CSV/JSON results and recompute errors from checkpoints.",
    )
    parser.add_argument("--cpu", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    apply_publication_style()
    if args.checkpoint_stride < 1:
        raise ValueError("--checkpoint-stride must be at least 1.")
    device = torch.device(
        "cpu" if args.cpu or not torch.cuda.is_available() else "cuda"
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for case in args.cases:
        rows = None
        source_path = None
        if not args.recompute:
            rows, source_path = read_case_rows(case, args.output_dir, args.error_step)
            if rows is None:
                rows, source_path = read_history_rows(case, args)

        if rows is None:
            rows = evaluate_case(case, args, device)
            write_case_rows(case, rows, args.output_dir, args.error_step)
        else:
            print(
                "[{}] Loaded cached rows from {}".format(case, source_path),
                flush=True,
            )
        plot_case(case, rows, args.output_dir, args.error_step)
    print("Saved plots and tables to {}".format(args.output_dir), flush=True)


if __name__ == "__main__":
    main()
