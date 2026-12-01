"""Compare FNO vs Transolver relative-error mean/std evolution on cycling.

Reads ``history.json`` from both run directories and writes four figures
(displacement, von Mises stress, PEEQ, back-stress). Each figure overlays
relative-error mean and standard deviation vs epoch for both models.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


METRICS = (
    ("step_displacement_rel_l2", "Displacement", "displacement"),
    ("step_von_mises_rel_l2", "von Mises stress", "von_mises_stress"),
    ("step_peeq_rel_l2", "PEEQ", "peeq"),
    ("step_back_stress_mises_rel_l2", "Back-stress", "back_stress"),
)

# Color distinguishes model; linestyle distinguishes mean vs s.d.
MODEL_STYLES = {
    "FNO": {
        "color": "#0072B2",
        "marker": "s",
    },
    "Transolver": {
        "color": "#8B1A1A",
        "marker": "o",
    },
}
STAT_STYLES = {
    "mean": {
        "linestyle": "-",
        "label_suffix": "mean",
    },
    "std": {
        "linestyle": "--",
        "label_suffix": "s.d.",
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


def history_path(run_root: Path, resolution: int, case: str) -> Path:
    return (
        run_root
        / str(resolution)
        / "distance_{}_plasticity".format(case)
        / "history.json"
    )


def load_history_series(path: Path, error_step: int):
    if not path.exists():
        raise FileNotFoundError("Missing history file: {}".format(path))

    with open(path, "r", encoding="utf-8") as handle:
        history = json.load(handle)

    epochs = []
    series = {
        metric_key: {"mean": [], "std": []}
        for metric_key, _, _ in METRICS
    }
    for entry in history:
        if int(entry.get("evaluation_step", error_step)) != error_step:
            continue
        missing = []
        for metric_key, _, _ in METRICS:
            mean_key = "{}_mean".format(metric_key)
            std_key = "{}_std".format(metric_key)
            if mean_key not in entry or std_key not in entry:
                missing.append(metric_key)
        if missing:
            raise KeyError(
                "{} is missing metrics: {}".format(path, ", ".join(missing))
            )
        epochs.append(int(entry["epoch"]))
        for metric_key, _, _ in METRICS:
            series[metric_key]["mean"].append(float(entry["{}_mean".format(metric_key)]))
            series[metric_key]["std"].append(float(entry["{}_std".format(metric_key)]))

    if not epochs:
        raise ValueError(
            "No history entries with evaluation_step={} in {}".format(
                error_step,
                path,
            )
        )

    return np.asarray(epochs, dtype=int), series


def format_axis(axis):
    axis.set_xlabel("Epoch")
    axis.set_ylabel("Relative error")
    axis.set_yscale("log", nonpositive="clip")
    axis.grid(True, axis="y", which="major", linewidth=0.45, color="#D8D8D8", alpha=0.75)
    axis.grid(True, axis="y", which="minor", linewidth=0.25, color="#EEEEEE", alpha=0.45)
    axis.grid(True, axis="x", linewidth=0.35, color="#EEEEEE", alpha=0.5)
    axis.tick_params(direction="out", length=3, width=0.7, colors="#272727")
    axis.spines["left"].set_color("#272727")
    axis.spines["bottom"].set_color("#272727")
    axis.margins(x=0.015)


def plot_model_stat_line(axis, epochs, values, model_name, stat_key):
    model_style = MODEL_STYLES[model_name]
    stat_style = STAT_STYLES[stat_key]
    marker_step = max(1, len(epochs) // 10)
    axis.plot(
        epochs,
        values,
        label="{} {}".format(model_name, stat_style["label_suffix"]),
        color=model_style["color"],
        linestyle=stat_style["linestyle"],
        marker=model_style["marker"],
        markevery=marker_step,
        markersize=3.2,
        markerfacecolor="white",
        markeredgewidth=0.85,
        linewidth=1.4,
    )


def save_figure(figure, output_path: Path):
    output_path.parent.mkdir(parents=True, exist_ok=True)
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


def plot_metric(
    metric_key,
    file_stem,
    model_data,
    output_dir: Path,
    case: str,
    error_step: int,
):
    figure, axis = plt.subplots(figsize=(4.4, 3.1), constrained_layout=True)

    for model_name, (epochs, series) in model_data.items():
        for stat_key in ("mean", "std"):
            plot_model_stat_line(
                axis,
                epochs,
                series[metric_key][stat_key],
                model_name,
                stat_key,
            )

    format_axis(axis)
    axis.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.18),
        ncol=2,
        handlelength=2.4,
        columnspacing=1.1,
        borderaxespad=0.0,
    )

    suffix = "step{:02d}".format(error_step)
    output_path = output_dir / "{}_{}_{}_fno_vs_transolver.png".format(
        case,
        suffix,
        file_stem,
    )
    save_figure(figure, output_path)
    plt.close(figure)
    return output_path


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Plot FNO vs Transolver relative-error mean/std evolution "
            "for cycling from history.json."
        )
    )
    parser.add_argument("--case", default="cycling", choices=("cycling",))
    parser.add_argument("--resolution", type=int, default=100)
    parser.add_argument(
        "--error-step",
        type=int,
        default=20,
        help="Keep only history entries with this evaluation_step.",
    )
    parser.add_argument(
        "--fno-run-root",
        type=Path,
        default=Path("runs") / "fno_pino_material_nodes",
    )
    parser.add_argument(
        "--transolver-run-root",
        type=Path,
        default=Path("runs") / "transolver_pino_material_nodes",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("error_evolution_plots"),
    )
    return parser.parse_args()


def main():
    args = parse_args()
    apply_publication_style()

    fno_path = history_path(args.fno_run_root, args.resolution, args.case)
    transolver_path = history_path(
        args.transolver_run_root,
        args.resolution,
        args.case,
    )

    model_data = {
        "FNO": load_history_series(fno_path, args.error_step),
        "Transolver": load_history_series(transolver_path, args.error_step),
    }

    print("FNO history: {}".format(fno_path), flush=True)
    print("Transolver history: {}".format(transolver_path), flush=True)
    print(
        "epochs: FNO={}, Transolver={}".format(
            len(model_data["FNO"][0]),
            len(model_data["Transolver"][0]),
        ),
        flush=True,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for metric_key, _, file_stem in METRICS:
        output_path = plot_metric(
            metric_key,
            file_stem,
            model_data,
            args.output_dir,
            args.case,
            args.error_step,
        )
        print("wrote {}".format(output_path), flush=True)


if __name__ == "__main__":
    main()
