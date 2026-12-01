"""Compare Transolver-PINO vs data-only relative errors (mean and std).

Reads training ``history.json`` from both run directories and plots the four
step-wise relative L2 metrics used in ``train.py`` / ``plot_error_evolution.py``:

  1. Displacement
  2. von Mises stress
  3. PEEQ
  4. Back-stress (von Mises of alpha)

Outputs:
  - one 2x2 evolution figure: mean curves with shaded +/- std (PINO vs data)
  - final-epoch grouped bar chart with mean +/- std
  - CSV / JSON tables
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


CASES = ("nonproportional", "loading_unloading", "cycling")
CASE_TITLES = {
    "nonproportional": "Non-proportional",
    "loading_unloading": "Loading-unloading",
    "cycling": "Cycling",
}
METHODS = (
    ("pino", "PINO", "#0072B2", "-"),
    ("data", "Data", "#D55E00", "--"),
)
METRICS = (
    ("displacement_rel_l2", "Displacement", "step_displacement_rel_l2"),
    ("von_mises_rel_l2", "von Mises stress", "step_von_mises_rel_l2"),
    ("peeq_rel_l2", "PEEQ", "step_peeq_rel_l2"),
    ("back_stress_mises_rel_l2", "Back-stress", "step_back_stress_mises_rel_l2"),
)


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


def history_path(run_root, resolution, case):
    return (
        Path(run_root)
        / str(resolution)
        / "displacement_{}_plasticity".format(case)
        / "history.json"
    )


def load_history_rows(path, error_step):
    with open(path, "r", encoding="utf-8") as handle:
        history = json.load(handle)

    rows = []
    for entry in history:
        if int(entry.get("evaluation_step", error_step)) != error_step:
            continue
        row = {
            "epoch": int(entry["epoch"]),
            "error_step": error_step,
        }
        complete = True
        for metric_key, _, history_prefix in METRICS:
            mean_key = "{}_mean".format(history_prefix)
            std_key = "{}_std".format(history_prefix)
            if mean_key not in entry or std_key not in entry:
                complete = False
                break
            row["{}_mean".format(metric_key)] = float(entry[mean_key])
            row["{}_std".format(metric_key)] = float(entry[std_key])
        if complete:
            rows.append(row)

    if not rows:
        raise ValueError(
            "No complete history rows with evaluation_step={} in {}".format(
                error_step, path
            )
        )
    rows.sort(key=lambda row: row["epoch"])
    return rows


def load_method_histories(args, case):
    histories = {}
    sources = {}
    for method_key, _, _, _ in METHODS:
        run_root = getattr(args, "{}_run_root".format(method_key))
        path = history_path(run_root, args.resolution, case)
        if not path.exists():
            raise FileNotFoundError(
                "Missing {} history for case '{}': {}".format(
                    method_key.upper(), case, path
                )
            )
        histories[method_key] = load_history_rows(path, args.error_step)
        sources[method_key] = path
    return histories, sources


def format_axis(axis, ylabel, title=None):
    axis.set_xlabel("Epoch")
    axis.set_ylabel(ylabel)
    if title is not None:
        axis.set_title(title)
    axis.set_yscale("log", nonpositive="clip")
    axis.grid(True, axis="y", which="major", linewidth=0.45, color="#D8D8D8", alpha=0.75)
    axis.grid(True, axis="y", which="minor", linewidth=0.25, color="#EEEEEE", alpha=0.45)
    axis.grid(True, axis="x", linewidth=0.35, color="#EEEEEE", alpha=0.5)
    axis.tick_params(direction="out", length=3, width=0.7, colors="#272727")
    axis.spines["left"].set_color("#272727")
    axis.spines["bottom"].set_color("#272727")
    axis.margins(x=0.015)


def save_figure(figure, output_path):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    stem = output_path.with_suffix("")
    figure.savefig(
        "{}.png".format(stem),
        dpi=600,
        bbox_inches="tight",
        facecolor="white",
    )
    figure.savefig(
        "{}.pdf".format(stem),
        bbox_inches="tight",
        facecolor="white",
    )
    figure.savefig(
        "{}.svg".format(stem),
        bbox_inches="tight",
        facecolor="white",
    )
    print("saved {}".format(stem.with_suffix(".png")), flush=True)


def plot_metric_evolution(histories, case, output_dir, error_step):
    """One 2x2 figure: mean curves with shaded +/- std bands for PINO vs data."""
    figure, axes = plt.subplots(
        2,
        2,
        figsize=(9.2, 6.0),
        gridspec_kw={"hspace": 0.55, "wspace": 0.22},
    )
    axes = axes.ravel()

    for axis, (metric_key, label, _) in zip(axes, METRICS):
        for method_key, method_label, color, linestyle in METHODS:
            rows = histories[method_key]
            epochs = np.asarray([row["epoch"] for row in rows], dtype=float)
            means = np.asarray(
                [row["{}_mean".format(metric_key)] for row in rows],
                dtype=float,
            )
            stds = np.asarray(
                [row["{}_std".format(metric_key)] for row in rows],
                dtype=float,
            )
            # Keep the band positive on a log axis; floor at 1% of the mean
            # so mean < std does not collapse to machine epsilon.
            lower = np.maximum(means - stds, means * 0.01)
            upper = means + stds
            axis.fill_between(
                epochs,
                lower,
                upper,
                color=color,
                alpha=0.18,
                linewidth=0,
                zorder=1,
            )
            marker_step = max(1, len(epochs) // 10)
            axis.plot(
                epochs,
                means,
                label=method_label,
                color=color,
                linestyle=linestyle,
                marker="o",
                markevery=marker_step,
                markersize=2.8,
                markerfacecolor="white",
                markeredgewidth=0.75,
                linewidth=1.4,
                zorder=2,
            )
        format_axis(axis, "Relative error (mean ± s.d.)", title=label)
        axis.legend(loc="best", handlelength=2.4)

    stem = output_dir / "{}_step{:02d}_pino_vs_data_mean_std".format(
        case, error_step
    )
    save_figure(figure, stem)
    plt.close(figure)


def final_summary_rows(histories, case, error_step):
    rows = []
    for method_key, method_label, _, _ in METHODS:
        last = histories[method_key][-1]
        row = {
            "case": case,
            "method": method_key,
            "method_label": method_label,
            "epoch": int(last["epoch"]),
            "error_step": error_step,
        }
        for metric_key, _, _ in METRICS:
            row["{}_mean".format(metric_key)] = float(
                last["{}_mean".format(metric_key)]
            )
            row["{}_std".format(metric_key)] = float(
                last["{}_std".format(metric_key)]
            )
        rows.append(row)
    return rows


def plot_final_bar(summary_rows, case, output_dir, error_step):
    labels = [label for _, label, _ in METRICS]
    x = np.arange(len(labels), dtype=float)
    width = 0.34

    figure, axes = plt.subplots(1, 2, figsize=(8.6, 3.1), constrained_layout=True)
    panels = (
        ("mean", "Relative error (mean)", axes[0]),
        ("std", "Relative error s.d.", axes[1]),
    )

    for stat_suffix, ylabel, axis in panels:
        for offset, (method_key, method_label, color, _) in zip((-0.5, 0.5), METHODS):
            row = next(item for item in summary_rows if item["method"] == method_key)
            values = [
                row["{}_{}".format(metric_key, stat_suffix)]
                for metric_key, _, _ in METRICS
            ]
            if stat_suffix == "mean":
                yerr = [
                    row["{}_std".format(metric_key)] for metric_key, _, _ in METRICS
                ]
                axis.bar(
                    x + offset * width,
                    values,
                    width=width,
                    color=color,
                    edgecolor="white",
                    linewidth=0.6,
                    yerr=yerr,
                    capsize=2.5,
                    error_kw={"elinewidth": 0.9, "ecolor": "#333333"},
                    label=method_label,
                )
            else:
                axis.bar(
                    x + offset * width,
                    values,
                    width=width,
                    color=color,
                    edgecolor="white",
                    linewidth=0.6,
                    label=method_label,
                )
        axis.set_xticks(x)
        axis.set_xticklabels(labels, rotation=20, ha="right")
        axis.set_ylabel(ylabel)
        axis.set_yscale("log", nonpositive="clip")
        axis.grid(True, axis="y", which="major", linewidth=0.45, color="#D8D8D8")
        axis.spines["right"].set_visible(False)
        axis.spines["top"].set_visible(False)
        axis.legend(loc="best", handlelength=1.6)

    figure.suptitle(
        "{} (step {}, final epoch)".format(CASE_TITLES[case], error_step),
        fontsize=10,
    )
    stem = output_dir / "{}_step{:02d}_pino_vs_data_final_bar".format(
        case, error_step
    )
    save_figure(figure, stem)
    plt.close(figure)


def write_tables(histories, summary_rows, case, output_dir, error_step):
    output_dir.mkdir(parents=True, exist_ok=True)
    suffix = "step{:02d}".format(error_step)

    evolution_rows = []
    for method_key, method_label, _, _ in METHODS:
        for row in histories[method_key]:
            item = {
                "case": case,
                "method": method_key,
                "method_label": method_label,
                "epoch": row["epoch"],
                "error_step": row["error_step"],
            }
            for metric_key, _, _ in METRICS:
                item["{}_mean".format(metric_key)] = row[
                    "{}_mean".format(metric_key)
                ]
                item["{}_std".format(metric_key)] = row[
                    "{}_std".format(metric_key)
                ]
            evolution_rows.append(item)

    evolution_csv = output_dir / "{}_{}_pino_vs_data_evolution.csv".format(
        case, suffix
    )
    with open(evolution_csv, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(evolution_rows[0].keys()))
        writer.writeheader()
        writer.writerows(evolution_rows)

    summary_csv = output_dir / "{}_{}_pino_vs_data_final.csv".format(case, suffix)
    with open(summary_csv, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    summary_json = output_dir / "{}_{}_pino_vs_data_final.json".format(case, suffix)
    with open(summary_json, "w", encoding="utf-8") as handle:
        json.dump(summary_rows, handle, indent=2)

    print("saved {}".format(evolution_csv), flush=True)
    print("saved {}".format(summary_csv), flush=True)


def print_final_table(summary_rows):
    header = "{:<8} {:>10} {:>14} {:>14} {:>14} {:>14}".format(
        "Method",
        "Epoch",
        "Disp mean",
        "vM mean",
        "PEEQ mean",
        "Back mean",
    )
    print(header, flush=True)
    print("-" * len(header), flush=True)
    for row in summary_rows:
        print(
            "{:<8} {:>10d} {:>14.4e} {:>14.4e} {:>14.4e} {:>14.4e}".format(
                row["method_label"],
                row["epoch"],
                row["displacement_rel_l2_mean"],
                row["von_mises_rel_l2_mean"],
                row["peeq_rel_l2_mean"],
                row["back_stress_mises_rel_l2_mean"],
            ),
            flush=True,
        )
        print(
            "{:<8} {:>10} {:>14.4e} {:>14.4e} {:>14.4e} {:>14.4e}".format(
                "  +/-std",
                "",
                row["displacement_rel_l2_std"],
                row["von_mises_rel_l2_std"],
                row["peeq_rel_l2_std"],
                row["back_stress_mises_rel_l2_std"],
            ),
            flush=True,
        )


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Compare PINO vs data-only on four relative L2 errors (mean and std) "
            "from training history.json."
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
        "--pino-run-root",
        type=Path,
        default=Path("runs") / "transolver_pino_material_nodes",
    )
    parser.add_argument(
        "--data-run-root",
        type=Path,
        default=Path("runs") / "transolver_data_material_nodes",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("figures") / "pino_vs_data",
    )
    parser.add_argument(
        "--error-step",
        type=int,
        default=20,
        help="Trajectory step used in history evaluation metrics. Default 20.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    apply_publication_style()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    for case in args.cases:
        histories, sources = load_method_histories(args, case)
        for method_key, path in sources.items():
            print(
                "[{}] loaded {} from {}".format(case, method_key, path),
                flush=True,
            )

        plot_metric_evolution(
            histories,
            case,
            args.output_dir,
            args.error_step,
        )

        summary_rows = final_summary_rows(histories, case, args.error_step)
        plot_final_bar(summary_rows, case, args.output_dir, args.error_step)
        write_tables(histories, summary_rows, case, args.output_dir, args.error_step)
        print_final_table(summary_rows)

    print("Saved PINO vs data comparison to {}".format(args.output_dir), flush=True)


if __name__ == "__main__":
    main()
