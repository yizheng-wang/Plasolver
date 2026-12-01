"""Compare FEM reaction-force trajectories at 100 and 500 mesh resolutions."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


COLORS = {"x": "#3A6EA5", "y": "#D98C3F", "grid": "#D8DDE6"}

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
        "legend.fontsize": 6.3,
        "legend.frameon": False,
        "lines.linewidth": 1.45,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
    }
)


def load_fem(path: Path, trajectory: str | None) -> tuple[str, np.ndarray, np.ndarray]:
    with h5py.File(path, "r") as handle:
        trajectories = handle["trajectories"]
        key = trajectory or sorted(trajectories.keys())[0]
        if key not in trajectories:
            raise KeyError(f"Trajectory {key!r} not found in {path}")
        group = trajectories[key]
        schedule_key = "load_schedule" if "load_schedule" in group else "displacement_schedule"
        return key, group[schedule_key][:], group["reaction"][:]


def style_axis(axis: plt.Axes) -> None:
    axis.grid(True, color=COLORS["grid"], linewidth=0.45, alpha=0.65)
    axis.set_axisbelow(True)
    axis.tick_params(direction="out", length=3, width=0.7, pad=2)


def save_source_data(
    path: Path,
    schedules: dict[str, np.ndarray],
    reactions: dict[str, np.ndarray],
) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["resolution", "step", "applied_load", "reaction_x", "reaction_y"])
        for resolution in ("100", "500"):
            applied = np.linalg.norm(schedules[resolution], axis=-1)
            for step, (load, reaction) in enumerate(zip(applied, reactions[resolution])):
                writer.writerow([resolution, step, load, reaction[0], reaction[1]])


def plot(args: argparse.Namespace) -> None:
    inputs = {
        "100": Path(args.data_root) / "100" / f"displacement_{args.case}_plasticity.h5",
        "500": Path(args.data_root) / "500" / f"displacement_{args.case}_plasticity.h5",
    }
    schedules: dict[str, np.ndarray] = {}
    reactions: dict[str, np.ndarray] = {}
    trajectory_names: dict[str, str] = {}
    for resolution, path in inputs.items():
        trajectory_names[resolution], schedules[resolution], reactions[resolution] = load_fem(
            path, args.trajectory
        )

    if schedules["100"].shape != schedules["500"].shape or not np.allclose(
        schedules["100"], schedules["500"], rtol=0.0, atol=1e-12
    ):
        raise ValueError("The 100 and 500 resolution load schedules are not aligned.")

    load_axis = np.linalg.norm(schedules["500"], axis=-1)
    rel_l2 = np.linalg.norm(reactions["100"] - reactions["500"]) / np.linalg.norm(
        reactions["500"]
    )

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.85), constrained_layout=True)
    styles = {"100": ("--", 0.95), "500": ("-", 1.0)}
    for resolution in ("500", "100"):
        linestyle, alpha = styles[resolution]
        axes[0].plot(
            load_axis,
            reactions[resolution][:, 0],
            linestyle=linestyle,
            color=COLORS["x"],
            alpha=alpha,
            label=f"{resolution} resolution, $R_x$",
        )
        axes[0].plot(
            load_axis,
            reactions[resolution][:, 1],
            linestyle=linestyle,
            color=COLORS["y"],
            alpha=alpha,
            label=f"{resolution} resolution, $R_y$",
        )
        axes[1].plot(
            reactions[resolution][:, 0],
            reactions[resolution][:, 1],
            linestyle=linestyle,
            color="#2E4057" if resolution == "500" else "#C84C3A",
            alpha=alpha,
            label=f"{resolution} resolution",
        )

    axes[0].set_xlabel("Applied load magnitude")
    axes[0].set_ylabel("Reaction force")
    axes[0].set_title("FEM reaction-force history")
    axes[0].legend(ncol=2, columnspacing=1.0, handlelength=2.4)
    axes[0].text(
        0.02,
        0.97,
        f"Relative $L_2$ difference = {rel_l2:.3%}",
        transform=axes[0].transAxes,
        fontsize=6.5,
        va="top",
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.82, "pad": 1.5},
    )

    axes[1].set_xlabel("Reaction force, $R_x$")
    axes[1].set_ylabel("Reaction force, $R_y$")
    axes[1].set_title("FEM X–Y reaction-force path")
    axes[1].legend()
    axes[1].scatter(
        reactions["500"][0, 0], reactions["500"][0, 1], s=18, color="#3A7D44", zorder=3
    )
    axes[1].annotate(
        "Start",
        reactions["500"][0],
        xytext=(5, 4),
        textcoords="offset points",
        fontsize=6.3,
    )
    for axis in axes:
        style_axis(axis)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = output_dir / f"fem_force_100_vs_500_{args.case}"
    fig.savefig(stem.with_suffix(".png"), dpi=400, bbox_inches="tight", facecolor="white")
    fig.savefig(stem.with_suffix(".svg"), bbox_inches="tight", facecolor="white")
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    fig.savefig(stem.with_suffix(".tiff"), dpi=600, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    save_source_data(stem.with_name(stem.name + "_source_data.csv"), schedules, reactions)

    print(f"Trajectory 100: {trajectory_names['100']}")
    print(f"Trajectory 500: {trajectory_names['500']}")
    print(f"Relative L2 difference: {rel_l2:.8f}")
    print(f"Saved: {stem}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--case",
        choices=("cycling", "loading_unloading", "nonproportional"),
        default="cycling",
    )
    parser.add_argument("--trajectory", default=None)
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--output-dir", default="fem_resolution_comparison")
    return parser.parse_args()


if __name__ == "__main__":
    plot(parse_args())
