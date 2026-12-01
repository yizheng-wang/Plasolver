"""Compare stepwise vs trajectory relative-error evolution."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "figures_stepwise_vs_trajectory"
OUT.mkdir(parents=True, exist_ok=True)

METRICS = [
    ("step_displacement_rel_l2_mean", "Displacement"),
    ("step_peeq_rel_l2_mean", "Equivalent plastic strain"),
    ("step_von_mises_rel_l2_mean", "von Mises stress"),
    ("step_back_stress_mises_rel_l2_mean", "Back stress"),
]

COLORS = {
    "stepwise": "#0F4D92",
    "trajectory": "#B64342",
}


def load_history(name: str) -> list[dict]:
    with open(ROOT / name / "history.json", encoding="utf-8") as f:
        return json.load(f)


def main() -> None:
    stepwise = load_history("displacement_loading_unloading_plasticity_stepwise")
    trajectory = load_history("displacement_loading_unloading_plasticity_trajectory")

    mpl.rcParams.update(
        {
            "font.size": 10,
            "axes.labelsize": 11,
            "axes.titlesize": 11,
            "legend.fontsize": 9,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
        }
    )

    # Log-scale panel (main)
    fig, axes = plt.subplots(1, 4, figsize=(12.5, 3.2), sharey=False)
    for ax, (key, title) in zip(axes, METRICS):
        sx = np.array([r["epoch"] for r in stepwise], dtype=float)
        sy = np.array([r[key] for r in stepwise], dtype=float)
        tx = np.array([r["epoch"] for r in trajectory], dtype=float)
        ty = np.array([r[key] for r in trajectory], dtype=float)

        ax.plot(
            sx,
            sy,
            color=COLORS["stepwise"],
            lw=1.8,
            marker="o",
            ms=3.5,
            label="Stepwise",
            zorder=3,
        )
        ax.plot(
            tx,
            ty,
            color=COLORS["trajectory"],
            lw=1.8,
            marker="s",
            ms=3.5,
            label="Trajectory",
            zorder=3,
        )

        si = int(np.argmin(sy))
        ti = int(np.argmin(ty))
        ax.scatter(
            [sx[si]],
            [sy[si]],
            s=55,
            facecolors="none",
            edgecolors=COLORS["stepwise"],
            linewidths=1.6,
            zorder=4,
        )
        ax.scatter(
            [tx[ti]],
            [ty[ti]],
            s=55,
            facecolors="none",
            edgecolors=COLORS["trajectory"],
            linewidths=1.6,
            zorder=4,
        )

        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.set_xlim(0.5, max(sx.max(), tx.max()) + 0.5)
        ax.grid(True, axis="y", alpha=0.25, lw=0.6)
        ax.set_yscale("log")

    axes[0].set_ylabel(r"Relative $L_2$ error")
    axes[0].legend(frameon=False, loc="upper right")
    fig.suptitle(
        "Loading–unloading plasticity · relative error evolution (eval. step 20)",
        y=1.05,
        fontsize=12,
    )
    fig.tight_layout()

    png = OUT / "rel_error_evolution_stepwise_vs_trajectory.png"
    svg = OUT / "rel_error_evolution_stepwise_vs_trajectory.svg"
    fig.savefig(png)
    fig.savefig(svg)
    print(f"saved {png}")
    print(f"saved {svg}")

    # Linear-scale companion
    fig2, axes2 = plt.subplots(1, 4, figsize=(12.5, 3.2), sharey=False)
    for ax, (key, title) in zip(axes2, METRICS):
        sx = np.array([r["epoch"] for r in stepwise], dtype=float)
        sy = np.array([r[key] for r in stepwise], dtype=float)
        tx = np.array([r["epoch"] for r in trajectory], dtype=float)
        ty = np.array([r[key] for r in trajectory], dtype=float)
        ax.plot(
            sx,
            sy,
            color=COLORS["stepwise"],
            lw=1.8,
            marker="o",
            ms=3.5,
            label="Stepwise",
        )
        ax.plot(
            tx,
            ty,
            color=COLORS["trajectory"],
            lw=1.8,
            marker="s",
            ms=3.5,
            label="Trajectory",
        )
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.set_xlim(0.5, max(sx.max(), tx.max()) + 0.5)
        ax.grid(True, axis="y", alpha=0.25, lw=0.6)
        ax.set_ylim(bottom=0)

    axes2[0].set_ylabel(r"Relative $L_2$ error")
    axes2[0].legend(frameon=False, loc="upper right")
    fig2.suptitle(
        "Loading–unloading plasticity · relative error evolution (linear scale)",
        y=1.05,
        fontsize=12,
    )
    fig2.tight_layout()
    png2 = OUT / "rel_error_evolution_stepwise_vs_trajectory_linear.png"
    fig2.savefig(png2)
    print(f"saved {png2}")


if __name__ == "__main__":
    main()
