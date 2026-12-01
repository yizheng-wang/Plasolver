"""Batch-size ablation: relative-error convergence (1x4 x 3 figures)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

PALETTE = {
    "blue_main": "#0F4D92",
    "green_3": "#8BCF8B",
    "red_strong": "#B64342",
    "teal": "#42949E",
    "violet": "#9A4D8E",
    "neutral_dark": "#4D4D4D",
}

# Batch size -> color (smaller batch = stronger signal)
BS_COLORS = {
    1: PALETTE["red_strong"],
    2: PALETTE["violet"],
    4: PALETTE["teal"],
    8: PALETTE["blue_main"],
}

METRICS = [
    (
        "step_displacement_rel_l2_mean",
        "Displacement",
        r"Rel. $L_2$ error",
    ),
    (
        "step_peeq_rel_l2_mean",
        "Equivalent plastic strain",
        r"Rel. $L_2$ error",
    ),
    (
        "step_von_mises_rel_l2_mean",
        "von Mises stress",
        r"Rel. $L_2$ error",
    ),
    (
        "step_back_stress_mises_rel_l2_mean",
        "Back stress",
        r"Rel. $L_2$ error",
    ),
]

X_AXES = [
    {
        "key": "epoch",
        "label": "Epoch",
        "filename": "rel_error_vs_epoch",
        "title": "Relative error vs epoch",
        "scale": 1.0,
        "xlim": None,
    },
    {
        "key": "optimizer_updates",
        "label": "Optimizer updates",
        "filename": "rel_error_vs_optimizer_updates",
        "title": "Relative error vs optimizer updates",
        "scale": 1.0,
        "xlim": None,
    },
    {
        "key": "train_time_s_cumulative",
        "label": "Training time (h)",
        "filename": "rel_error_vs_train_time",
        "title": "Relative error vs training time",
        "scale": 1.0 / 3600.0,
        "xlim": None,
    },
]


def apply_publication_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "font.size": 7,
            "axes.labelsize": 7,
            "axes.titlesize": 8,
            "xtick.labelsize": 6,
            "ytick.labelsize": 6,
            "legend.fontsize": 6.5,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.linewidth": 0.8,
            "legend.frameon": False,
            "lines.linewidth": 1.2,
            "xtick.major.width": 0.7,
            "ytick.major.width": 0.7,
            "xtick.major.size": 3.0,
            "ytick.major.size": 3.0,
        }
    )


def load_runs() -> dict[int, list[dict]]:
    runs: dict[int, list[dict]] = {}
    for path in sorted(ROOT.glob("bs*/history.json")):
        hist = json.loads(path.read_text(encoding="utf-8"))
        if not hist:
            continue
        bs = int(hist[0]["batch_size"])
        runs[bs] = hist
    return dict(sorted(runs.items()))


def save_pub(fig: plt.Figure, stem: Path, dpi: int = 600) -> None:
    fig.savefig(f"{stem}.svg", bbox_inches="tight")
    fig.savefig(f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(f"{stem}.tiff", dpi=dpi, bbox_inches="tight")
    fig.savefig(f"{stem}.png", dpi=300, bbox_inches="tight")


def plot_one_figure(runs: dict[int, list[dict]], x_cfg: dict) -> Path:
    # Double-column width ~183 mm; modest height for 1x4 row
    fig_w_in = 183 / 25.4
    fig_h_in = 48 / 25.4
    fig, axes = plt.subplots(1, 4, figsize=(fig_w_in, fig_h_in), sharey=False)

    panel_labels = "abcd"
    for ax, (metric_key, metric_title, ylabel), lab in zip(axes, METRICS, panel_labels):
        for bs, hist in runs.items():
            x = np.asarray([row[x_cfg["key"]] for row in hist], dtype=float) * x_cfg["scale"]
            y = np.asarray([row[metric_key] for row in hist], dtype=float)
            label = f"BS={bs}"
            if bs == 1 and len(hist) < 200:
                label = f"BS={bs} (n={len(hist)})"
            ax.plot(
                x,
                y,
                color=BS_COLORS.get(bs, PALETTE["neutral_dark"]),
                label=label,
                zorder=3 if bs == 2 else 2,
            )

        ax.set_yscale("log")
        ax.set_xlabel(x_cfg["label"])
        ax.set_ylabel(ylabel)
        ax.set_title(metric_title, pad=3)
        # ax.text(
        #     -0.18,
        #     1.08,
        #     lab,
        #     transform=ax.transAxes,
        #     fontsize=8,
        #     fontweight="bold",
        #     va="bottom",
        #     ha="left",
        # )
        ax.grid(True, which="both", axis="y", linestyle=":", linewidth=0.4, alpha=0.55)
        ax.grid(True, which="major", axis="x", linestyle=":", linewidth=0.4, alpha=0.45)
        ax.set_axisbelow(True)

    # Shared legend above the row
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=len(runs),
        bbox_to_anchor=(0.5, 1.12),
        handlelength=1.6,
        columnspacing=1.2,
    )
    fig.suptitle(x_cfg["title"], y=1.22, fontsize=8, fontweight="bold")
    fig.tight_layout(w_pad=1.2)

    out = OUT_DIR / x_cfg["filename"]
    save_pub(fig, out)
    plt.close(fig)
    return out


def main() -> None:
    apply_publication_style()
    runs = load_runs()
    if not runs:
        raise SystemExit(f"No history.json found under {ROOT}")

    print("Loaded batch sizes:", list(runs.keys()))
    for bs, hist in runs.items():
        last = hist[-1]
        print(
            f"  BS={bs}: epochs={len(hist)}, "
            f"opt={last['optimizer_updates']}, "
            f"time_h={last['train_time_s_cumulative']/3600:.2f}"
        )

    for x_cfg in X_AXES:
        out = plot_one_figure(runs, x_cfg)
        print(f"Wrote {out}.{{svg,pdf,tiff,png}}")


if __name__ == "__main__":
    main()
