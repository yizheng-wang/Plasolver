"""Plot step-20 FEM/DEM efficiency from the summary CSV in this folder.

Run with no arguments:

    python plot_step20_efficiency.py

The script reads ``step20_fem_dem_timing_summary.csv`` next to itself and
exports PNG, PDF, editable SVG, and 600-dpi TIFF figures.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


HERE = Path(__file__).resolve().parent
DEFAULT_CSV = HERE / "step20_fem_dem_timing_summary.csv"
DEFAULT_OUTPUT = HERE / "step20_dem_fem_efficiency_vs_dofs_1x2"

COLORS = {
    "fem": "#2E4057",
    "dem": "#C84C3A",
    "ratio": "#6F4E7C",
    "parity": "#3A7D44",
}

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
    }
)


def resolve_from_script(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else HERE / path


def load_rows(csv_path: Path) -> list[dict[str, float | int]]:
    required = {"nx", "nodes", "fem_total_time_s", "dem_total_time_s"}
    with csv_path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        missing = required.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(
                "CSV is missing required columns: {}".format(", ".join(sorted(missing)))
            )

        rows = []
        for line_number, source in enumerate(reader, start=2):
            try:
                nx = int(source["nx"])
                nodes = int(source["nodes"])
                fem_time = float(source["fem_total_time_s"])
                dem_time = float(source["dem_total_time_s"])
            except (TypeError, ValueError) as exc:
                raise ValueError("Invalid numeric value on CSV line {}".format(line_number)) from exc

            if nx <= 0 or nodes <= 0 or fem_time <= 0.0 or dem_time <= 0.0:
                raise ValueError("Resolution, nodes, and times must be positive on line {}".format(line_number))

            rows.append(
                {
                    "nx": nx,
                    "nodes": nodes,
                    "dofs": 2 * nodes,
                    "fem_time": fem_time,
                    "dem_time": dem_time,
                    "ratio": dem_time / fem_time,
                }
            )

    if not rows:
        raise ValueError("CSV contains no data rows: {}".format(csv_path))

    rows.sort(key=lambda row: int(row["dofs"]))
    dofs = [int(row["dofs"]) for row in rows]
    if len(dofs) != len(set(dofs)):
        raise ValueError("CSV contains duplicate DOF values")
    return rows


def make_figure(rows: list[dict[str, float | int]]):
    dofs = [int(row["dofs"]) for row in rows]
    fem = [float(row["fem_time"]) for row in rows]
    dem = [float(row["dem_time"]) for row in rows]
    ratios = [float(row["ratio"]) for row in rows]

    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.0), constrained_layout=True)
    fig.set_constrained_layout_pads(w_pad=0.08, h_pad=0.02, wspace=0.18, hspace=0.02)

    axes[0].plot(
        dofs,
        fem,
        "o-",
        color=COLORS["fem"],
        label="FEM",
        linewidth=1.6,
        markersize=4,
    )
    axes[0].plot(
        dofs,
        dem,
        "s-",
        color=COLORS["dem"],
        label="DEM",
        linewidth=1.6,
        markersize=4,
    )
    axes[0].set_xlabel("Number of DOFs")
    axes[0].set_ylabel("Total Time (s)")
    axes[0].set_title("Total Solve Time vs DOFs")
    axes[0].set_xscale("log")
    axes[0].set_yscale("log")
    axes[0].grid(True, which="both", alpha=0.35, linewidth=0.5)
    axes[0].legend()

    axes[1].plot(
        dofs,
        ratios,
        "D-",
        color=COLORS["ratio"],
        label="DEM / FEM",
        linewidth=1.6,
        markersize=4,
    )
    axes[1].axhline(
        1.0,
        color=COLORS["parity"],
        linestyle="--",
        linewidth=1.0,
        label="Parity",
    )
    axes[1].set_xlabel("Number of DOFs")
    axes[1].set_ylabel("Time Ratio DEM/FEM")
    axes[1].set_title("Relative Cost vs DOFs")
    axes[1].set_xscale("log")
    axes[1].set_yscale("log")
    axes[1].grid(True, which="both", alpha=0.35, linewidth=0.5)
    axes[1].legend()

    crossover = next(
        (int(row["dofs"]) for row in rows if float(row["dem_time"]) < float(row["fem_time"])),
        None,
    )
    if crossover is not None:
        for axis in axes:
            axis.axvline(
                crossover,
                color=COLORS["parity"],
                linestyle="--",
                linewidth=0.9,
                alpha=0.8,
            )

    return fig


def export_figure(fig, output_base: Path) -> None:
    output_base.parent.mkdir(parents=True, exist_ok=True)
    output_base = output_base.with_suffix("")
    for suffix in (".png", ".pdf", ".svg"):
        fig.savefig(output_base.with_suffix(suffix), dpi=400, bbox_inches="tight")
    fig.savefig(output_base.with_suffix(".tiff"), dpi=600, bbox_inches="tight")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot step-20 FEM/DEM timing and relative cost against DOFs."
    )
    parser.add_argument(
        "--csv",
        default=DEFAULT_CSV.name,
        help="Input CSV path; relative paths are resolved from this script's folder.",
    )
    parser.add_argument(
        "--output",
        default=DEFAULT_OUTPUT.name,
        help="Output basename; relative paths are resolved from this script's folder.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    csv_path = resolve_from_script(args.csv)
    output_base = resolve_from_script(args.output)
    rows = load_rows(csv_path)
    fig = make_figure(rows)
    export_figure(fig, output_base)
    plt.close(fig)
    print("Loaded {} rows from {}".format(len(rows), csv_path))
    print("DOF range: {:,} to {:,}".format(int(rows[0]["dofs"]), int(rows[-1]["dofs"])))
    print("Saved figure files with basename: {}".format(output_base.with_suffix("")))


if __name__ == "__main__":
    main()
