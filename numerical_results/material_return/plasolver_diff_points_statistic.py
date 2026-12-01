"""Aggregate Plasolver cross-point statistics over many trajectories.

Mirrors ``PFEM_diff_points_statistic.py``: sweep sampling ratios on multiple
geometries/trajectories and report mean ± std relative L2 error vs ratio.

Default: if results already exist under ``--output-dir``, only replot.
Use ``--recompute`` to run the full token-subsampling sweep again.
"""

from __future__ import annotations

import argparse
import csv
import os
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from plasolver_diff_points import DEFAULT_RATIOS


def select_records(store, max_records, distinct_geometry):
    records = []
    seen = set()
    for record in store.records:
        if distinct_geometry and record.geometry_id in seen:
            continue
        records.append(record)
        seen.add(record.geometry_id)
        if max_records > 0 and len(records) >= max_records:
            break
    if not records:
        raise ValueError("No trajectories selected from dataset.")
    return records


def summarize_by_ratio(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[float(row["sampling_ratio"])].append(row)

    summary = []
    for ratio in sorted(grouped):
        block = grouped[ratio]
        metrics = ("rel_l2_u", "rel_l2_v", "rel_l2_mag", "rel_l2_vec")
        item = {
            "sampling_ratio": ratio,
            "num_samples": len(block),
            "avg_points": float(np.mean([float(row["num_points"]) for row in block])),
        }
        for metric in metrics:
            values = np.asarray(
                [float(row[metric]) for row in block], dtype=np.float64
            )
            item["{}_mean".format(metric)] = float(values.mean())
            item["{}_std".format(metric)] = (
                float(values.std(ddof=1)) if values.size > 1 else 0.0
            )
            item["{}_median".format(metric)] = float(np.median(values))
            item["{}_min".format(metric)] = float(values.min())
            item["{}_max".format(metric)] = float(values.max())
        summary.append(item)
    return summary


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def read_csv_rows(path):
    path = Path(path)
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def load_summary(output_dir):
    """Load summary from CSV; rebuild from all_sample_errors.csv if needed."""
    output_dir = Path(output_dir)
    summary_path = output_dir / "error_statistics_summary.csv"
    detail_path = output_dir / "all_sample_errors.csv"

    if summary_path.is_file():
        rows = read_csv_rows(summary_path)
        summary = []
        for row in rows:
            item = {
                "sampling_ratio": float(row["sampling_ratio"]),
                "num_samples": int(float(row.get("num_samples", 0))),
                "avg_points": float(row.get("avg_points", 0.0)),
            }
            for key, value in row.items():
                if key in item:
                    continue
                try:
                    item[key] = float(value)
                except (TypeError, ValueError):
                    item[key] = value
            summary.append(item)
        return summary

    if detail_path.is_file():
        detail_rows = read_csv_rows(detail_path)
        summary = summarize_by_ratio(detail_rows)
        write_csv(summary_path, summary)
        return summary

    raise FileNotFoundError(
        "No results found under {}. Expected {} or {}.".format(
            output_dir,
            summary_path.name,
            detail_path.name,
        )
    )


def write_summary_report(report_path, summary, meta=None):
    meta = meta or {}
    with open(report_path, "w", encoding="utf-8") as handle:
        handle.write("ERROR STATISTICS REPORT - DISPLACEMENT ONLY\n")
        handle.write("=" * 72 + "\n")
        for key in ("data", "checkpoint", "step", "trajectories"):
            if key in meta and meta[key] is not None:
                handle.write("{}: {}\n".format(key, meta[key]))
        handle.write("metric: rel_l2_vec (vector displacement)\n\n")
        handle.write("ratio | avg_pts | rel_l2_vec(u) mean±std\n")
        handle.write("-" * 72 + "\n")
        for row in summary:
            handle.write(
                "{:5.0%} | {:7.1f} | {:.3e}±{:.3e}\n".format(
                    row["sampling_ratio"],
                    row.get("avg_points", 0.0),
                    row["rel_l2_vec_mean"],
                    row["rel_l2_vec_std"],
                )
            )


def plot_error_statistics(summary, output_dir, dpi=150):
    """Plot vector displacement relative L2 mean ± std (PFEM plot_mean_std style)."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    sampling_ratios = [row["sampling_ratio"] for row in summary]
    by_ratio = {row["sampling_ratio"]: row for row in summary}

    means = np.asarray(
        [by_ratio[ratio]["rel_l2_vec_mean"] for ratio in sampling_ratios],
        dtype=np.float64,
    )
    stds = np.asarray(
        [by_ratio[ratio]["rel_l2_vec_std"] for ratio in sampling_ratios],
        dtype=np.float64,
    )
    x_percent = np.asarray(sampling_ratios, dtype=np.float64) * 100.0

    with plt.rc_context(plt.rcParamsDefault):
        # Same helper style as PFEM_diff_points_statistic.plot_mean_std.
        plt.figure(figsize=(6, 4))
        plt.plot(x_percent, means, "-o", lw=2, ms=5, label="Mean")
        plt.fill_between(
            x_percent,
            means - stds,
            means + stds,
            alpha=0.25,
            label=r"$\pm 1$ Std",
        )
        plt.xlabel("Sampling ratio (%)", fontsize=12)
        plt.ylabel(r"Relative $L_2$ error", fontsize=12)
        plt.title(
            r"Relative $L_2$ Error of $u$ vs Sampling Ratio",
            fontsize=13,
        )
        plt.grid(True, linestyle="--", alpha=0.4)
        plt.legend(frameon=False)
        plt.tight_layout()
        for name in (
            "combined_error_statistics.png",
            "error_statistics_all_samples.png",
        ):
            plt.savefig(
                os.path.join(output_dir, name),
                dpi=dpi,
                bbox_inches="tight",
            )
        plt.close()

    print("Error statistics plots saved to {}".format(output_dir))


def plot_from_existing(args):
    output_dir = Path(args.output_dir)
    summary = load_summary(output_dir)
    plot_error_statistics(summary, output_dir, dpi=args.dpi)
    write_summary_report(
        output_dir / "summary_report.txt",
        summary,
        meta={
            "trajectories": summary[0].get("num_samples") if summary else None,
        },
    )
    print(
        "Loaded {} ratios from {} and replotted.".format(
            len(summary), output_dir
        )
    )


def run_statistics(args):
    import torch

    from data import TrajectoryStore
    from plasolver_diff_points import (
        displacement_errors,
        load_bundle,
        predict_with_token_ratio,
    )

    device = torch.device(
        "cpu" if args.cpu or not torch.cuda.is_available() else "cuda"
    )
    store = TrajectoryStore(args.data)
    records = select_records(
        store,
        max_records=args.max_records,
        distinct_geometry=not args.allow_duplicate_geometry,
    )
    bundle = load_bundle(args.checkpoint, store, device)
    ratios = list(args.ratios) if args.ratios else list(DEFAULT_RATIOS)
    step = (
        args.step
        if args.step is not None
        else bundle["evaluation_step"]
    )
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("records:", len(records))
    print("ratios:", ratios)
    print("step:", step)
    print("device:", device)

    detail_rows = []
    for record_index, record in enumerate(records, start=1):
        batch = store.physics_batch([record], device)
        fem = store.fem_fields(record)
        schedule_len = len(
            fem.get("load_schedule", fem.get("displacement_schedule"))
        )
        if step <= 0 or step >= schedule_len:
            print(
                "skip {}: invalid step {} / {}".format(
                    record.trajectory_id, step, schedule_len
                ),
                flush=True,
            )
            continue
        for ratio_index, ratio in enumerate(ratios):
            prediction = predict_with_token_ratio(
                bundle["model"],
                bundle["physics"],
                batch,
                ratio,
                seed=args.seed + 1000 * record_index + ratio_index,
                displacement_mode=bundle["displacement_mode"],
                boundary_ansatz=bundle["boundary_ansatz"],
                loading_mode=bundle["loading_mode"],
            )
            metrics = displacement_errors(
                prediction["displacement"][step],
                fem["displacement"][step],
                prediction["kept_node_indices"],
            )
            detail_rows.append(
                {
                    "trajectory_id": record.trajectory_id,
                    "geometry_id": record.geometry_id,
                    "sampling_ratio": ratio,
                    "num_points": prediction["num_points"],
                    "step": step,
                    "rel_l2_u": metrics["rel_l2_u"],
                    "rel_l2_v": metrics["rel_l2_v"],
                    "rel_l2_mag": metrics["rel_l2_mag"],
                    "rel_l2_vec": metrics["rel_l2_vec"],
                }
            )
            print(
                "[{}/{}] {} ratio={:.0%} vec={:.3e}".format(
                    record_index,
                    len(records),
                    record.geometry_id,
                    ratio,
                    metrics["rel_l2_vec"],
                ),
                flush=True,
            )

    if not detail_rows:
        raise RuntimeError("No statistics rows were produced.")

    summary = summarize_by_ratio(detail_rows)
    write_csv(output_dir / "all_sample_errors.csv", detail_rows)
    write_csv(output_dir / "error_statistics_summary.csv", summary)
    plot_error_statistics(summary, output_dir, dpi=args.dpi)
    write_summary_report(
        output_dir / "summary_report.txt",
        summary,
        meta={
            "data": args.data,
            "checkpoint": args.checkpoint,
            "step": step,
            "trajectories": len(records),
        },
    )
    print("Saved {}".format(output_dir / "summary_report.txt"))
    print("Results under {}".format(output_dir))


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Plasolver cross-point statistics over many trajectories "
            "(token subsampling ratios). By default, replot from existing CSV."
        )
    )
    parser.add_argument(
        "--data",
        default=str(Path("data") / "100" / "displacement_cycling_plasticity.h5"),
    )
    parser.add_argument(
        "--checkpoint",
        default=str(
            Path("runs")
            / "transolver_pino_material_nodes"
            / "100"
            / "displacement_cycling_plasticity"
            / "checkpoint_latest.pt"
        ),
    )
    parser.add_argument(
        "--output-dir",
        default=str(
            Path("figures")
            / "plasolver_diff_points"
            / "statistics"
        ),
    )
    parser.add_argument(
        "--max-records",
        type=int,
        default=0,
        help="Number of trajectories/geometries. 0 uses all selected records.",
    )
    parser.add_argument(
        "--allow-duplicate-geometry",
        action="store_true",
        help="Allow multiple paths for the same geometry_id.",
    )
    parser.add_argument("--step", type=int, default=None)
    parser.add_argument(
        "--ratios",
        nargs="+",
        type=float,
        default=None,
        help="Sampling ratios. Default: 0.01 0.02 ... 1.00 (1%% steps).",
    )
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--dpi", type=int, default=150)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument(
        "--recompute",
        action="store_true",
        help="Re-run the full sampling sweep instead of plotting existing CSV.",
    )
    parser.add_argument(
        "--plot-only",
        action="store_true",
        help="Only plot from existing CSV (default when results already exist).",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    output_dir = Path(args.output_dir)
    has_results = (output_dir / "error_statistics_summary.csv").is_file() or (
        output_dir / "all_sample_errors.csv"
    ).is_file()

    if args.recompute:
        run_statistics(args)
        return

    if args.plot_only or has_results:
        if not has_results:
            raise FileNotFoundError(
                "No CSV results under {}. Run with --recompute first.".format(
                    output_dir
                )
            )
        plot_from_existing(args)
        return

    run_statistics(args)


if __name__ == "__main__":
    main()
