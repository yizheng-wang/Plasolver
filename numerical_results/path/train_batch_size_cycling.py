"""Cycling batch-size ablation: train and save timed relative-error logs.

Trains the same cycling setup for one or more batch sizes (default 1,2,4,8).
Each finished batch size writes a self-contained result folder under::

    <output-root>/bs<N>/
        history.json          # per-epoch log (epoch / updates / train time / errors)
        history.csv           # same rows, spreadsheet-friendly
        summary.json          # final metrics / timing / update counts
        run_config.json       # hyper-parameters used for this run
        checkpoint_*.pt

A shared index is updated after every finished size::

    <output-root>/results_index.json

This script only stores data; plot offline from the saved histories.

Example (one GPU, all four sizes sequentially)::

    python train_batch_size_cycling.py \\
        --batch-sizes 1 2 4 8 \\
        --data data/100/distance_cycling_plasticity.h5 \\
        --epochs 50

Example (SLURM array / one size per job)::

    python train_batch_size_cycling.py --batch-size 1
    python train_batch_size_cycling.py --batch-size 2
    python train_batch_size_cycling.py --batch-size 4
    python train_batch_size_cycling.py --batch-size 8
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from data import TrajectoryStore, shuffled_batches
from mechanics import Material
from physics import IncrementalPlasticity
from train import (
    build_model,
    ensure_finite_state_dict,
    ensure_finite_tensor,
    evaluate_step_errors,
    fem_label_batch,
    learning_rate_at_epoch,
    rollout_physics,
    split_train_test_records,
    stepwise_physics_update,
)


FINAL_METRIC_KEYS = (
    "step_displacement_rel_l2_mean",
    "step_von_mises_rel_l2_mean",
    "step_peeq_rel_l2_mean",
    "step_back_stress_mises_rel_l2_mean",
)
HISTORY_FIELD_ORDER = (
    "epoch",
    "batch_size",
    "optimizer_updates_epoch",
    "optimizer_updates",
    "train_time_s",
    "train_time_s_cumulative",
    "train_physics_loss",
    "train_incremental_potential",
    "selection_physics_loss",
    "evaluation_step",
    "step_displacement_rel_l2_mean",
    "step_displacement_rel_l2_std",
    "step_von_mises_rel_l2_mean",
    "step_von_mises_rel_l2_std",
    "step_peeq_rel_l2_mean",
    "step_peeq_rel_l2_std",
    "step_back_stress_mises_rel_l2_mean",
    "step_back_stress_mises_rel_l2_std",
    "grad_norm",
    "lr",
    "train_trajectory_count",
    "test_trajectory_count",
    "test_fraction",
)


def synchronize_device(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def batch_run_dir(output_root: Path, batch_size: int) -> Path:
    return output_root / "bs{}".format(batch_size)


def history_path(output_root: Path, batch_size: int) -> Path:
    return batch_run_dir(output_root, batch_size) / "history.json"


def results_index_path(output_root: Path) -> Path:
    return output_root / "results_index.json"


def jsonable(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    return value


def write_json(path: Path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)


def write_history_csv(path: Path, history):
    if not history:
        return
    fieldnames = []
    for key in HISTORY_FIELD_ORDER:
        if key in history[0] and key not in fieldnames:
            fieldnames.append(key)
    for row in history:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(history)


def build_run_summary(batch_size, history, args, output_dir: Path):
    if not history:
        raise ValueError("Cannot summarize an empty history for bs={}.".format(batch_size))
    last = history[-1]
    best_row = min(
        history,
        key=lambda row: float(
            row.get(
                "selection_physics_loss",
                row.get("step_displacement_rel_l2_mean", np.inf),
            )
        ),
    )
    return {
        "batch_size": batch_size,
        "status": "finished",
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "output_dir": str(output_dir),
        "history_json": str(output_dir / "history.json"),
        "history_csv": str(output_dir / "history.csv"),
        "epochs_completed": int(last["epoch"]),
        "optimizer_updates": int(last.get("optimizer_updates", 0)),
        "train_time_s_cumulative": float(last.get("train_time_s_cumulative", 0.0)),
        "final_metrics": {
            key: float(last[key])
            for key in FINAL_METRIC_KEYS
            if key in last
        },
        "best_selection_physics_loss": float(best_row["selection_physics_loss"]),
        "best_selection_epoch": int(best_row["epoch"]),
        "model": args.model,
        "data": args.data,
        "evaluation_step": args.evaluation_step,
        "seed": args.seed,
    }


def update_results_index(output_root: Path, summary):
    path = results_index_path(output_root)
    if path.exists():
        with open(path, "r", encoding="utf-8") as handle:
            index = json.load(handle)
    else:
        index = {"runs": {}}
    index["updated_at"] = datetime.now(timezone.utc).isoformat()
    index["output_root"] = str(output_root)
    index["runs"][str(summary["batch_size"])] = summary
    write_json(path, index)
    return path


def persist_batch_results(batch_size, history, args, output_dir: Path):
    """Write durable artifacts for one finished batch size."""
    output_dir.mkdir(parents=True, exist_ok=True)
    history_json = output_dir / "history.json"
    history_csv = output_dir / "history.csv"
    summary_json = output_dir / "summary.json"
    run_config_json = output_dir / "run_config.json"

    write_json(history_json, history)
    write_history_csv(history_csv, history)
    write_json(
        run_config_json,
        {key: jsonable(value) for key, value in vars(args).items()},
    )
    summary = build_run_summary(batch_size, history, args, output_dir)
    write_json(summary_json, summary)
    index_path = update_results_index(Path(args.output_root), summary)

    print(
        "[bs={}] saved results -> {} | {} | {} | index={}".format(
            batch_size,
            history_json,
            history_csv,
            summary_json,
            index_path,
        ),
        flush=True,
    )
    return summary


def train_one_batch_size(args, batch_size: int):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(
        "cpu" if args.cpu or not torch.cuda.is_available() else "cuda"
    )
    output_dir = batch_run_dir(Path(args.output_root), batch_size)
    output_dir.mkdir(parents=True, exist_ok=True)

    store = TrajectoryStore(args.data)
    loading_mode = args.loading_mode
    if loading_mode == "auto":
        loading_mode = getattr(store, "loading_mode", "displacement")
    records = store.records
    if not records:
        raise ValueError("Dataset must contain at least one trajectory.")

    split_seed = args.seed if args.split_seed is None else args.split_seed
    train_records, test_records = split_train_test_records(
        records,
        args.test_fraction,
        split_seed,
    )
    material = Material(**{key: float(value) for key, value in store.material.items()})
    physics = IncrementalPlasticity(
        store.mesh, material, args.length, args.height
    ).to(device)
    model = build_model(args).to(device)

    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(
        "[bs={}] params total={:,} trainable={:,} device={}".format(
            batch_size,
            total,
            trainable,
            device,
        ),
        flush=True,
    )

    resume_checkpoint = None
    start_epoch = 1
    history = []
    best_selection = np.inf
    cumulative_updates = 0
    cumulative_train_time_s = 0.0

    resume_path = args.resume
    if not resume_path:
        latest = output_dir / "checkpoint_latest.pt"
        if latest.exists() and args.auto_resume:
            resume_path = str(latest)

    if resume_path:
        resume_checkpoint = torch.load(
            resume_path,
            map_location=device,
            weights_only=False,
        )
        ensure_finite_state_dict(resume_checkpoint["model_state"], resume_path)
        model.load_state_dict(resume_checkpoint["model_state"])
        start_epoch = int(resume_checkpoint["epoch"]) + 1
        checkpoint_loss = resume_checkpoint.get("selection_physics_loss")
        if checkpoint_loss is not None:
            best_selection = float(checkpoint_loss)
        path = history_path(Path(args.output_root), batch_size)
        if path.exists():
            with open(path, "r", encoding="utf-8") as handle:
                history = json.load(handle)
            if history:
                last = history[-1]
                cumulative_updates = int(last.get("optimizer_updates", 0))
                cumulative_train_time_s = float(last.get("train_time_s_cumulative", 0.0))
                previous = [
                    row.get("selection_physics_loss", row.get("train_physics_loss"))
                    for row in history
                    if row.get("selection_physics_loss", row.get("train_physics_loss"))
                    is not None
                ]
                if previous:
                    best_selection = min(best_selection, min(previous))
        print(
            "[bs={}] resuming {} from epoch {}".format(
                batch_size,
                resume_path,
                start_epoch,
            ),
            flush=True,
        )

    if start_epoch > args.epochs:
        print(
            "[bs={}] already finished (start_epoch={}, epochs={})".format(
                batch_size,
                start_epoch,
                args.epochs,
            ),
            flush=True,
        )
        if history:
            persist_batch_results(batch_size, history, args, output_dir)
        return history

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    if (
        resume_checkpoint
        and not args.reset_optimizer
        and "optimizer_state" in resume_checkpoint
    ):
        optimizer.load_state_dict(resume_checkpoint["optimizer_state"])

    amp_enabled = device.type == "cuda" and not args.no_amp
    if amp_enabled and getattr(model, "model_kind", "transolver") == "fno":
        amp_enabled = False
        print("[bs={}] disabling AMP for FNO".format(batch_size), flush=True)

    rng = np.random.default_rng(args.seed)
    print(
        "[bs={}] train={}/{} test={} mode={} eval_step={}".format(
            batch_size,
            len(train_records),
            len(records),
            len(test_records),
            args.training_mode
            + ("+teacher_forcing" if args.teacher_forcing else ""),
            args.evaluation_step,
        ),
        flush=True,
    )

    for epoch in range(start_epoch, args.epochs + 1):
        current_lr = learning_rate_at_epoch(
            args.lr,
            args.min_lr,
            epoch,
            args.epochs,
        )
        for parameter_group in optimizer.param_groups:
            parameter_group["lr"] = current_lr

        model.train()
        train_objectives = []
        train_potentials = []
        epoch_updates = 0

        # ---- timed training only (exclude evaluation below) ----
        synchronize_device(device)
        train_t0 = time.perf_counter()

        for batch_index, records_batch in enumerate(
            shuffled_batches(train_records, batch_size, rng),
            start=1,
        ):
            if args.max_train_batches and batch_index > args.max_train_batches:
                break
            batch = store.physics_batch(records_batch, device)
            fem_labels = None
            if args.training_mode == "data":
                fem_labels = fem_label_batch(
                    store,
                    records_batch,
                    device,
                    include_state=args.teacher_forcing,
                )

            if args.optimizer_mode == "stepwise":
                schedule_length = int(batch["schedule"].shape[1])
                values = stepwise_physics_update(
                    model,
                    physics,
                    batch,
                    optimizer,
                    amp_enabled,
                    args.displacement_mode,
                    args.boundary_ansatz,
                    args.objective,
                    loading_mode,
                    args.inner_steps,
                    args.grad_clip,
                    args.training_mode,
                    fem_labels,
                    args.teacher_forcing,
                    args.teacher_noise,
                )
                epoch_updates += max(schedule_length - 1, 0) * args.inner_steps
                grad_norm = values["grad_norm"]
            else:
                optimizer.zero_grad(set_to_none=True)
                values = rollout_physics(
                    model,
                    physics,
                    batch,
                    True,
                    amp_enabled,
                    args.displacement_mode,
                    args.boundary_ansatz,
                    args.objective,
                    loading_mode,
                    args.training_mode,
                    fem_labels,
                    args.teacher_forcing,
                    args.teacher_noise,
                )
                grad_norm = float(
                    torch.nn.utils.clip_grad_norm_(
                        model.parameters(),
                        args.grad_clip,
                    )
                )
                ensure_finite_tensor(
                    "gradient norm",
                    torch.as_tensor(grad_norm),
                    "batch {}".format(batch_index),
                )
                optimizer.step()
                epoch_updates += 1

            train_objectives.append(values["objective"])
            train_potentials.append(values["potential"])

        synchronize_device(device)
        epoch_train_time_s = time.perf_counter() - train_t0
        cumulative_train_time_s += epoch_train_time_s
        cumulative_updates += epoch_updates
        # ---- end timed training; evaluation below is not timed ----

        train_objective = float(np.mean(train_objectives))
        train_potential = float(np.mean(train_potentials))
        field_errors = evaluate_step_errors(
            model,
            physics,
            store,
            test_records,
            batch_size,
            device,
            args.evaluation_step,
            amp_enabled,
            args.displacement_mode,
            args.boundary_ansatz,
            loading_mode,
        )
        if args.training_mode == "data":
            selection_metric = field_errors["step_displacement_rel_l2_mean"]
        else:
            selection_metric = train_objective

        row = {
            "epoch": epoch,
            "batch_size": batch_size,
            "optimizer_updates_epoch": epoch_updates,
            "optimizer_updates": cumulative_updates,
            "train_time_s": epoch_train_time_s,
            "train_time_s_cumulative": cumulative_train_time_s,
            "train_physics_loss": train_objective,
            "train_incremental_potential": train_potential,
            "selection_physics_loss": selection_metric,
            **field_errors,
            "grad_norm": grad_norm,
            "lr": current_lr,
            "train_trajectory_count": len(train_records),
            "test_trajectory_count": len(test_records),
            "test_fraction": args.test_fraction,
        }
        history.append(row)

        checkpoint = {
            "model_state": model.state_dict(),
            "model_config": {
                "architecture": args.model,
                "source": (
                    "model/Fno_Mesh.py"
                    if args.model == "fno"
                    else "model/Transolver_Irregular_Mesh.py"
                ),
                "feature_dim": 24 if args.model == "fno" else 23,
                "hidden_dim": int(getattr(model.net, "n_hidden", args.hidden_dim)),
                "layers": args.layers,
                "heads": args.heads,
                "slice_num": args.slice_num,
                "modes1": args.modes1,
                "modes2": args.modes2,
                "mlp_ratio": args.mlp_ratio,
                "dropout": args.dropout,
                "zero_output": args.zero_output,
            },
            "epoch": epoch,
            "batch_size": batch_size,
            "optimizer_updates": cumulative_updates,
            "train_time_s_cumulative": cumulative_train_time_s,
            "selection_physics_loss": selection_metric,
            "field_errors": field_errors,
            "material": material.__dict__,
            "length": args.length,
            "height": args.height,
            "optimizer_state": optimizer.state_dict(),
            "training_mode": args.training_mode,
            "teacher_forcing": args.teacher_forcing,
            "teacher_noise": args.teacher_noise,
            "physics_objective": args.objective,
            "loading_mode": loading_mode,
            "displacement_mode": args.displacement_mode,
            "boundary_ansatz": args.boundary_ansatz,
            "optimizer_mode": args.optimizer_mode,
            "inner_steps": args.inner_steps,
            "evaluation_step": args.evaluation_step,
            "test_fraction": args.test_fraction,
            "split_seed": split_seed,
            "train_trajectory_ids": [
                record.trajectory_id for record in train_records
            ],
            "test_trajectory_ids": [
                record.trajectory_id for record in test_records
            ],
        }
        torch.save(checkpoint, output_dir / "checkpoint_latest.pt")
        if args.checkpoint_every and epoch % args.checkpoint_every == 0:
            torch.save(
                checkpoint,
                output_dir / "checkpoint_epoch_{:04d}.pt".format(epoch),
            )
        if selection_metric < best_selection:
            best_selection = selection_metric
            torch.save(checkpoint, output_dir / "checkpoint_best.pt")

        with open(output_dir / "history.json", "w", encoding="utf-8") as handle:
            json.dump(history, handle, indent=2)

        print(
            "[bs={}] epoch {:04d}: updates={}, train_s={:.2f} (cum={:.1f}s), "
            "obj={:.3e}, disp={:.3e}, peeq={:.3e}, mises={:.3e}, back={:.3e}".format(
                batch_size,
                epoch,
                cumulative_updates,
                epoch_train_time_s,
                cumulative_train_time_s,
                train_objective,
                field_errors["step_displacement_rel_l2_mean"],
                field_errors["step_peeq_rel_l2_mean"],
                field_errors["step_von_mises_rel_l2_mean"],
                field_errors["step_back_stress_mises_rel_l2_mean"],
            ),
            flush=True,
        )

    print(
        "[bs={}] done. best_selection={:.6e}, updates={}, train_time={:.1f}s".format(
            batch_size,
            best_selection,
            cumulative_updates,
            cumulative_train_time_s,
        ),
        flush=True,
    )
    persist_batch_results(batch_size, history, args, output_dir)
    return history


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Cycling batch-size ablation: train with timed GPU updates and "
            "save relative-error histories (no plotting)."
        )
    )
    parser.add_argument("--resolutions", type=int, default=100)
    parser.add_argument(
        "--data",
        default=None,
        help="Defaults to data/<resolutions>/distance_cycling_plasticity.h5",
    )
    parser.add_argument(
        "--output-root",
        default=None,
        help=(
            "Root directory for bs*/ result folders. "
            "Defaults under runs/<model>_pino_material_nodes/<res>/."
        ),
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Train a single batch size. Ignored if --batch-sizes is set.",
    )
    parser.add_argument(
        "--batch-sizes",
        type=int,
        nargs="+",
        default=None,
        help="Train multiple batch sizes in one process. "
        "If neither this nor --batch-size is set, defaults to 1 2 4 8.",
    )
    parser.add_argument("--auto-resume", action="store_true", default=True)
    parser.add_argument("--no-auto-resume", dest="auto_resume", action="store_false")
    parser.add_argument("--resume", default="")
    parser.add_argument("--reset-optimizer", action="store_true")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--checkpoint-every", type=int, default=4)
    parser.add_argument("--test-fraction", type=float, default=0.10)
    parser.add_argument("--split-seed", type=int, default=None)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--min-lr", type=float, default=1e-6)
    parser.add_argument("--weight-decay", type=float, default=1e-6)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--model", choices=("fno", "transolver"), default="transolver")
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--layers", type=int, default=6)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--slice-num", type=int, default=64)
    parser.add_argument("--modes1", type=int, default=8)
    parser.add_argument("--modes2", type=int, default=8)
    parser.add_argument("--mlp-ratio", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument(
        "--displacement-mode",
        choices=("total", "incremental"),
        default="total",
    )
    parser.add_argument(
        "--loading-mode",
        choices=("auto", "force", "displacement"),
        default="auto",
    )
    parser.add_argument(
        "--boundary-ansatz",
        choices=("direct", "distance", "tapered"),
        default="distance",
    )
    parser.add_argument(
        "--objective",
        choices=("normalized_potential", "potential"),
        default="normalized_potential",
    )
    parser.add_argument(
        "--training-mode",
        choices=("physics", "data"),
        default="physics",
    )
    parser.add_argument(
        "--teacher-forcing",
        type=lambda value: str(value).lower() in ("1", "true", "yes", "on"),
        nargs="?",
        const=True,
        default=False,
    )
    parser.add_argument("--teacher-noise", type=float, default=0.02)
    parser.add_argument(
        "--optimizer-mode",
        choices=("trajectory", "stepwise"),
        default="trajectory",
    )
    parser.add_argument("--inner-steps", type=int, default=1)
    parser.add_argument("--evaluation-step", type=int, default=20)
    parser.set_defaults(zero_output=False)
    parser.add_argument("--no-zero-output", dest="zero_output", action="store_false")
    parser.add_argument("--max-train-batches", type=int, default=0)
    parser.add_argument("--length", type=float, default=4.0)
    parser.add_argument("--height", type=float, default=4.0)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--no-amp", default=True, action="store_true")
    args = parser.parse_args()

    if args.data is None:
        args.data = str(
            Path("data")
            / str(args.resolutions)
            / "displacement_cycling_plasticity.h5"
        )

    if args.batch_sizes is not None:
        batch_sizes = list(args.batch_sizes)
    elif args.batch_size is not None:
        batch_sizes = [args.batch_size]
    else:
        batch_sizes = [1, 2, 4, 8]
    if any(size < 1 for size in batch_sizes):
        raise ValueError("Batch sizes must be >= 1.")
    args.batch_sizes = batch_sizes

    if args.output_root is None:
        mode_tag = "pino" if args.training_mode == "physics" else "data"
        if args.teacher_forcing:
            mode_tag += "_tf"
        args.output_root = str(
            Path("runs")
            / "{}_{}_material_nodes".format(args.model, mode_tag)
            / str(args.resolutions)
            / "batch_ablation_cycling"
        )
    return args


def main():
    args = parse_args()
    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    write_json(
        output_root / "experiment_config.json",
        {key: jsonable(value) for key, value in vars(args).items()},
    )
    print(
        "batch-size ablation: sizes={} -> {}".format(
            args.batch_sizes,
            output_root,
        ),
        flush=True,
    )
    for batch_size in args.batch_sizes:
        run_args = deepcopy(args)
        run_args.batch_size = batch_size
        train_one_batch_size(run_args, batch_size)

    print(
        "all requested batch sizes finished; results under {}".format(output_root),
        flush=True,
    )


if __name__ == "__main__":
    main()
