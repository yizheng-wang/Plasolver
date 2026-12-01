"""Physics-only Plasolver training on one precomputed FEM trajectory.

The FEM HDF5 file supplies geometry masks and the load schedule. The training
loss is the incremental plastic potential; FEM fields are never used as
supervised labels. They are only read after each epoch to log relative errors
on the selected trajectory.

Default dataset: data/10/fem_test_seed9026_10.h5 (10 cycling cases at nx=10).
Select the case with --data-index (1-based): 1 = geometry_0000, ..., 10 =
geometry_0009.
"""

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import torch

if __package__:
    from .data import TrajectoryStore, shuffled_batches
    from .mechanics import Material
    from .physics import IncrementalPlasticity
    from .train import (
        build_model,
        ensure_finite_state_dict,
        ensure_finite_tensor,
        evaluate_step_errors,
        learning_rate_at_epoch,
        rollout_physics,
        stepwise_physics_update,
        unavailable_field_errors,
    )
else:
    from data import TrajectoryStore, shuffled_batches
    from mechanics import Material
    from physics import IncrementalPlasticity
    from train import (
        build_model,
        ensure_finite_state_dict,
        ensure_finite_tensor,
        evaluate_step_errors,
        learning_rate_at_epoch,
        rollout_physics,
        stepwise_physics_update,
        unavailable_field_errors,
    )


def list_fem_records(store):
    rows = []
    for index, record in enumerate(store.records, start=1):
        rows.append(
            {
                "data_index": index,
                "trajectory_id": record.trajectory_id,
                "geometry_id": record.geometry_id,
                "path_type": record.path_type,
                "loading_mode": record.loading_mode,
            }
        )
    return rows


def select_fem_record(store, data_index):
    records = list(store.records)
    if not records:
        raise ValueError("Dataset must contain at least one trajectory.")
    if data_index < 1 or data_index > len(records):
        listing = "\n".join(
            "  {:2d}  {}".format(index, record.trajectory_id)
            for index, record in enumerate(records, start=1)
        )
        raise ValueError(
            "--data-index {} is outside [1, {}]. Available FEM trajectories:\n"
            "{}".format(data_index, len(records), listing)
        )
    return records[data_index - 1]


def dump_run_config(args, store, record, device, loading_mode):
    config = {
        **{key: (str(value) if isinstance(value, Path) else value) for key, value in vars(args).items()},
        "device": str(device),
        "n_fem_trajectories": len(store.records),
        "selected_trajectory_id": record.trajectory_id,
        "selected_geometry_id": record.geometry_id,
        "resolved_loading_mode": loading_mode,
        "training_mode": "physics",
        "fem_labels_used_for_training": False,
    }
    with open(Path(args.output_dir) / "run_config.json", "w") as handle:
        json.dump(config, handle, indent=2)


def train(args):
    if args.inner_steps < 1:
        raise ValueError("--inner-steps must be at least 1.")
    if args.evaluation_step < 1:
        raise ValueError("--evaluation-step must be at least 1.")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(
        "cpu" if args.cpu or not torch.cuda.is_available() else "cuda"
    )
    store = TrajectoryStore(args.data)
    listing = list_fem_records(store)
    if args.list_data:
        print("FEM trajectories in {}:".format(args.data), flush=True)
        for row in listing:
            print(
                "  {data_index:2d}  {trajectory_id}".format(**row),
                flush=True,
            )
        return

    record = select_fem_record(store, args.data_index)
    train_records = [record]
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    loading_mode = args.loading_mode
    if loading_mode == "auto":
        loading_mode = getattr(store, "loading_mode", "displacement")
    dump_run_config(args, store, record, device, loading_mode)

    material = Material(**{key: float(value) for key, value in store.material.items()})
    physics = IncrementalPlasticity(
        store.mesh, material, args.length, args.height, args.depth
    ).to(device)
    model = build_model(args).to(device)
    resume_checkpoint = None
    start_epoch = 1
    history = []
    best_physics_loss = np.inf
    if args.resume:
        resume_checkpoint = torch.load(
            args.resume,
            map_location=device,
            weights_only=False,
        )
        ensure_finite_state_dict(resume_checkpoint["model_state"], args.resume)
        model.load_state_dict(resume_checkpoint["model_state"])
        start_epoch = int(resume_checkpoint["epoch"]) + 1
        checkpoint_loss = resume_checkpoint.get(
            "selection_physics_loss",
            resume_checkpoint.get("validation_physics_loss"),
        )
        if checkpoint_loss is not None:
            best_physics_loss = float(checkpoint_loss)
        history_path = output_dir / "history.json"
        if history_path.exists():
            with open(history_path) as handle:
                history = json.load(handle)
            previous = []
            for row in history:
                value = row.get(
                    "selection_physics_loss",
                    row.get("train_physics_loss"),
                )
                if value is not None:
                    previous.append(value)
            if previous:
                best_physics_loss = min(best_physics_loss, min(previous))
        print(
            "resuming {} from epoch {}".format(args.resume, start_epoch),
            flush=True,
        )
    if start_epoch > args.epochs:
        raise ValueError(
            "Resume checkpoint is already at or beyond the requested epochs."
        )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    if (
        resume_checkpoint
        and not args.reset_optimizer
        and "optimizer_state" in resume_checkpoint
    ):
        optimizer.load_state_dict(resume_checkpoint["optimizer_state"])
    amp_enabled = device.type == "cuda" and not args.no_amp
    rng = np.random.default_rng(args.seed)

    print("FEM trajectories in {}:".format(args.data), flush=True)
    for row in listing:
        marker = " *" if row["data_index"] == args.data_index else "  "
        print(
            "{}{:2d}  {}".format(marker, row["data_index"], row["trajectory_id"]),
            flush=True,
        )
    print(
        "training physics-only on FEM case {}/{} ({}) on {} with {}/{}, "
        "optimizer={}x{}".format(
            args.data_index,
            len(store.records),
            record.trajectory_id,
            device,
            args.displacement_mode,
            args.boundary_ansatz,
            args.optimizer_mode,
            args.inner_steps,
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
        for batch_index, records_batch in enumerate(
            shuffled_batches(train_records, args.batch_size, rng),
            start=1,
        ):
            if args.max_train_batches and batch_index > args.max_train_batches:
                break
            batch = store.physics_batch(records_batch, device)
            if args.optimizer_mode == "stepwise":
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
                    "physics",
                )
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
                    "physics",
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
            train_objectives.append(values["objective"])
            train_potentials.append(values["potential"])
        train_objective = float(np.mean(train_objectives))
        train_potential = float(np.mean(train_potentials))
        if store.has_fem_labels:
            field_errors = evaluate_step_errors(
                model,
                physics,
                store,
                train_records,
                args.batch_size,
                device,
                args.evaluation_step,
                amp_enabled,
                args.displacement_mode,
                args.boundary_ansatz,
                loading_mode,
            )
        else:
            field_errors = unavailable_field_errors(args.evaluation_step)
        row = {
            "epoch": epoch,
            "data_index": args.data_index,
            "trajectory_id": record.trajectory_id,
            "train_physics_loss": train_objective,
            "train_incremental_potential": train_potential,
            "selection_physics_loss": train_objective,
            **field_errors,
            "grad_norm": grad_norm,
            "lr": current_lr,
            "train_trajectory_count": 1,
        }
        history.append(row)
        checkpoint = {
            "model_state": model.state_dict(),
            "model_config": {
                "architecture": args.model,
                "source": "model/Transolver_Irregular_Mesh.py",
                "feature_dim": 32,
                "space_dim": 3,
                "output_dim": 3,
                "hidden_dim": args.hidden_dim,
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
            "validation_physics_loss": None,
            "selection_physics_loss": train_objective,
            "field_errors": field_errors,
            "material": material.__dict__,
            "length": args.length,
            "height": args.height,
            "depth": args.depth,
            "nodes_per_element": int(physics.connectivity.shape[1]),
            "gauss_points_per_element": int(physics.gauss_b.shape[1]),
            "optimizer_state": optimizer.state_dict(),
            "training_mode": "physics",
            "teacher_forcing": False,
            "teacher_noise": 0.0,
            "training_labels_used": False,
            "physics_objective": args.objective,
            "loading_mode": loading_mode,
            "displacement_mode": args.displacement_mode,
            "boundary_ansatz": args.boundary_ansatz,
            "optimizer_mode": args.optimizer_mode,
            "inner_steps": args.inner_steps,
            "evaluation_step": args.evaluation_step,
            "data_index": args.data_index,
            "train_trajectory_ids": [record.trajectory_id],
            "test_trajectory_ids": [record.trajectory_id],
        }
        torch.save(checkpoint, output_dir / "checkpoint_latest.pt")
        if args.checkpoint_every and epoch % args.checkpoint_every == 0:
            torch.save(
                checkpoint,
                output_dir / "checkpoint_epoch_{:04d}.pt".format(epoch),
            )
        if train_objective < best_physics_loss:
            best_physics_loss = train_objective
            torch.save(checkpoint, output_dir / "checkpoint_best.pt")
        with open(output_dir / "history.json", "w") as handle:
            json.dump(history, handle, indent=2)
        if store.has_fem_labels:
            message = (
                "epoch {:04d}: train_objective={:.6e}, "
                "train_potential={:.6e}, step={}, disp={:.3e}+/-{:.3e}, "
                "peeq={:.3e}+/-{:.3e}, mises={:.3e}+/-{:.3e}, "
                "back={:.3e}+/-{:.3e}, grad={:.3e}, lr={:.3e}"
            ).format(
                epoch,
                train_objective,
                train_potential,
                field_errors["evaluation_step"],
                field_errors["step_displacement_rel_l2_mean"],
                field_errors["step_displacement_rel_l2_std"],
                field_errors["step_peeq_rel_l2_mean"],
                field_errors["step_peeq_rel_l2_std"],
                field_errors["step_von_mises_rel_l2_mean"],
                field_errors["step_von_mises_rel_l2_std"],
                field_errors["step_back_stress_mises_rel_l2_mean"],
                field_errors["step_back_stress_mises_rel_l2_std"],
                grad_norm,
                current_lr,
            )
        else:
            message = (
                "epoch {:04d}: physics_objective={:.6e}, "
                "incremental_potential={:.6e}, grad={:.3e}, lr={:.3e}"
            ).format(
                epoch,
                train_objective,
                train_potential,
                grad_norm,
                current_lr,
            )
        print(message, flush=True)
    print("Best physics loss: {:.6e}".format(best_physics_loss))


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Train Plasolver with a pure physics loss on one precomputed FEM "
            "trajectory (default: 10-resolution, 10 cycling cases)."
        )
    )
    parser.add_argument(
        "--resolutions",
        type=int,
        default=10,
        help="Background-grid resolution used in the default FEM dataset path.",
    )
    parser.add_argument(
        "--data",
        default=None,
        help="Defaults to data/<resolutions>/fem_test_seed9026_10.h5.",
    )
    parser.add_argument(
        "--data-index",
        type=int,
        default=3,
        help=(
            "1-based index of the FEM trajectory used for physics training. "
            "The default 10-resolution file has 10 samples: 1 = geometry_0000, "
            "10 = geometry_0009."
        ),
    )
    parser.add_argument(
        "--list-data",
        action="store_true",
        help="Print the FEM trajectories in --data and exit.",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Defaults to runs/.../<data-stem>/index_<data-index>.",
    )
    parser.add_argument("--resume", default="")
    parser.add_argument("--reset-optimizer", action="store_true")
    parser.add_argument("--epochs", type=int, default=20000)
    parser.add_argument("--checkpoint-every", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--min-lr", type=float, default=1e-6)
    parser.add_argument("--weight-decay", type=float, default=1e-6)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument(
        "--model",
        choices=("transolver",),
        default="transolver",
        help="3D Plasolver uses the irregular-mesh Transolver backbone.",
    )
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--layers", type=int, default=6)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--slice-num", type=int, default=64)
    parser.add_argument("--modes1", type=int, default=16)
    parser.add_argument("--modes2", type=int, default=16)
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
        help="Defaults to the loading mode stored in the dataset.",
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
        "--optimizer-mode",
        choices=("trajectory", "stepwise"),
        default="trajectory",
    )
    parser.add_argument("--inner-steps", type=int, default=1)
    parser.add_argument(
        "--evaluation-step",
        type=int,
        default=20,
        help="FEM-label evaluation step used for relative-error logging only.",
    )
    parser.set_defaults(zero_output=False)
    parser.add_argument(
        "--no-zero-output",
        dest="zero_output",
        action="store_false",
    )
    parser.add_argument("--max-train-batches", type=int, default=0)
    parser.add_argument("--length", type=float, default=4.0)
    parser.add_argument("--height", type=float, default=4.0)
    parser.add_argument("--depth", type=float, default=4.0)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--no-amp", default=True, action="store_true")
    args = parser.parse_args()
    if args.data is None:
        args.data = str(
            Path("data")
            / str(args.resolutions)
            / "fem_test_seed9026_10.h5"
        )
    if args.output_dir is None:
        args.output_dir = str(
            Path("runs")
            / "{}_pino_material_nodes".format(args.model)
            / str(args.resolutions)
            / Path(args.data).stem
            / "index_{:02d}".format(args.data_index)
        )
    return args


if __name__ == "__main__":
    train(parse_args())
