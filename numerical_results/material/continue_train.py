"""Continue Transolver PINO training from the finished 200-epoch run.

Defaults match the completed displacement-cycling run under
``runs/transolver_pino_material_nodes/100/displacement_cycling_plasticity``.

Examples
--------
Resume to a total of 400 epochs (epochs 201-400)::

    python continue_train.py

Train 300 more epochs after epoch 200 (total 500)::

    python continue_train.py --extra-epochs 300

Reset Adam and restart the cosine schedule from --lr::

    python continue_train.py --reset-optimizer
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from train import parse_args as parse_train_args
from train import train


RUN_DIR = Path(
    "runs/transolver_pino_material_nodes/100/displacement_cycling_plasticity"
)
DEFAULT_RESUME = RUN_DIR / "checkpoint_epoch_0200.pt"
COMPLETED_EPOCHS = 200


def parse_continue_args(argv=None):
    parser = argparse.ArgumentParser(
        description=(
            "Resume material Transolver PINO training from epoch "
            "{}.".format(COMPLETED_EPOCHS)
        )
    )
    parser.add_argument(
        "--resume",
        default=str(DEFAULT_RESUME),
        help="Checkpoint to resume from (default: epoch-{:04d}).".format(
            COMPLETED_EPOCHS
        ),
    )
    parser.add_argument(
        "--output-dir",
        default=str(RUN_DIR),
        help="Same run directory so history.json continues seamlessly.",
    )
    parser.add_argument(
        "--extra-epochs",
        type=int,
        default=200,
        help=(
            "Number of additional epochs after {}. "
            "Sets --epochs to {} + extra.".format(
                COMPLETED_EPOCHS, COMPLETED_EPOCHS
            )
        ),
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help=(
            "Absolute final epoch index (inclusive). "
            "Overrides --extra-epochs when set."
        ),
    )
    parser.add_argument(
        "--reset-optimizer",
        action="store_true",
        help="Do not reload Adam state from the checkpoint.",
    )
    known, remaining = parser.parse_known_args(argv)

    resume_path = Path(known.resume)
    if not resume_path.exists():
        raise FileNotFoundError(
            "Resume checkpoint not found: {}. "
            "Pass --resume explicitly.".format(resume_path)
        )

    if known.epochs is None:
        total_epochs = COMPLETED_EPOCHS + max(1, int(known.extra_epochs))
    else:
        total_epochs = int(known.epochs)
    if total_epochs <= COMPLETED_EPOCHS:
        raise ValueError(
            "--epochs must be greater than {} (got {}).".format(
                COMPLETED_EPOCHS, total_epochs
            )
        )

    # Match the finished run; remaining CLI flags still override train.py.
    injected = [
        "--resolutions",
        "100",
        "--data",
        str(Path("data") / "100" / "displacement_cycling_plasticity.h5"),
        "--output-dir",
        str(known.output_dir),
        "--resume",
        str(resume_path),
        "--epochs",
        str(total_epochs),
        "--model",
        "transolver",
        "--hidden-dim",
        "128",
        "--layers",
        "6",
        "--heads",
        "8",
        "--slice-num",
        "64",
        "--displacement-mode",
        "total",
        "--boundary-ansatz",
        "distance",
        "--training-mode",
        "physics",
        "--objective",
        "normalized_potential",
        "--optimizer-mode",
        "trajectory",
        "--evaluation-step",
        "20",
        "--test-fraction",
        "0.1",
        "--split-seed",
        "2026",
        "--seed",
        "2026",
        "--lr",
        "1e-6",
        "--min-lr",
        "1e-6",
        "--no-zero-output",
    ]
    if known.reset_optimizer:
        injected.append("--reset-optimizer")

    return injected + remaining, total_epochs, resume_path


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    train_argv, total_epochs, resume_path = parse_continue_args(argv)
    old_argv = sys.argv
    try:
        sys.argv = [old_argv[0]] + train_argv
        args = parse_train_args()
    finally:
        sys.argv = old_argv

    print(
        "continue_train: resume={} -> epochs {}..{}".format(
            resume_path, COMPLETED_EPOCHS + 1, total_epochs
        ),
        flush=True,
    )
    print("continue_train: output_dir={}".format(args.output_dir), flush=True)
    print(
        "note: cosine LR is recomputed over the full --epochs span, "
        "so the learning rate will rise again after epoch {} "
        "(previous run ended near min-lr).".format(COMPLETED_EPOCHS),
        flush=True,
    )
    train(args)


if __name__ == "__main__":
    main()
