"""Preview 1000 original mascot/fruit/animal load paths."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from cartoon_paths import CHARACTER_NAMES, cartoon_control_points
from geometry import interpolate_control_points, make_load_path

ROOT = Path(__file__).resolve().parent


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=1000)
    parser.add_argument(
        "--steps",
        type=int,
        default=80,
        help="Use the same 80 load increments as generate_dataset.py.",
    )
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "cartoon_path_preview",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    schedules = []
    characters = []
    named = np.asarray(
        [name for name in CHARACTER_NAMES if name != "pdf_contour"], dtype=object
    )
    character_order = np.resize(named, args.count)
    rng.shuffle(character_order)
    for index in range(args.count):
        path_rng = np.random.default_rng(int(rng.integers(0, 2**31 - 1)))
        values, character = cartoon_control_points(
            path_rng,
            character=str(character_order[index]),
            return_to_zero=True,
        )
        schedule = interpolate_control_points(values, args.steps)
        schedules.append(schedule.astype(np.float32))
        characters.append(character)

    schedules = np.stack(schedules, axis=0)
    np.savez_compressed(
        args.output_dir / "cartoon_load_paths_1000.npz",
        schedules=schedules,
        characters=np.asarray(characters),
        steps=args.steps,
        seed=args.seed,
    )

    counts = Counter(characters)
    print("Generated {} cartoon paths".format(args.count))
    for name in CHARACTER_NAMES:
        print("  {:>12s}: {:4d}".format(name, counts.get(name, 0)))

    # Gallery: upright silhouettes for each fruit/animal family.
    named = [name for name in CHARACTER_NAMES if name != "pdf_contour"]
    cols = 6
    rows = int(np.ceil(len(named) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(13.5, 2.4 * rows))
    axes = np.atleast_2d(axes)
    for index, ax in enumerate(axes.ravel()):
        ax.set_aspect("equal")
        if index >= len(named):
            ax.axis("off")
            continue
        name = named[index]
        demo_rng = np.random.default_rng(1000 + index)
        values, _ = cartoon_control_points(
            demo_rng,
            character=name,
            return_to_zero=True,
            keep_upright=True,
        )
        path = interpolate_control_points(values, max(args.steps, 96))
        ax.plot(path[:, 0], path[:, 1], color="#9bb4c8", lw=0.8, alpha=0.85)
        contour = values[1:-2]
        ax.plot(
            np.r_[contour[:, 0], contour[0, 0]],
            np.r_[contour[:, 1], contour[0, 1]],
            color="#1f4e79",
            lw=2.0,
        )
        ax.plot(0.0, 0.0, "o", color="#c0392b", ms=3.5)
        ax.set_title(name, fontsize=9)
        ax.set_xlim(-1.25, 1.25)
        ax.set_ylim(-1.25, 1.25)
        ax.axhline(0.0, color="0.85", lw=0.6)
        ax.axvline(0.0, color="0.85", lw=0.6)
        ax.tick_params(labelsize=7)
    fig.suptitle("Mascot, fruit & animal load-path families", fontsize=12)
    fig.tight_layout()
    fig.savefig(args.output_dir / "cartoon_families.png", dpi=160)
    plt.close(fig)

    # Dense montage of the first 100 randomized paths.
    show = min(100, args.count)
    cols = 10
    rows = int(np.ceil(show / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(14, 1.35 * rows))
    axes = np.atleast_2d(axes)
    for index in range(rows * cols):
        ax = axes[index // cols, index % cols]
        ax.set_aspect("equal")
        ax.axis("off")
        if index >= show:
            continue
        path = schedules[index]
        ax.plot(path[:, 0], path[:, 1], color="#222222", lw=0.9)
        ax.set_xlim(-1.2, 1.2)
        ax.set_ylim(-1.2, 1.2)
        ax.set_title(characters[index], fontsize=6, pad=1)
    fig.suptitle("100 / {} randomized cartoon loading paths".format(args.count), fontsize=11)
    fig.tight_layout()
    fig.savefig(args.output_dir / "cartoon_paths_montage.png", dpi=160)
    plt.close(fig)

    # Overlay cloud of all paths (shows coverage in load space).
    fig, ax = plt.subplots(figsize=(5.2, 5.2))
    for path in schedules[:: max(1, args.count // 200)]:
        ax.plot(path[:, 0], path[:, 1], color="#1f4e79", alpha=0.08, lw=0.7)
    ax.set_aspect("equal")
    ax.set_xlim(-1.2, 1.2)
    ax.set_ylim(-1.2, 1.2)
    ax.set_xlabel(r"$u_x$ / $F_x$ (normalized)")
    ax.set_ylabel(r"$u_y$ / $F_y$ (normalized)")
    ax.set_title("Load-space coverage ({} cartoon paths)".format(args.count))
    ax.axhline(0.0, color="0.7", lw=0.7)
    ax.axvline(0.0, color="0.7", lw=0.7)
    fig.tight_layout()
    fig.savefig(args.output_dir / "cartoon_paths_cloud.png", dpi=160)
    plt.close(fig)

    # Sanity-check through the public make_load_path API.
    probe = make_load_path("cartoon", np.random.default_rng(0), n_steps=args.steps)
    assert probe.shape == (args.steps + 1, 2)
    print("Wrote previews to {}".format(args.output_dir))


if __name__ == "__main__":
    main()
