"""Generate FEM trajectories for cartoon characters in fixed category order.

Order is always: mascots -> fruits -> animals.
Default builds all 27 families (6 mascots + 9 fruits + 12 animals).

Does not modify generate_dataset.py. Writes a separate HDF5 so the original
cartoon dataset stays untouched.

Example
-------
# All 27 paths in category order
python generate_cartoon_one_each.py --num-paths 27

# First 10 in that same order (6 mascots + first 4 fruits)
python generate_cartoon_one_each.py --num-paths 10

# evaluate later
python evaluate.py --case cartoon \\
    --data data/100/displacement_cartoon_one_each_plasticity.h5 \\
    --checkpoint runs/transolver_pino_material_nodes/100/displacement_cartoon_plasticity/checkpoint_latest.pt \\
    --output-dir runs/transolver_pino_material_nodes/100/displacement_cartoon_one_each_plasticity/evaluation \\
    --max-records 0
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from cartoon_paths import CHARACTER_NAMES, cartoon_control_points
from generate_dataset import (
    LAW_NAMES,
    _create_file,
    _make_geometries,
    _mesh_payload,
    _solve_task,
    _write_result,
)
from geometry import interpolate_control_points, make_background_mesh
from mechanics import Material

ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT = ROOT / "data" / "100" / "displacement_cartoon_one_each_plasticity.h5"

# Fixed generation order: mascots -> fruits -> animals.
# Counts are 6 + 9 + 12 = 27 (not 9/9/9 — only six mascot silhouettes exist).
MASCOT_NAMES = (
    "mascot_cape",
    "mascot_princess",
    "mascot_explorer",
    "mascot_pirate",
    "mascot_wizard",
    "mascot_balloon",
)
FRUIT_NAMES = (
    "apple",
    "banana",
    "pear",
    "strawberry",
    "cherry",
    "pineapple",
    "lemon",
    "grapes",
    "watermelon",
)
ANIMAL_NAMES = (
    "cat",
    "dog",
    "rabbit",
    "fish",
    "bird",
    "duck",
    "butterfly",
    "elephant",
    "bear",
    "mouse",
    "turtle",
    "dinosaur",
)
ORDERED_CHARACTER_NAMES = MASCOT_NAMES + FRUIT_NAMES + ANIMAL_NAMES


def _character_pool():
    # Keep only names that are registered in cartoon_paths.CHARACTER_NAMES.
    allowed = set(CHARACTER_NAMES)
    pool = [name for name in ORDERED_CHARACTER_NAMES if name in allowed]
    if len(pool) != len(ORDERED_CHARACTER_NAMES):
        missing = [name for name in ORDERED_CHARACTER_NAMES if name not in allowed]
        raise ValueError("Missing cartoon builders for: {}".format(missing))
    return pool


def _select_characters(num_paths, seed=None):
    """Take the first ``num_paths`` names in mascot -> fruit -> animal order."""
    pool = _character_pool()
    if num_paths <= 0:
        raise ValueError("--num-paths must be a positive integer.")
    if num_paths <= len(pool):
        return list(pool[:num_paths])
    # More paths than families: cycle in the same category order.
    return [str(name) for name in np.resize(np.asarray(pool, dtype=object), num_paths)]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--num-paths",
        type=int,
        default=len(ORDERED_CHARACTER_NAMES),
        help=(
            "How many cartoon load paths to generate in mascot->fruit->animal "
            "order. Default: all {} ({} mascots + {} fruits + {} animals). "
            "Example: --num-paths 27".format(
                len(ORDERED_CHARACTER_NAMES),
                len(MASCOT_NAMES),
                len(FRUIT_NAMES),
                len(ANIMAL_NAMES),
            )
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help=(
            "HDF5 output path. Default: "
            "data/100/displacement_cartoon_one_each_plasticity.h5"
        ),
    )
    parser.add_argument("--nx", type=int, default=100)
    parser.add_argument("--ny", type=int, default=100)
    parser.add_argument("--length", type=float, default=4.0)
    parser.add_argument("--height", type=float, default=4.0)
    parser.add_argument(
        "--geometry-type",
        choices=("quarter_circle", "circle", "grf"),
        default="quarter_circle",
    )
    parser.add_argument("--hole-radius", type=float, default=0.65)
    parser.add_argument("--steps", type=int, default=80)
    parser.add_argument(
        "--loading-mode",
        choices=("force", "displacement"),
        default="displacement",
    )
    parser.add_argument("--force-scale", type=float, default=250.0)
    parser.add_argument("--young", type=float, default=1000.0)
    parser.add_argument("--poisson", type=float, default=0.3)
    parser.add_argument("--yield-stress", type=float, default=50.0)
    parser.add_argument("--isotropic-hardening", type=float, default=500.0)
    parser.add_argument("--kinematic-hardening", type=float, default=500.0)
    parser.add_argument("--max-iterations", type=int, default=25)
    parser.add_argument("--max-substep-depth", type=int, default=5)
    parser.add_argument("--tolerance", type=float, default=1e-7)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument(
        "--keep-upright",
        action="store_true",
        default=True,
        help="Keep silhouettes upright (recommended for demos).",
    )
    parser.add_argument("--no-keep-upright", action="store_false", dest="keep_upright")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow overwriting an existing --output file.",
    )
    return parser.parse_args()


def _build_tasks(mesh, geometries, material, characters, args):
    payload = _mesh_payload(mesh)
    tasks = []
    geometry_ids = list(geometries.keys())
    if len(geometry_ids) != len(characters):
        raise ValueError("Need one geometry per cartoon path.")

    for index, (geometry_id, character) in enumerate(zip(geometry_ids, characters)):
        seed = args.seed + 200_000 + index * 100
        rng = np.random.default_rng(seed)
        values, cartoon_character = cartoon_control_points(
            rng,
            character=character,
            return_to_zero=True,
            keep_upright=args.keep_upright,
        )
        schedule = interpolate_control_points(values, args.steps)
        if args.loading_mode == "force":
            schedule = schedule * args.force_scale
        geometry = geometries[geometry_id]
        for law_id, law_name in enumerate(LAW_NAMES):
            metadata = {
                "trajectory_id": "{}__cartoon__{}__{}".format(
                    geometry_id, cartoon_character, law_name
                ),
                "geometry_id": geometry_id,
                "split": "dataset",
                "path_type": "cartoon",
                "law_id": law_id,
                "law_name": law_name,
                "loading_mode": args.loading_mode,
                "seed": seed,
                "cartoon_character": cartoon_character,
            }
            tasks.append(
                {
                    "mesh": payload,
                    "geometry": {
                        "element_mask": geometry["element_mask"],
                        "node_mask": geometry["node_mask"],
                    },
                    "schedule": schedule,
                    "material": material.__dict__,
                    "metadata": metadata,
                    "max_iterations": args.max_iterations,
                    "tolerance": args.tolerance,
                    "max_substep_depth": args.max_substep_depth,
                    "length": args.length,
                    "height": args.height,
                    "loading_mode": args.loading_mode,
                }
            )
    return tasks


def main():
    cli = parse_args()
    pool_size = len(_character_pool())
    num_paths = pool_size if cli.num_paths is None else int(cli.num_paths)
    characters = _select_characters(num_paths)

    if cli.output is None:
        if num_paths == pool_size:
            output = DEFAULT_OUTPUT
        else:
            output = (
                ROOT
                / "data"
                / "100"
                / "displacement_cartoon_one_each_{}_plasticity.h5".format(num_paths)
            )
    else:
        output = Path(cli.output)

    args = SimpleNamespace(
        output=str(output),
        nx=cli.nx,
        ny=cli.ny,
        length=cli.length,
        height=cli.height,
        geometry_type=cli.geometry_type,
        hole_radius=cli.hole_radius,
        steps=cli.steps,
        geometries=len(characters),
        path_type="cartoon",
        loading_mode=cli.loading_mode,
        force_scale=cli.force_scale,
        young=cli.young,
        poisson=cli.poisson,
        yield_stress=cli.yield_stress,
        isotropic_hardening=cli.isotropic_hardening,
        kinematic_hardening=cli.kinematic_hardening,
        max_iterations=cli.max_iterations,
        max_substep_depth=cli.max_substep_depth,
        tolerance=cli.tolerance,
        seed=cli.seed,
        workers=1,
        keep_upright=cli.keep_upright,
        dataset_variant="cartoon_one_each",
        num_paths=num_paths,
        characters=characters,
        character_order="mascot->fruit->animal",
    )

    if output.exists() and not cli.overwrite:
        raise FileExistsError(
            "Refusing to overwrite existing file: {}. "
            "Pass --overwrite or choose another --output.".format(output)
        )
    output.parent.mkdir(parents=True, exist_ok=True)

    n_mascot = sum(1 for name in characters if name in MASCOT_NAMES)
    n_fruit = sum(1 for name in characters if name in FRUIT_NAMES)
    n_animal = sum(1 for name in characters if name in ANIMAL_NAMES)
    print(
        "Generating {} cartoon paths "
        "({} mascots + {} fruits + {} animals, fixed order): {}".format(
            num_paths,
            n_mascot,
            n_fruit,
            n_animal,
            ", ".join(characters),
        ),
        flush=True,
    )

    mesh = make_background_mesh(args.nx, args.ny, args.length, args.height)
    material = Material(
        args.young,
        args.poisson,
        args.yield_stress,
        args.isotropic_hardening,
        args.kinematic_hardening,
    )
    geometries = _make_geometries(mesh, args)
    tasks = _build_tasks(mesh, geometries, material, characters, args)

    failures = []
    with _create_file(output, mesh, material, args, geometries) as handle:
        handle.attrs["description"] = (
            "Upright cartoon silhouette paths "
            "({} selected characters, displacement-compatible FEM labels).".format(
                len(characters)
            )
        )
        handle.attrs["dataset_variant"] = "cartoon_one_each"
        handle.attrs["num_paths"] = int(num_paths)
        handle.attrs["characters_json"] = json.dumps(characters)
        for index, task in enumerate(tasks, start=1):
            try:
                metadata, schedule, result = _solve_task(task)
                _write_result(handle, metadata, schedule, result)
                print(
                    "[{}/{}] {} ({})".format(
                        index,
                        len(tasks),
                        metadata["trajectory_id"],
                        metadata["cartoon_character"],
                    ),
                    flush=True,
                )
            except Exception as exc:
                failures.append(
                    {
                        "index": index,
                        "character": task["metadata"].get("cartoon_character"),
                        "error": repr(exc),
                    }
                )
                print("[failed] {}: {}".format(index, exc), flush=True)
        handle.attrs["failures_json"] = json.dumps(failures)
        handle.flush()

    print(
        "Saved {} / {} trajectories to {}".format(
            len(tasks) - len(failures), len(tasks), output
        )
    )
    if failures:
        print("Failures: {}".format(failures))


if __name__ == "__main__":
    main()
