"""Train with a strict geometry-level 80/20 train/test split.

Run from the repository root, for example:

    python geo_test/train_geometry_split.py \
        --data data/displacement_cycling_plasticity.h5 \
        --model transolver \
        --boundary-ansatz distance

For a dataset containing 20 geometries this assigns 16 complete geometries to
training and 4 complete, previously unseen geometries to testing. Every load
path belonging to a geometry follows that geometry into the same split.
"""

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

import train as base_train  # noqa: E402


def geometry_level_split(records, train_fraction, seed):
    """Split complete geometry groups; never leak a geometry across splits."""
    if not 0.0 < train_fraction < 1.0:
        raise ValueError("--train-fraction must be strictly between 0 and 1.")

    records_by_geometry = defaultdict(list)
    for record in records:
        records_by_geometry[record.geometry_id].append(record)

    geometry_ids = sorted(records_by_geometry)
    if len(geometry_ids) < 2:
        raise ValueError(
            "Geometry-level train/test splitting requires at least two geometries."
        )

    order = np.random.default_rng(seed).permutation(len(geometry_ids))
    train_geometry_count = int(np.floor(train_fraction * len(geometry_ids)))
    train_geometry_count = min(
        max(train_geometry_count, 1), len(geometry_ids) - 1
    )
    train_geometry_ids = {
        geometry_ids[index] for index in order[:train_geometry_count]
    }
    test_geometry_ids = set(geometry_ids) - train_geometry_ids

    train_records = [
        record for record in records if record.geometry_id in train_geometry_ids
    ]
    test_records = [
        record for record in records if record.geometry_id in test_geometry_ids
    ]

    geometry_level_split.last_manifest = {
        "split_unit": "geometry_id",
        "seed": int(seed),
        "requested_train_fraction": float(train_fraction),
        "geometry_count": len(geometry_ids),
        "train_geometry_count": len(train_geometry_ids),
        "test_geometry_count": len(test_geometry_ids),
        "train_record_count": len(train_records),
        "test_record_count": len(test_records),
        "train_geometry_ids": sorted(train_geometry_ids),
        "test_geometry_ids": sorted(test_geometry_ids),
        "geometry_overlap": sorted(train_geometry_ids & test_geometry_ids),
    }
    return train_records, test_records


geometry_level_split.last_manifest = None


def default_geo_test_output(args):
    data_stem = Path(args.data).stem
    model_root = {
        "fno": "fno_pino_material_nodes",
        "transolver": "transolver_pino_material_nodes",
    }[args.model]
    return REPOSITORY_ROOT / "geo_test" / "runs" / model_root / data_stem


def main():
    output_was_explicit = "--output-dir" in sys.argv
    args = base_train.parse_args()

    # The 100x100 cycling/nonproportional runs stagnated with a zero-initialized
    # output layer. Start the geometry-generalization experiment without it.
    if args.zero_output:
        print(
            "geometry split runner: disabling zero-output initialization",
            flush=True,
        )
    args.zero_output = False

    if not output_was_explicit:
        args.output_dir = str(default_geo_test_output(args))

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    original_split = base_train.split_train_test
    base_train.split_train_test = geometry_level_split
    try:
        base_train.train(args)
    finally:
        base_train.split_train_test = original_split
        manifest = geometry_level_split.last_manifest
        if manifest is not None:
            manifest.update(
                {
                    "data": str(Path(args.data).resolve()),
                    "output_dir": str(output_dir.resolve()),
                    "zero_output": False,
                }
            )
            with open(output_dir / "geometry_split.json", "w") as handle:
                json.dump(manifest, handle, indent=2)


if __name__ == "__main__":
    main()
