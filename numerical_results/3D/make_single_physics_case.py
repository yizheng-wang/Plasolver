"""Create a label-free, single-trajectory physics training HDF5 from FEM input metadata."""
import argparse
import json
from pathlib import Path

import h5py


def main(args):
    source = Path(args.source)
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError("Refusing to overwrite existing file: {}".format(destination))
    with h5py.File(source, "r") as input_file, h5py.File(destination, "w") as output_file:
        trajectory = input_file["trajectories"][args.trajectory_id]
        geometry_id = str(trajectory.attrs["geometry_id"])
        for key, value in input_file.attrs.items():
            output_file.attrs[key] = value
        output_file.attrs["dataset_kind"] = "single_physics_input"
        output_file.attrs["contains_fem_labels"] = False
        output_file.attrs["source_trajectory_id"] = args.trajectory_id
        output_file.attrs["description"] = "Label-free physics input copied from one FEM geometry and load path."
        output_file.attrs["config_json"] = json.dumps({"source": str(source), "trajectory_id": args.trajectory_id})
        input_file.copy("material", output_file)
        input_file.copy("mesh", output_file)
        geometries = output_file.create_group("geometries")
        input_file.copy(input_file["geometries"][geometry_id], geometries, name=geometry_id)
        trajectories = output_file.create_group("trajectories")
        target = trajectories.create_group(args.trajectory_id)
        for key, value in trajectory.attrs.items():
            target.attrs[key] = value
        for name in ("load_schedule", "displacement_schedule", "force_schedule"):
            if name in trajectory:
                input_file.copy(trajectory[name], target, name=name)
        output_file.attrs["trajectory_count"] = 1
    print("Created label-free single physics input: {}".format(destination))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True)
    parser.add_argument("--trajectory-id", required=True)
    parser.add_argument("--output", required=True)
    main(parser.parse_args())
