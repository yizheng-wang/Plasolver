"""Create a one-trajectory FEM HDF5 subset for physics training and per-epoch evaluation."""
import argparse
from pathlib import Path

import h5py


def main(args):
    source = Path(args.source); destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError("Refusing to overwrite: {}".format(destination))
    with h5py.File(source, "r") as input_file, h5py.File(destination, "w") as output_file:
        trajectory = input_file["trajectories"][args.trajectory_id]
        geometry_id = str(trajectory.attrs["geometry_id"])
        for key, value in input_file.attrs.items(): output_file.attrs[key] = value
        output_file.attrs["dataset_kind"] = "single_fem_case"
        output_file.attrs["contains_fem_labels"] = True
        output_file.attrs["source_trajectory_id"] = args.trajectory_id
        output_file.attrs["trajectory_count"] = 1
        input_file.copy("material", output_file); input_file.copy("mesh", output_file)
        geometries = output_file.create_group("geometries")
        input_file.copy(input_file["geometries"][geometry_id], geometries, name=geometry_id)
        trajectories = output_file.create_group("trajectories")
        input_file.copy(trajectory, trajectories, name=args.trajectory_id)
    print("Created single FEM case: {}".format(destination))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True); parser.add_argument("--trajectory-id", required=True); parser.add_argument("--output", required=True)
    main(parser.parse_args())
