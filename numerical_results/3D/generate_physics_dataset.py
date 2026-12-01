"""Generate label-free 3D inputs for physics-only Plasolver training.

This script never calls the FEM solver.  It stores only the H8 background
mesh, material constants, geometry masks, and triaxial loading schedules.
"""

import argparse
import json
from pathlib import Path

import h5py
import numpy as np

if __package__:
    from .geometry import (
        build_center_sphere_geometry,
        build_grf_geometry,
        build_octant_sphere_geometry,
        make_background_mesh,
        make_load_path,
    )
    from .mechanics import Material
else:
    from geometry import (
        build_center_sphere_geometry,
        build_grf_geometry,
        build_octant_sphere_geometry,
        make_background_mesh,
        make_load_path,
    )
    from mechanics import Material


PATH_TYPES = (
    "nonproportional",
    "loading_unloading",
    "cycling",
    "open_cycling",
)


def _write_array(group, name, value):
    value = np.asarray(value)
    group.create_dataset(
        name,
        data=value,
        compression="gzip" if value.ndim else None,
        shuffle=bool(value.ndim),
        chunks=True if value.ndim else None,
    )


def _make_geometry(mesh, geometry_type, rng, args):
    radius = args.hole_radius * rng.uniform(0.8, 1.2)
    if geometry_type == "octant_sphere":
        return build_octant_sphere_geometry(
            mesh, args.length, args.height, args.depth, radius
        )
    if geometry_type == "sphere":
        return build_center_sphere_geometry(
            mesh, args.length, args.height, args.depth, radius
        )
    return build_grf_geometry(
        mesh,
        rng,
        args.length,
        args.height,
        args.depth,
        args.grf_alpha,
        args.grf_tau,
        args.hole_frac,
    )


def generate(args):
    output = Path(
        args.output
        or Path("data")
        / str(args.nx)
        / "physics_{}_inputs.h5".format(args.path_type)
    )
    output.parent.mkdir(parents=True, exist_ok=True)

    mesh = make_background_mesh(
        args.nx,
        args.ny,
        args.nz,
        args.length,
        args.height,
        args.depth,
    )
    material = Material(
        args.young,
        args.poisson,
        args.yield_stress,
        args.isotropic_hardening,
        args.kinematic_hardening,
    )
    rng = np.random.default_rng(args.seed)
    path_types = PATH_TYPES if args.path_type == "all" else (args.path_type,)

    with h5py.File(output, "w") as handle:
        handle.attrs["format_version"] = 10
        handle.attrs["spatial_dimension"] = 3
        handle.attrs["dataset_kind"] = "physics_inputs"
        handle.attrs["contains_fem_labels"] = False
        handle.attrs["loading_mode"] = args.loading_mode
        handle.attrs["path_type"] = args.path_type
        handle.attrs["description"] = (
            "Label-free H8 geometries and triaxial load schedules for "
            "physics-only Plasolver training"
        )
        handle.attrs["config_json"] = json.dumps(vars(args), default=str)

        material_group = handle.create_group("material")
        for key, value in material.__dict__.items():
            material_group.attrs[key] = value

        mesh_group = handle.create_group("mesh")
        for key in (
            "coordinates",
            "connectivity",
            "element_dofs",
            "gauss_b",
            "det_j",
            "gauss_coordinates",
        ):
            _write_array(mesh_group, key, getattr(mesh, key))

        geometries_group = handle.create_group("geometries")
        trajectories_group = handle.create_group("trajectories")
        trajectory_count = 0

        for geometry_index in range(args.geometries):
            geometry_id = "geometry_{:04d}".format(geometry_index)
            geometry_type = args.geometry_type
            if geometry_type == "mixed":
                geometry_type = ("octant_sphere", "sphere", "grf")[
                    geometry_index % 3
                ]
            geometry = _make_geometry(mesh, geometry_type, rng, args)
            geometry_group = geometries_group.create_group(geometry_id)
            _write_array(
                geometry_group, "element_mask", geometry["element_mask"]
            )
            _write_array(geometry_group, "node_mask", geometry["node_mask"])
            _write_array(geometry_group, "cosine", geometry["cosine"])
            _write_array(geometry_group, "sine", geometry["sine"])
            geometry_group.attrs["r0"] = geometry["r0"]
            geometry_group.attrs["amplitude"] = geometry["amplitude"]
            geometry_group.attrs["split"] = "dataset"
            geometry_group.attrs["geometry_type"] = geometry_type

            for path_type_index, path_type in enumerate(path_types):
                for path_index in range(args.paths_per_geometry):
                    seed = (
                        args.seed
                        + 100_000
                        + geometry_index * 10_000
                        + path_type_index * 1_000
                        + path_index
                    )
                    schedule = make_load_path(
                        path_type, np.random.default_rng(seed), args.steps
                    )
                    if args.loading_mode == "force":
                        schedule = schedule * args.force_scale
                    trajectory_id = "{}__path_{:04d}__{}__mixed".format(
                        geometry_id, path_index, path_type
                    )
                    group = trajectories_group.create_group(trajectory_id)
                    group.attrs["geometry_id"] = geometry_id
                    group.attrs["path_id"] = "path_{:04d}".format(path_index)
                    group.attrs["path_index"] = path_index
                    group.attrs["split"] = "dataset"
                    group.attrs["path_type"] = path_type
                    group.attrs["law_id"] = 0
                    group.attrs["law_name"] = "mixed"
                    group.attrs["loading_mode"] = args.loading_mode
                    group.attrs["seed"] = seed
                    _write_array(group, "load_schedule", schedule)
                    if args.loading_mode == "force":
                        _write_array(group, "force_schedule", schedule)
                    else:
                        _write_array(group, "displacement_schedule", schedule)
                    trajectory_count += 1

        handle.attrs["trajectory_count"] = trajectory_count

    size_mb = output.stat().st_size / (1024.0**2)
    print(
        "Saved {} label-free 3D inputs to {} ({:.1f} MB).".format(
            trajectory_count, output, size_mb
        )
    )
    print("No FEM solve was performed and no field labels were written.")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate label-free 3D inputs for Plasolver."
    )
    parser.add_argument("--output", default=None)
    parser.add_argument("--nx", type=int, default=50)
    parser.add_argument("--ny", type=int, default=50)
    parser.add_argument("--nz", type=int, default=50)
    parser.add_argument("--length", type=float, default=4.0)
    parser.add_argument("--height", type=float, default=4.0)
    parser.add_argument("--depth", type=float, default=4.0)
    parser.add_argument(
        "--geometry-type",
        choices=("octant_sphere", "sphere", "grf", "mixed"),
        default="mixed",
    )
    parser.add_argument("--hole-radius", type=float, default=0.65)
    parser.add_argument("--grf-alpha", type=float, default=10.0)
    parser.add_argument("--grf-tau", type=float, default=7.0)
    parser.add_argument("--hole-frac", type=float, default=0.12)
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--geometries", type=int, default=100)
    parser.add_argument("--paths-per-geometry", type=int, default=10)
    parser.add_argument(
        "--path-type",
        choices=PATH_TYPES + ("all",),
        default="cycling",
    )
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
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    if min(args.nx, args.ny, args.nz) < 2:
        raise ValueError("Each 3D grid resolution must be at least 2.")
    if args.geometries < 1 or args.paths_per_geometry < 1:
        raise ValueError("Geometry and path counts must be positive.")
    return args


if __name__ == "__main__":
    generate(parse_args())
