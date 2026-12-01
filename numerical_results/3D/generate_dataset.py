import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import h5py
import numpy as np

if __package__:
    from .fem import solve_trajectory
    from .geometry import (
        MeshData,
        build_center_sphere_geometry,
        build_grf_geometry,
        build_octant_sphere_geometry,
        make_background_mesh,
        make_load_path,
    )
    from .mechanics import Material
else:
    from fem import solve_trajectory
    from geometry import (
        MeshData,
        build_center_sphere_geometry,
        build_grf_geometry,
        build_octant_sphere_geometry,
        make_background_mesh,
        make_load_path,
    )
    from mechanics import Material

LAW_NAMES = ("mixed",)
PATH_TYPES = (
    "nonproportional",
    "loading_unloading",
    "cycling",
    "open_cycling",
)

def _mesh_payload(mesh):
    return {
        "coordinates": mesh.coordinates,
        "connectivity": mesh.connectivity,
        "element_dofs": mesh.element_dofs,
        "gauss_b": mesh.gauss_b,
        "det_j": mesh.det_j,
        "gauss_coordinates": mesh.gauss_coordinates,
    }


def _solve_task(task):
    mesh = MeshData(**task["mesh"])
    material = Material(**task["material"])
    result = solve_trajectory(
        mesh,
        task["geometry"],
        task["schedule"],
        material,
        task["max_iterations"],
        task["tolerance"],
        task["max_substep_depth"],
        task["length"],
        task["height"],
        task["depth"],
        task["loading_mode"],
        task["linear_solver"],
        task["linear_tolerance"],
        task["linear_max_iterations"],
    )
    return task["metadata"], task["schedule"], result


def _write_array(group, name, value, compression="gzip"):
    value = np.asarray(value)
    chunks = True if value.ndim > 0 else None
    group.create_dataset(
        name,
        data=value,
        compression=compression if value.ndim > 0 else None,
        shuffle=value.ndim > 0,
        chunks=chunks,
    )


def _create_file(path, mesh, material, args, geometries):
    handle = h5py.File(path, "w")
    handle.attrs["format_version"] = 9
    handle.attrs["spatial_dimension"] = 3
    handle.attrs["description"] = (
        "H8 mixed-hardening plasticity with variable 3D geometry and triaxial "
        "{} {} loading trajectories".format(args.loading_mode, args.path_type)
    )
    handle.attrs["loading_mode"] = args.loading_mode
    handle.attrs["path_type"] = args.path_type
    handle.attrs["config_json"] = json.dumps(vars(args), default=str)
    material_group = handle.create_group("material")
    for key, value in material.__dict__.items():
        material_group.attrs[key] = value
    mesh_group = handle.create_group("mesh")
    for key, value in _mesh_payload(mesh).items():
        _write_array(mesh_group, key, value)
    geometry_group = handle.create_group("geometries")
    for geometry_id, item in geometries.items():
        group = geometry_group.create_group(geometry_id)
        for key in ("element_mask", "node_mask", "cosine", "sine"):
            _write_array(group, key, item[key])
        group.attrs["r0"] = item["r0"]
        group.attrs["amplitude"] = item["amplitude"]
        group.attrs["split"] = item["split"]
        group.attrs["geometry_type"] = item["geometry_type"]
    handle.create_group("trajectories")
    return handle


def _make_geometries(mesh, args):
    rng = np.random.default_rng(args.seed)
    geometries = {}
    for index in range(args.geometries):
        geometry_id = "geometry_{:04d}".format(index)
        geometry_type = args.geometry_type
        if geometry_type == "mixed":
            geometry_type = ("octant_sphere", "sphere", "grf")[index % 3]
        radius = args.hole_radius * rng.uniform(0.8, 1.2)
        if geometry_type == "octant_sphere":
            geometry = build_octant_sphere_geometry(
                mesh,
                args.length,
                args.height,
                args.depth,
                radius,
            )
        elif geometry_type == "sphere":
            geometry = build_center_sphere_geometry(
                mesh,
                args.length,
                args.height,
                args.depth,
                radius,
            )
        else:
            geometry = build_grf_geometry(
                mesh,
                rng,
                args.length,
                args.height,
                args.depth,
                args.grf_alpha,
                args.grf_tau,
                args.hole_frac,
            )
        geometry["split"] = "dataset"
        geometry["geometry_type"] = geometry_type
        geometries[geometry_id] = geometry
    return geometries


def _make_tasks(mesh, geometries, material, args):
    tasks = []
    payload = _mesh_payload(mesh)
    path_types = PATH_TYPES if args.path_type == "all" else (args.path_type,)
    for geometry_index, (geometry_id, geometry) in enumerate(geometries.items()):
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
                path_id = "path_{:04d}".format(path_index)
                for law_id, law_name in enumerate(LAW_NAMES):
                    metadata = {
                        "trajectory_id": "{}__{}__{}__{}".format(
                            geometry_id, path_id, path_type, law_name
                        ),
                        "geometry_id": geometry_id,
                        "path_id": path_id,
                        "path_index": path_index,
                        "split": "dataset",
                        "path_type": path_type,
                        "law_id": law_id,
                        "law_name": law_name,
                        "loading_mode": args.loading_mode,
                        "seed": seed,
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
                            "depth": args.depth,
                            "loading_mode": args.loading_mode,
                            "linear_solver": args.linear_solver,
                            "linear_tolerance": args.linear_tolerance,
                            "linear_max_iterations": args.linear_max_iterations,
                        }
                    )
    return tasks


def _write_result(handle, metadata, schedule, result):
    group = handle["trajectories"].create_group(metadata["trajectory_id"])
    for key, value in metadata.items():
        if key != "trajectory_id":
            group.attrs[key] = value
    _write_array(group, "load_schedule", schedule)
    if metadata.get("loading_mode") == "force":
        _write_array(group, "force_schedule", schedule)
    else:
        _write_array(group, "displacement_schedule", schedule)
    for key, value in result.items():
        _write_array(group, key, value)


def generate(args):
    output = Path(
        args.output
        or Path("data")
        / str(args.nx)
        / "{}_{}_plasticity.h5".format(args.loading_mode, args.path_type)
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
    geometries = _make_geometries(mesh, args)
    tasks = _make_tasks(mesh, geometries, material, args)
    failures = []
    existing_count = 0
    if args.resume:
        if not output.exists():
            raise FileNotFoundError("Cannot resume missing dataset: {}".format(output))
        handle_context = h5py.File(output, "r+")
        expected_nodes = (args.nx + 1) * (args.ny + 1) * (args.nz + 1)
        if len(handle_context["mesh"]["coordinates"]) != expected_nodes:
            handle_context.close()
            raise ValueError("Existing dataset resolution does not match resume arguments.")
        existing_ids = set(handle_context["trajectories"].keys())
        existing_count = len(existing_ids)
        tasks = [
            task for task in tasks
            if task["metadata"]["trajectory_id"] not in existing_ids
        ]
        print(
            "Resuming {} with {} completed and {} remaining trajectories.".format(
                output, existing_count, len(tasks)
            ),
            flush=True,
        )
    else:
        handle_context = _create_file(output, mesh, material, args, geometries)
    with handle_context as handle:
        if args.workers <= 1:
            for index, input_task in enumerate(tasks, start=1):
                try:
                    metadata, schedule, result = _solve_task(input_task)
                    _write_result(handle, metadata, schedule, result)
                    handle.flush()
                    print(
                        "[{}/{}] {}".format(
                            existing_count + index,
                            existing_count + len(tasks),
                            metadata["trajectory_id"],
                        ),
                        flush=True,
                    )
                except Exception as exc:
                    failures.append({"index": index, "error": repr(exc)})
                    print("[failed] task {}: {}".format(index, exc), flush=True)
        else:
            pending_index = 0
            completed = 0
            with ProcessPoolExecutor(max_workers=args.workers) as executor:
                while pending_index < len(tasks):
                    batch = tasks[
                        pending_index : pending_index + max(1, 2 * args.workers)
                    ]
                    futures = [executor.submit(_solve_task, task) for task in batch]
                    for future in as_completed(futures):
                        completed += 1
                        try:
                            metadata, schedule, result = future.result()
                            _write_result(handle, metadata, schedule, result)
                            handle.flush()
                            print(
                                "[{}/{}] {}".format(
                                    existing_count + completed,
                                    existing_count + len(tasks),
                                    metadata["trajectory_id"],
                                ),
                                flush=True,
                            )
                        except Exception as exc:
                            failures.append(
                                {"index": pending_index, "error": repr(exc)}
                            )
                            print("[failed] {}".format(exc), flush=True)
                    pending_index += len(batch)
        handle.attrs["failures_json"] = json.dumps(failures)
        handle.flush()
    print(
        "Saved {} trajectories to {}".format(
            existing_count + len(tasks) - len(failures), output
        )
    )
    if failures:
        print("{} trajectories failed; details are stored in the file.".format(len(failures)))


def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate FEM trajectories for Transolver-PINO."
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Defaults to data/<nx>/<loading-mode>_<path-type>_plasticity.h5.",
    )
    parser.add_argument("--nx", type=int, default=10)
    parser.add_argument("--ny", type=int, default=10)
    parser.add_argument("--nz", type=int, default=10)
    parser.add_argument("--length", type=float, default=4.0)
    parser.add_argument("--height", type=float, default=4.0)
    parser.add_argument("--depth", type=float, default=4.0)
    parser.add_argument(
        "--geometry-type",
        choices=("octant_sphere", "sphere", "grf", "mixed"),
        default="mixed",
        help="'mixed' cycles through octant-sphere, sphere, and random 3D GRF voids.",
    )
    parser.add_argument("--hole-radius", type=float, default=0.65)
    parser.add_argument("--grf-alpha", type=float, default=10.0)
    parser.add_argument("--grf-tau", type=float, default=7.0)
    parser.add_argument("--hole-frac", type=float, default=0.12)
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--geometries", type=int, default=20)
    parser.add_argument(
        "--paths-per-geometry",
        type=int,
        default=1,
        help="Number of load paths sampled for each geometry.",
    )
    parser.add_argument(
        "--path-type",
        choices=(
            "nonproportional",
            "loading_unloading",
            "cycling",
            "open_cycling",
            "all",
        ),
        default="cycling",
        help=(
            "Choose one load-path scenario, or 'all' to generate every path "
            "type for every geometry in one dataset."
        ),
    )
    parser.add_argument(
        "--loading-mode",
        choices=("force", "displacement"),
        default="displacement",
        help="Use displacement-controlled or force-controlled FEM trajectories.",
    )
    parser.add_argument(
        "--force-scale",
        type=float,
        default=250.0,
        help="Scale applied to the dimensionless load path for force-controlled runs.",
    )
    parser.add_argument("--young", type=float, default=1000.0)
    parser.add_argument("--poisson", type=float, default=0.3)
    parser.add_argument("--yield-stress", type=float, default=50.0)
    parser.add_argument("--isotropic-hardening", type=float, default=500.0)
    parser.add_argument("--kinematic-hardening", type=float, default=500.0)
    parser.add_argument("--max-iterations", type=int, default=25)
    parser.add_argument("--max-substep-depth", type=int, default=5)
    parser.add_argument("--tolerance", type=float, default=1e-7)
    parser.add_argument(
        "--linear-solver",
        choices=("cg", "bicgstab", "direct"),
        default="cg",
        help=(
            "Newton linear solver. CG with Jacobi preconditioning is the "
            "low-memory default; BiCGSTAB handles nonsymmetric tangents."
        ),
    )
    parser.add_argument("--linear-tolerance", type=float, default=1e-6)
    parser.add_argument("--linear-max-iterations", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Continue an existing compatible HDF5 file and skip completed trajectories.",
    )
    args = parser.parse_args()
    if args.paths_per_geometry < 1:
        raise ValueError("--paths-per-geometry must be at least 1.")
    return args


if __name__ == "__main__":
    generate(parse_args())
