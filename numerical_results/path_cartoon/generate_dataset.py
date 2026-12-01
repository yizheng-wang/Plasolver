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
        build_center_circle_geometry,
        build_grf_geometry,
        build_quarter_circle_geometry,
        interpolate_control_points,
        make_background_mesh,
        make_load_path,
    )
    from .mechanics import Material
else:
    from fem import solve_trajectory
    from geometry import (
        MeshData,
        build_center_circle_geometry,
        build_grf_geometry,
        build_quarter_circle_geometry,
        interpolate_control_points,
        make_background_mesh,
        make_load_path,
    )
    from mechanics import Material

LAW_NAMES = ("mixed",)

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
        task["loading_mode"],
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
    handle.attrs["format_version"] = 8
    handle.attrs["description"] = (
        "Quarter circular-hole quadrilateral mixed-hardening variable-slope "
        "biaxial {} {} trajectories".format(args.loading_mode, args.path_type)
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
    handle.create_group("trajectories")
    return handle


def _make_geometries(mesh, args):
    rng = np.random.default_rng(args.seed)
    geometries = {}
    for index in range(args.geometries):
        geometry_id = "geometry_{:04d}".format(index)
        if args.geometry_type == "quarter_circle":
            geometry = build_quarter_circle_geometry(
                mesh,
                args.length,
                args.height,
                args.hole_radius,
            )
        elif args.geometry_type == "circle":
            geometry = build_center_circle_geometry(
                mesh,
                args.length,
                args.height,
                args.hole_radius,
            )
        else:
            geometry = build_grf_geometry(mesh, rng, args.length, args.height)
        geometry["split"] = "dataset"
        geometries[geometry_id] = geometry
    return geometries


def _make_tasks(mesh, geometries, material, args):
    tasks = []
    payload = _mesh_payload(mesh)
    cartoon_order = None
    if args.path_type in ("cartoon", "open_cartoon"):
        if __package__:
            from .cartoon_paths import CHARACTER_NAMES
        else:
            from cartoon_paths import CHARACTER_NAMES

        named = np.asarray(
            [name for name in CHARACTER_NAMES if name != "pdf_contour"],
            dtype=object,
        )
        cartoon_order = np.resize(named, len(geometries))
        np.random.default_rng(args.seed + 77_777).shuffle(cartoon_order)
    for geometry_index, (geometry_id, geometry) in enumerate(geometries.items()):
        seed = args.seed + 100_000 + geometry_index * 100
        rng = np.random.default_rng(seed)
        cartoon_character = None
        if args.path_type in ("cartoon", "open_cartoon"):
            if __package__:
                from .cartoon_paths import cartoon_control_points
            else:
                from cartoon_paths import cartoon_control_points

            values, cartoon_character = cartoon_control_points(
                rng,
                character=str(cartoon_order[geometry_index]),
                return_to_zero=args.path_type == "cartoon",
            )
            schedule = interpolate_control_points(values, args.steps)
        else:
            schedule = make_load_path(args.path_type, rng, args.steps)
        if args.loading_mode == "force":
            schedule = schedule * args.force_scale
        for law_id, law_name in enumerate(LAW_NAMES):
            metadata = {
                "trajectory_id": "{}__{}__{}".format(
                    geometry_id, args.path_type, law_name
                ),
                "geometry_id": geometry_id,
                "split": "dataset",
                "path_type": args.path_type,
                "law_id": law_id,
                "law_name": law_name,
                "loading_mode": args.loading_mode,
                "seed": seed,
            }
            if cartoon_character is not None:
                metadata["cartoon_character"] = cartoon_character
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
    mesh = make_background_mesh(args.nx, args.ny, args.length, args.height)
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
    with _create_file(output, mesh, material, args, geometries) as handle:
        if args.workers <= 1:
            for index, input_task in enumerate(tasks, start=1):
                try:
                    metadata, schedule, result = _solve_task(input_task)
                    _write_result(handle, metadata, schedule, result)
                    print(
                        "[{}/{}] {}".format(
                            index, len(tasks), metadata["trajectory_id"]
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
                            print(
                                "[{}/{}] {}".format(
                                    completed, len(tasks), metadata["trajectory_id"]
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
    print("Saved {} trajectories to {}".format(len(tasks) - len(failures), output))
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
    parser.add_argument(
        "--steps",
        type=int,
        default=80,
        help=(
            "Number of load increments. Default 80 preserves recognizable "
            "mascot, fruit, and animal details without the cost of 96+ steps."
        ),
    )
    parser.add_argument(
        "--geometries",
        type=int,
        default=25,
        help="Number of trajectories/geometries; default builds 1000 cartoon paths.",
    )
    parser.add_argument(
        "--path-type",
        choices=(
            "nonproportional",
            "loading_unloading",
            "cycling",
            "cartoon",
            "open_cartoon",
        ),
        default="cartoon",
        help=(
            "Choose one load-path scenario per generated dataset. "
            "'cartoon' traces balanced original mascot, fruit, and animal "
            "silhouettes inspired by the playful Graph_abstract_XDEM layout."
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
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--workers", type=int, default=1)
    return parser.parse_args()


if __name__ == "__main__":
    generate(parse_args())
