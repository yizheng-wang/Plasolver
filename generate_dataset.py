import argparse
import json
import time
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
        make_background_mesh,
        make_load_path,
    )
    from mechanics import Material

LAW_NAMES = ("mixed",)


class SolveTaskError(Exception):
    def __init__(self, metadata, elapsed_seconds, error_repr):
        super().__init__(error_repr)
        self.metadata = metadata
        self.elapsed_seconds = elapsed_seconds
        self.error_repr = error_repr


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
    started = time.perf_counter()
    mesh = MeshData(**task["mesh"])
    material = Material(**task["material"])
    try:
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
    except Exception as exc:
        elapsed_seconds = time.perf_counter() - started
        raise SolveTaskError(
            task["metadata"],
            elapsed_seconds,
            repr(exc),
        ) from exc
    elapsed_seconds = time.perf_counter() - started
    return task["metadata"], task["schedule"], result, elapsed_seconds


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
    handle.attrs["description"] = (
        "Quarter circular-hole quadrilateral mixed-hardening variable-slope "
        "biaxial {} {} trajectories with {} load paths per geometry".format(
            args.loading_mode, args.path_type, args.paths_per_geometry
        )
    )
    handle.attrs["loading_mode"] = args.loading_mode
    handle.attrs["path_type"] = args.path_type
    handle.attrs["paths_per_geometry"] = args.paths_per_geometry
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
    for geometry_index, (geometry_id, geometry) in enumerate(geometries.items()):
        for path_index in range(args.paths_per_geometry):
            seed = args.seed + 100_000 + geometry_index * 10_000 + path_index
            schedule = make_load_path(
                args.path_type, np.random.default_rng(seed), args.steps
            )
            if args.loading_mode == "force":
                schedule = schedule * args.force_scale
            load_path_id = "path_{:04d}".format(path_index)
            for law_id, law_name in enumerate(LAW_NAMES):
                metadata = {
                    "trajectory_id": "{}__{}__{}__{}".format(
                        geometry_id, load_path_id, args.path_type, law_name
                    ),
                    "geometry_id": geometry_id,
                    "split": "dataset",
                    "path_type": args.path_type,
                    "load_path_id": load_path_id,
                    "load_path_index": path_index,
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


def _timing_output_path(output, args):
    if args.timing_output:
        return Path(args.timing_output)
    return output.with_name("{}_timing.json".format(output.stem))


def _write_timing_json(path, args, output, total_wall_seconds, timings, failures):
    successful_seconds = [item["elapsed_seconds"] for item in timings]
    failure_seconds = [
        item["elapsed_seconds"]
        for item in failures
        if item.get("elapsed_seconds") is not None
    ]
    summary = {
        "hdf5_output": str(output),
        "total_requested_fem": len(timings) + len(failures),
        "successful_fem": len(timings),
        "failed_fem": len(failures),
        "total_wall_seconds": total_wall_seconds,
        "total_successful_fem_solve_seconds": sum(successful_seconds),
        "average_seconds_per_successful_fem": (
            sum(successful_seconds) / len(successful_seconds)
            if successful_seconds
            else None
        ),
        "min_seconds_per_successful_fem": (
            min(successful_seconds) if successful_seconds else None
        ),
        "max_seconds_per_successful_fem": (
            max(successful_seconds) if successful_seconds else None
        ),
        "total_failed_fem_solve_seconds": sum(failure_seconds),
        "config": vars(args),
        "timings": timings,
        "failures": failures,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)
        file.write("\n")


def generate(args):
    generation_started = time.perf_counter()
    output = Path(
        args.output
        or "data/{}_{}_plasticity.h5".format(args.loading_mode, args.path_type)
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
    timings = []
    with _create_file(output, mesh, material, args, geometries) as handle:
        if args.workers <= 1:
            for index, input_task in enumerate(tasks, start=1):
                try:
                    metadata, schedule, result, elapsed_seconds = _solve_task(
                        input_task
                    )
                    _write_result(handle, metadata, schedule, result)
                    timings.append(
                        {
                            "index": index,
                            "trajectory_id": metadata["trajectory_id"],
                            "geometry_id": metadata["geometry_id"],
                            "load_path_id": metadata["load_path_id"],
                            "elapsed_seconds": elapsed_seconds,
                        }
                    )
                    print(
                        "[{}/{}] {} ({:.3f}s)".format(
                            index,
                            len(tasks),
                            metadata["trajectory_id"],
                            elapsed_seconds,
                        ),
                        flush=True,
                    )
                except SolveTaskError as exc:
                    failures.append(
                        {
                            "index": index,
                            "trajectory_id": exc.metadata["trajectory_id"],
                            "geometry_id": exc.metadata["geometry_id"],
                            "load_path_id": exc.metadata["load_path_id"],
                            "elapsed_seconds": exc.elapsed_seconds,
                            "error": exc.error_repr,
                        }
                    )
                    print(
                        "[failed] task {} after {:.3f}s: {}".format(
                            index, exc.elapsed_seconds, exc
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
                    futures = {
                        executor.submit(_solve_task, task): pending_index + offset + 1
                        for offset, task in enumerate(batch)
                    }
                    for future in as_completed(futures):
                        task_index = futures[future]
                        completed += 1
                        try:
                            metadata, schedule, result, elapsed_seconds = (
                                future.result()
                            )
                            _write_result(handle, metadata, schedule, result)
                            timings.append(
                                {
                                    "index": task_index,
                                    "trajectory_id": metadata["trajectory_id"],
                                    "geometry_id": metadata["geometry_id"],
                                    "load_path_id": metadata["load_path_id"],
                                    "elapsed_seconds": elapsed_seconds,
                                }
                            )
                            print(
                                "[{}/{}] {} ({:.3f}s)".format(
                                    completed,
                                    len(tasks),
                                    metadata["trajectory_id"],
                                    elapsed_seconds,
                                ),
                                flush=True,
                            )
                        except SolveTaskError as exc:
                            failures.append(
                                {
                                    "index": task_index,
                                    "trajectory_id": exc.metadata["trajectory_id"],
                                    "geometry_id": exc.metadata["geometry_id"],
                                    "load_path_id": exc.metadata["load_path_id"],
                                    "elapsed_seconds": exc.elapsed_seconds,
                                    "error": exc.error_repr,
                                }
                            )
                            print(
                                "[failed] task {} after {:.3f}s: {}".format(
                                    task_index, exc.elapsed_seconds, exc
                                ),
                                flush=True,
                            )
                        except Exception as exc:
                            failures.append(
                                {"index": task_index, "error": repr(exc)}
                            )
                            print("[failed] {}".format(exc), flush=True)
                    pending_index += len(batch)
        handle.attrs["failures_json"] = json.dumps(failures)
        handle.flush()
    total_wall_seconds = time.perf_counter() - generation_started
    timing_output = _timing_output_path(output, args)
    _write_timing_json(
        timing_output,
        args,
        output,
        total_wall_seconds,
        timings,
        failures,
    )
    print("Saved {} trajectories to {}".format(len(tasks) - len(failures), output))
    print("Saved FEM timing summary to {}".format(timing_output))
    if failures:
        print("{} trajectories failed; details are stored in the file.".format(len(failures)))


def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate FEM trajectories for Transolver-PINO."
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Defaults to data/<loading-mode>_<path-type>_plasticity.h5.",
    )
    parser.add_argument(
        "--timing-output",
        default=None,
        help="Defaults to <output-stem>_timing.json next to the HDF5 output.",
    )
    parser.add_argument("--nx", type=int, default=100)
    parser.add_argument("--ny", type=int, default=100)
    parser.add_argument("--length", type=float, default=4.0)
    parser.add_argument("--height", type=float, default=4.0)
    parser.add_argument(
        "--geometry-type",
        choices=("quarter_circle", "circle", "grf"),
        default="grf",
    )
    parser.add_argument("--hole-radius", type=float, default=0.65)
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--geometries", type=int, default=1)
    parser.add_argument("--paths-per-geometry", type=int, default=1000)
    parser.add_argument(
        "--path-type",
        choices=("nonproportional", "loading_unloading", "cycling"),
        default="nonproportional",
        help="Choose one load-path scenario per generated dataset.",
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
