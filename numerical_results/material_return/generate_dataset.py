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
        make_background_mesh,
        make_load_path,
        sample_material_fields,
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
        sample_material_fields,
    )
    from mechanics import Material

LAW_NAMES = ("mixed",)
PATH_TYPES = (
    "nonproportional",
    "loading_unloading",
    "cycling",
    "open_cycling",
)
MATERIAL_FIELD_KEYS = (
    "young",
    "poisson",
    "isotropic_hardening",
    "kinematic_hardening",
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


def _material_payload(material_fields, args):
    payload = {
        key: np.asarray(material_fields[key], dtype=np.float64)
        for key in MATERIAL_FIELD_KEYS
    }
    payload["yield_stress"] = float(material_fields["yield_stress"])
    payload["hardening_model"] = args.hardening_model
    payload["saturation_rate"] = float(args.saturation_rate)
    payload["return_mapping_iterations"] = int(args.return_mapping_iterations)
    return payload


def _solve_task(task):
    mesh = MeshData(**task["mesh"])
    material_kwargs = {
        key: value
        for key, value in task["material"].items()
        if key in Material.__dataclass_fields__
    }
    material = Material(**material_kwargs)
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


def _create_file(path, mesh, base_material, args, geometries):
    handle = h5py.File(path, "w")
    handle.attrs["format_version"] = 9
    handle.attrs["description"] = (
        "Quarter circular-hole quadrilateral mixed-hardening "
        "({} isotropic + linear kinematic) variable-slope "
        "biaxial {} {} trajectories with GRF material fields".format(
            args.hardening_model, args.loading_mode, args.path_type
        )
    )
    handle.attrs["loading_mode"] = args.loading_mode
    handle.attrs["path_type"] = args.path_type
    handle.attrs["config_json"] = json.dumps(vars(args), default=str)
    material_group = handle.create_group("material")
    for key, value in base_material.items():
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
        material_group = group.create_group("material")
        fields = item["material"]
        for key in MATERIAL_FIELD_KEYS:
            _write_array(material_group, key, fields[key])
        material_group.attrs["yield_stress"] = float(fields["yield_stress"])
        material_group.attrs["hardening_model"] = args.hardening_model
        material_group.attrs["saturation_rate"] = float(args.saturation_rate)
        material_group.attrs["return_mapping_iterations"] = int(
            args.return_mapping_iterations
        )
        if "seeds" in fields:
            for key, seed in fields["seeds"].items():
                material_group.attrs["seed_{}".format(key)] = int(seed)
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
            geometry = build_grf_geometry(
                mesh,
                rng,
                args.length,
                args.height,
                args.grf_alpha,
                args.grf_tau,
                args.hole_frac,
            )
        geometry["material"] = sample_material_fields(
            mesh,
            rng,
            young=args.young,
            poisson=args.poisson,
            yield_stress=args.yield_stress,
            isotropic_hardening=args.isotropic_hardening,
            kinematic_hardening=args.kinematic_hardening,
            alpha=args.material_grf_alpha,
            tau=args.material_grf_tau,
            young_rel_std=args.young_rel_std,
            poisson_std=args.poisson_std,
            isotropic_hardening_rel_std=args.isotropic_hardening_rel_std,
            kinematic_hardening_rel_std=args.kinematic_hardening_rel_std,
        )
        geometry["split"] = "dataset"
        geometries[geometry_id] = geometry
    return geometries


def _make_tasks(mesh, geometries, args):
    tasks = []
    payload = _mesh_payload(mesh)
    path_types = PATH_TYPES if args.path_type == "all" else (args.path_type,)
    for geometry_index, (geometry_id, geometry) in enumerate(geometries.items()):
        material = _material_payload(geometry["material"], args)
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
                        "hardening_model": args.hardening_model,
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
                            "material": material,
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
    base_material = {
        "young": args.young,
        "poisson": args.poisson,
        "yield_stress": args.yield_stress,
        # Nonlinear Voce: Q in sigma_y = sigma_y0 + Q*(1-exp(-b*peeq))
        "isotropic_hardening": args.isotropic_hardening,
        "kinematic_hardening": args.kinematic_hardening,
        "hardening_model": args.hardening_model,
        "saturation_rate": args.saturation_rate,
        "return_mapping_iterations": args.return_mapping_iterations,
    }
    geometries = _make_geometries(mesh, args)
    tasks = _make_tasks(mesh, geometries, args)
    failures = []
    with _create_file(output, mesh, base_material, args, geometries) as handle:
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
        default="grf",
    )
    parser.add_argument("--hole-radius", type=float, default=0.65)
    parser.add_argument("--grf-alpha", type=float, default=10.0)
    parser.add_argument("--grf-tau", type=float, default=7.0)
    parser.add_argument("--hole-frac", type=float, default=0.12)
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--geometries", type=int, default=100)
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
    parser.add_argument(
        "--isotropic-hardening",
        type=float,
        default=500.0,
        help=(
            "Linear H_iso, or Voce saturation stress Q for nonlinear isotropic "
            "hardening: sigma_y = sigma_y0 + Q*(1-exp(-b*peeq))."
        ),
    )
    parser.add_argument("--kinematic-hardening", type=float, default=500.0)
    parser.add_argument(
        "--hardening-model",
        choices=("linear", "nonlinear"),
        default="nonlinear",
        help="Isotropic hardening model. Nonlinear uses Newton return mapping.",
    )
    parser.add_argument(
        "--saturation-rate",
        type=float,
        default=1.0,
        help="Voce rate b in sigma_y = sigma_y0 + Q*(1-exp(-b*peeq)).",
    )
    parser.add_argument(
        "--return-mapping-iterations",
        type=int,
        default=20,
        help="Local Newton iterations for nonlinear isotropic return mapping.",
    )
    parser.add_argument(
        "--material-grf-alpha",
        type=float,
        default=10.0,
        help="Smoothness parameter for material Gaussian random fields.",
    )
    parser.add_argument(
        "--material-grf-tau",
        type=float,
        default=7.0,
        help="Correlation-length parameter for material Gaussian random fields.",
    )
    parser.add_argument(
        "--young-rel-std",
        type=float,
        default=0.1,
        help="Relative GRF amplitude for Young's modulus: E0*(1+std*Z).",
    )
    parser.add_argument(
        "--poisson-std",
        type=float,
        default=0.05,
        help="Absolute GRF amplitude for Poisson's ratio: nu0+std*Z, clipped to [0.05, 0.45].",
    )
    parser.add_argument(
        "--isotropic-hardening-rel-std",
        type=float,
        default=0.1,
        help=(
            "Relative GRF amplitude for isotropic hardening: H_iso (linear) "
            "or Voce saturation stress Q (nonlinear)."
        ),
    )
    parser.add_argument(
        "--kinematic-hardening-rel-std",
        type=float,
        default=0.1,
        help="Relative GRF amplitude for kinematic hardening modulus.",
    )
    parser.add_argument("--max-iterations", type=int, default=25)
    parser.add_argument("--max-substep-depth", type=int, default=5)
    parser.add_argument("--tolerance", type=float, default=1e-7)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.paths_per_geometry < 1:
        raise ValueError("--paths-per-geometry must be at least 1.")
    return args


if __name__ == "__main__":
    generate(parse_args())
