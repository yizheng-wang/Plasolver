"""Compare FEM, DEM, and Plasolver fields on the 100-resolution data case.

Produces three 1x4 figures (one per method):
  |U|, von Mises stress, equivalent plastic strain, von Mises back stress.

Computed results are cached under --output-dir. On later runs the script
loads existing result files first and only recomputes when they are missing
or a --force-rerun-* flag is set.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

from data import TrajectoryStore
from evaluate import (
    NATURE_DPI,
    NATURE_FIELD_CMAP,
    _add_colorbar,
    _plot_element_field,
    _plot_nodal_field,
    _positive_range,
    _save_figure,
    mises,
    model_from_config,
    predict,
)
from mechanics import Material
from physics import IncrementalPlasticity

ROOT = Path(__file__).resolve().parent
DEFAULT_DATA = ROOT / "data" / "100" / "displacement_loading_unloading_plasticity.h5"
DEFAULT_CHECKPOINT = (
    ROOT
    / "runs"
    / "transolver_pino_material_nodes"
    / "100"
    / "displacement_loading_unloading_plasticity"
    / "checkpoint_best.pt"
)
DEFAULT_DEM_DIR = ROOT / "dem" / "Example_data100_biaxial"
DEFAULT_OUTPUT = ROOT / "runs" / "method_field_comparison_100"

FIELD_SPECS = (
    ("Absolute Displacement", "displacement_magnitude"),
    ("Von Mises Elastic Stress", "von_mises_stress"),
    ("Equivalent Plastic Strain", "peeq"),
    ("Von Mises Back Stress", "back_stress_mises"),
)
FEM_FIELD_KEYS = (
    "displacement",
    "stress",
    "plastic_strain",
    "peeq",
    "back_stress",
    "reaction",
)
PLASOLVER_FIELD_KEYS = FEM_FIELD_KEYS


def result_paths(output_dir):
    output_dir = Path(output_dir)
    return {
        "dir": output_dir,
        "mesh": output_dir / "mesh.npz",
        "schedule": output_dir / "load_schedule.npy",
        "fem": output_dir / "fem_fields.npz",
        "plasolver": output_dir / "plasolver_prediction.npz",
        "dem": output_dir / "dem_fields.npz",
        "meta": output_dir / "cache_meta.json",
    }


def schedule_fingerprint(schedule):
    schedule = np.asarray(schedule, dtype=np.float64)
    return {
        "shape": list(schedule.shape),
        "sha1": hashlib.sha1(np.ascontiguousarray(schedule).tobytes()).hexdigest(),
    }


def write_cache_meta(path, data_path, trajectory_id, checkpoint=None, schedule=None):
    path = Path(path)
    existing = read_cache_meta(path) or {}
    if checkpoint is None:
        checkpoint = existing.get("checkpoint")
    payload = {
        "data": str(Path(data_path).resolve()),
        "trajectory_id": str(trajectory_id),
        "checkpoint": None if checkpoint is None else str(Path(checkpoint).resolve()),
        "schedule": existing.get("schedule")
        if schedule is None
        else schedule_fingerprint(schedule),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")


def read_cache_meta(path):
    path = Path(path)
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def cache_matches(meta, data_path, trajectory_id, checkpoint=None, schedule=None):
    if meta is None:
        return False
    if str(meta.get("trajectory_id", "")) != str(trajectory_id):
        return False
    if str(Path(meta.get("data", "")).resolve()) != str(Path(data_path).resolve()):
        return False
    if schedule is not None:
        cached = meta.get("schedule")
        if cached != schedule_fingerprint(schedule):
            return False
    if checkpoint is not None:
        cached_checkpoint = meta.get("checkpoint")
        if cached_checkpoint is None:
            return False
        if str(Path(cached_checkpoint).resolve()) != str(Path(checkpoint).resolve()):
            return False
    return True


def write_inp(path, points, cells):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as handle:
        handle.write("*Node\n")
        for index, point in enumerate(points, start=1):
            handle.write("{}, {:.16g}, {:.16g}\n".format(index, point[0], point[1]))
        handle.write("*Element, type=CPE4\n")
        for index, conn in enumerate(cells, start=1):
            handle.write(
                "{}, {}\n".format(index, ", ".join(str(int(node) + 1) for node in conn))
            )


def compact_active_mesh(coordinates, connectivity, element_mask):
    active_cells = connectivity[np.asarray(element_mask, dtype=bool)]
    used = np.unique(active_cells.ravel())
    remap = -np.ones(len(coordinates), dtype=np.int64)
    remap[used] = np.arange(len(used), dtype=np.int64)
    return coordinates[used], remap[active_cells]


def export_dem_inputs(store, record, dem_dir):
    dem_dir = Path(dem_dir)
    dem_dir.mkdir(parents=True, exist_ok=True)
    geometry = store.geometry(record.geometry_id)
    points, cells = compact_active_mesh(
        store.mesh["coordinates"],
        store.mesh["connectivity"],
        geometry["element_mask"],
    )
    write_inp(dem_dir / "Hole.inp", points, cells)
    fem = store.fem_fields(record)
    schedule = np.asarray(
        fem.get("load_schedule", fem.get("displacement_schedule")),
        dtype=np.float64,
    )
    schedule_path = dem_dir / "disp_schedule.npy"
    previous_schedule = None
    if schedule_path.exists():
        previous_schedule = np.asarray(np.load(schedule_path), dtype=np.float64)
    np.save(schedule_path, schedule)
    np.savez(
        dem_dir / "mesh_compact.npz",
        points=points,
        cells=cells,
        n_points=np.asarray(len(points)),
        n_cells=np.asarray(len(cells)),
        n_schedule=np.asarray(len(schedule)),
    )
    with open(dem_dir / "trajectory_id.txt", "w", encoding="utf-8") as handle:
        handle.write(record.trajectory_id + "\n")
    schedule_unchanged = (
        previous_schedule is not None
        and schedule_fingerprint(previous_schedule) == schedule_fingerprint(schedule)
    )
    return schedule_path, points, cells, schedule, schedule_unchanged


def run_dem(dem_dir, schedule_path, args):
    dem_dir = Path(dem_dir)
    cmd = [
        sys.executable,
        str(ROOT / "dem" / "Plasticity_DEM_GPU.py"),
        "--base",
        str(dem_dir),
        "--disp-schedule-file",
        str(schedule_path),
        "--hardening",
        "mixed",
        "--isotropic-hardening-modulus",
        "500",
        "--kinematic-hardening-modulus",
        "500",
        "--neurons",
        str(args.dem_neurons),
        "--lbfgs-iterations",
        str(args.dem_lbfgs_iterations),
        "--no-reference",
    ]
    if args.resume_dem:
        cmd.append("--resume")
    if args.force_rerun_dem:
        cmd.append("--force-rerun")
    print("$ " + " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=str(ROOT / "dem"), check=True)


def dem_step_complete(dem_dir, step):
    dem_dir = Path(dem_dir)
    return (dem_dir / "Step{}Results.vtk".format(step)).exists() or (
        dem_dir / "Step{}Results.npz".format(step)
    ).exists()


def load_dem_step_raw(dem_dir, step):
    dem_dir = Path(dem_dir)
    vtk_path = dem_dir / "Step{}Results.vtk".format(step)
    npz_path = dem_dir / "Step{}Results.npz".format(step)
    if vtk_path.exists():
        import pyvista as pv

        grid = pv.read(str(vtk_path))
        points = np.asarray(grid.points)[:, :2]
        cells = np.asarray(grid.cells_dict[9], dtype=np.int64)
        displacement = np.column_stack(
            (np.asarray(grid.point_data["Ux"]), np.asarray(grid.point_data["Uy"]))
        )
        mises_stress = np.asarray(grid.cell_data["Mises"]).reshape(-1)
        peeq = np.asarray(grid.cell_data["PEEQ"]).reshape(-1)
        alpha = np.column_stack(
            [
                np.asarray(grid.cell_data[name])
                for name in ("Alpha11", "Alpha22", "Alpha33", "Alpha12")
            ]
        )
        return points, cells, displacement, mises_stress, peeq, alpha
    if not npz_path.exists():
        raise FileNotFoundError("Missing DEM result for step {}".format(step))
    data = np.load(npz_path)
    return (
        np.asarray(data["points"]),
        np.asarray(data["cells"], dtype=np.int64),
        np.asarray(data["U"]),
        np.asarray(data["mises"]).reshape(-1),
        np.asarray(data["peeq"]).reshape(-1),
        np.asarray(data["alpha"]),
    )


def build_dem_cache(dem_dir, n_steps, cache_path):
    dem_dir = Path(dem_dir)
    cache_path = Path(cache_path)
    points, cells, u0, m0, p0, a0 = load_dem_step_raw(dem_dir, 1)
    displacement = np.zeros((n_steps + 1, len(points), 2), dtype=np.float64)
    von_mises = np.zeros((n_steps + 1, len(cells)), dtype=np.float64)
    peeq = np.zeros((n_steps + 1, len(cells)), dtype=np.float64)
    back_stress = np.zeros((n_steps + 1, len(cells), 4), dtype=np.float64)
    for step in range(1, n_steps + 1):
        step_points, step_cells, u, m, p, alpha = load_dem_step_raw(dem_dir, step)
        if step_points.shape != points.shape or not np.array_equal(step_cells, cells):
            raise RuntimeError("DEM mesh changed between steps; cannot build cache.")
        displacement[step] = u
        von_mises[step] = m
        peeq[step] = p
        back_stress[step] = alpha
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_path,
        coordinates=points,
        connectivity=cells,
        displacement=displacement,
        von_mises_stress=von_mises,
        peeq=peeq,
        back_stress=back_stress,
        n_steps=np.asarray(n_steps),
    )
    print("Saved DEM cache {}".format(cache_path), flush=True)
    return cache_path


def load_dem_cache(cache_path):
    data = np.load(cache_path)
    return {
        "coordinates": np.asarray(data["coordinates"]),
        "connectivity": np.asarray(data["connectivity"]),
        "displacement": np.asarray(data["displacement"]),
        "von_mises_stress": np.asarray(data["von_mises_stress"]),
        "peeq": np.asarray(data["peeq"]),
        "back_stress": np.asarray(data["back_stress"]),
        "n_steps": int(np.asarray(data["n_steps"])),
    }


def dem_pack_from_cache(cache, step):
    coordinates = cache["coordinates"]
    connectivity = cache["connectivity"]
    alpha = cache["back_stress"][step]
    return {
        "coordinates": coordinates,
        "connectivity": connectivity,
        "element_mask": np.ones(len(connectivity), dtype=bool),
        "node_mask": np.ones(len(coordinates), dtype=bool),
        "displacement_magnitude": np.linalg.norm(cache["displacement"][step], axis=-1),
        "von_mises_stress": cache["von_mises_stress"][step],
        "peeq": cache["peeq"][step],
        "back_stress_mises": mises(alpha),
    }


def load_dem_fields(dem_dir, step):
    points, cells, displacement, mises_stress, peeq, alpha = load_dem_step_raw(
        dem_dir, step
    )
    return {
        "coordinates": points,
        "connectivity": cells,
        "element_mask": np.ones(len(cells), dtype=bool),
        "node_mask": np.ones(len(points), dtype=bool),
        "displacement_magnitude": np.linalg.norm(displacement, axis=-1),
        "von_mises_stress": mises_stress,
        "peeq": peeq,
        "back_stress_mises": mises(alpha),
    }


def predict_plasolver(store, record, checkpoint_path, device):
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model = model_from_config(checkpoint["model_config"]).to(device)
    model.load_state_dict(checkpoint["model_state"])
    material = Material(**checkpoint["material"])
    physics = IncrementalPlasticity(
        store.mesh,
        material,
        checkpoint.get("length", 4.0),
        checkpoint.get("height", 4.0),
    ).to(device)
    batch = store.physics_batch([record], device)
    prediction = predict(
        model,
        physics,
        batch,
        checkpoint.get("displacement_mode") or "incremental",
        checkpoint.get("boundary_ansatz", "distance"),
        checkpoint.get("loading_mode", getattr(store, "loading_mode", "displacement")),
    )
    return prediction


def save_field_npz(path, fields, keys):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {key: np.asarray(fields[key]) for key in keys if key in fields}
    np.savez_compressed(path, **payload)
    print("Saved {}".format(path), flush=True)


def load_field_npz(path, keys=None):
    data = np.load(path)
    if keys is None:
        return {key: np.asarray(data[key]) for key in data.files}
    return {key: np.asarray(data[key]) for key in keys if key in data.files}


def save_mesh_cache(path, store, geometry, trajectory_id):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        coordinates=np.asarray(store.mesh["coordinates"]),
        connectivity=np.asarray(store.mesh["connectivity"]),
        element_mask=np.asarray(geometry["element_mask"], dtype=bool),
        node_mask=np.asarray(geometry["node_mask"], dtype=bool),
        trajectory_id=np.asarray(trajectory_id),
    )
    print("Saved {}".format(path), flush=True)


def load_mesh_cache(path):
    data = np.load(path, allow_pickle=True)
    return {
        "coordinates": np.asarray(data["coordinates"]),
        "connectivity": np.asarray(data["connectivity"]),
        "element_mask": np.asarray(data["element_mask"], dtype=bool),
        "node_mask": np.asarray(data["node_mask"], dtype=bool),
        "trajectory_id": str(np.asarray(data["trajectory_id"])),
    }


def packed_method_fields(coordinates, connectivity, element_mask, node_mask, fields, step):
    displacement = np.asarray(fields["displacement"][step])
    stress = np.asarray(fields["stress"][step])
    peeq = np.asarray(fields["peeq"][step])
    back_stress = np.asarray(fields["back_stress"][step])
    return {
        "coordinates": coordinates,
        "connectivity": connectivity,
        "element_mask": element_mask,
        "node_mask": node_mask,
        "displacement_magnitude": np.linalg.norm(displacement, axis=-1),
        "von_mises_stress": mises(stress).mean(axis=-1),
        "peeq": peeq.mean(axis=-1),
        "back_stress_mises": mises(back_stress).mean(axis=-1),
    }


def plot_method_row(output_path, title, packed, shared_ranges=None):
    figure, axes = plt.subplots(
        1,
        4,
        figsize=(10.8, 2.55),
        constrained_layout=True,
    )
    figure.set_constrained_layout_pads(w_pad=0.02, h_pad=0.02, wspace=0.03, hspace=0.02)
    nodal_keys = {"displacement_magnitude"}
    for axis, (label, key) in zip(axes, FIELD_SPECS):
        values = np.asarray(packed[key])
        mask = packed["node_mask"] if key in nodal_keys else packed["element_mask"]
        if shared_ranges is not None and key in shared_ranges:
            value_range = shared_ranges[key]
        else:
            value_range = _positive_range(values[mask])
        if key in nodal_keys:
            image = _plot_nodal_field(
                axis,
                packed["coordinates"],
                packed["connectivity"],
                packed["element_mask"],
                values,
                label,
                value_range,
                NATURE_FIELD_CMAP,
            )
        else:
            image = _plot_element_field(
                axis,
                packed["coordinates"],
                packed["connectivity"],
                packed["element_mask"],
                values,
                label,
                value_range,
                NATURE_FIELD_CMAP,
            )
        axis.set_title(label, fontsize=12.0, pad=4)
        _add_colorbar(figure, image, axis, tick_labelsize=10.0)
    # figure.suptitle(title, fontsize=10, y=1.04)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    _save_figure(figure, output_path.with_suffix(".png"), dpi=NATURE_DPI)
    figure.savefig(output_path.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    figure.savefig(output_path.with_suffix(".svg"), bbox_inches="tight", facecolor="white")
    plt.close(figure)
    print("Saved {}".format(output_path.with_suffix(".png")))


def shared_ranges_from_packs(packs):
    ranges = {}
    for _, key in FIELD_SPECS:
        nodal = key == "displacement_magnitude"
        values = []
        for pack in packs:
            mask = pack["node_mask"] if nodal else pack["element_mask"]
            values.append(np.asarray(pack[key])[mask])
        ranges[key] = _positive_range(*values)
    return ranges


def ensure_fem_cache(paths, store, record, geometry, force):
    meta = read_cache_meta(paths["meta"])
    if (
        not force
        and paths["fem"].exists()
        and paths["mesh"].exists()
        and paths["schedule"].exists()
    ):
        schedule = np.load(paths["schedule"])
        if cache_matches(meta, store.path, record.trajectory_id, schedule=schedule):
            print("Loading FEM cache from {}".format(paths["fem"]), flush=True)
            fem = load_field_npz(paths["fem"], FEM_FIELD_KEYS)
            mesh = load_mesh_cache(paths["mesh"])
            return fem, mesh, schedule

    print("Reading FEM fields from {}".format(store.path), flush=True)
    fem = store.fem_fields(record)
    schedule = np.asarray(
        fem.get("load_schedule", fem.get("displacement_schedule")),
        dtype=np.float64,
    )
    save_field_npz(paths["fem"], fem, FEM_FIELD_KEYS)
    save_mesh_cache(paths["mesh"], store, geometry, record.trajectory_id)
    np.save(paths["schedule"], schedule)
    print("Saved {}".format(paths["schedule"]), flush=True)
    write_cache_meta(
        paths["meta"], store.path, record.trajectory_id, schedule=schedule
    )
    mesh = {
        "coordinates": np.asarray(store.mesh["coordinates"]),
        "connectivity": np.asarray(store.mesh["connectivity"]),
        "element_mask": np.asarray(geometry["element_mask"], dtype=bool),
        "node_mask": np.asarray(geometry["node_mask"], dtype=bool),
        "trajectory_id": record.trajectory_id,
    }
    return fem, mesh, schedule


def ensure_plasolver_cache(
    paths, store, record, checkpoint, device, force, skip, schedule
):
    meta = read_cache_meta(paths["meta"])
    usable = paths["plasolver"].exists() and cache_matches(
        meta,
        store.path,
        record.trajectory_id,
        checkpoint=checkpoint,
        schedule=schedule,
    )
    if skip:
        if usable:
            print("Loading Plasolver cache from {}".format(paths["plasolver"]), flush=True)
            return load_field_npz(paths["plasolver"], PLASOLVER_FIELD_KEYS)
        print("Plasolver skipped and matching cache missing.", flush=True)
        return None

    if usable and not force:
        print("Loading Plasolver cache from {}".format(paths["plasolver"]), flush=True)
        return load_field_npz(paths["plasolver"], PLASOLVER_FIELD_KEYS)

    print("Running Plasolver prediction...", flush=True)
    prediction = predict_plasolver(store, record, checkpoint, device)
    save_field_npz(paths["plasolver"], prediction, PLASOLVER_FIELD_KEYS)
    write_cache_meta(
        paths["meta"],
        store.path,
        record.trajectory_id,
        checkpoint=checkpoint,
        schedule=schedule,
    )
    return prediction


def ensure_dem_cache(
    paths, dem_dir, schedule, args, store_path, trajectory_id, dem_schedule_unchanged
):
    n_steps = len(schedule) - 1
    meta = read_cache_meta(paths["meta"])
    dem_usable = (
        paths["dem"].exists()
        and cache_matches(
            meta, store_path, trajectory_id, schedule=schedule
        )
        and not args.force_rerun_dem
    )
    raw_usable = dem_step_complete(dem_dir, n_steps) and dem_schedule_unchanged

    if args.skip_dem:
        if dem_usable:
            print("Loading DEM cache from {}".format(paths["dem"]), flush=True)
            return load_dem_cache(paths["dem"])
        if raw_usable:
            print("Building DEM cache from existing step files...", flush=True)
            build_dem_cache(dem_dir, n_steps, paths["dem"])
            write_cache_meta(
                paths["meta"], store_path, trajectory_id, schedule=schedule
            )
            return load_dem_cache(paths["dem"])
        print("DEM skipped and matching cache missing.", flush=True)
        return None

    need_solve = args.force_rerun_dem or not raw_usable
    if need_solve:
        schedule_path = Path(dem_dir) / "disp_schedule.npy"
        run_dem(dem_dir, schedule_path, args)
        if paths["dem"].exists():
            paths["dem"].unlink()
        dem_usable = False

    if dem_usable:
        print("Loading DEM cache from {}".format(paths["dem"]), flush=True)
        return load_dem_cache(paths["dem"])

    if not dem_step_complete(dem_dir, n_steps):
        raise RuntimeError(
            "DEM final step {} missing in {}".format(n_steps, dem_dir)
        )
    print("Building DEM cache from step VTK/NPZ files...", flush=True)
    build_dem_cache(dem_dir, n_steps, paths["dem"])
    write_cache_meta(paths["meta"], store_path, trajectory_id, schedule=schedule)
    return load_dem_cache(paths["dem"])


def parse_args():
    parser = argparse.ArgumentParser(
        description="FEM / DEM / Plasolver 1x4 field comparison on data/100."
    )
    parser.add_argument("--data", default=str(DEFAULT_DATA))
    parser.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))
    parser.add_argument("--dem-dir", default=str(DEFAULT_DEM_DIR))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--step", type=int, default=20, help="Load step to plot (1..n).")
    parser.add_argument("--skip-dem", action="store_true")
    parser.add_argument("--skip-plasolver", action="store_true")
    parser.add_argument("--resume-dem", action="store_true")
    parser.add_argument(
        "--force-rerun-dem",
        action="store_true",
        help="Ignore DEM cache/VTK and rerun the DEM solve.",
    )
    parser.add_argument(
        "--force-rerun-plasolver",
        action="store_true",
        help="Ignore Plasolver cache and rerun prediction.",
    )
    parser.add_argument(
        "--force-rerun-fem-cache",
        action="store_true",
        help="Rebuild FEM/mesh/schedule caches from the HDF5 data file.",
    )
    parser.add_argument("--dem-neurons", type=int, default=40)
    parser.add_argument("--dem-lbfgs-iterations", type=int, default=20)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument(
        "--independent-colorbar",
        action="store_true",
        help="Use per-method color limits instead of shared FEM/DEM/Plasolver limits.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device(
        "cpu" if args.cpu or not torch.cuda.is_available() else "cuda"
    )
    paths = result_paths(args.output_dir)
    paths["dir"].mkdir(parents=True, exist_ok=True)

    store = TrajectoryStore(args.data)
    if not store.records:
        raise RuntimeError("No trajectories found in {}".format(args.data))
    record = store.records[0]
    geometry = store.geometry(record.geometry_id)
    print("Trajectory:", record.trajectory_id, flush=True)

    # Keep DEM inputs in sync; cheap and needed if DEM must run.
    _, _, _, _, dem_schedule_unchanged = export_dem_inputs(
        store, record, args.dem_dir
    )

    fem, mesh, schedule = ensure_fem_cache(
        paths, store, record, geometry, args.force_rerun_fem_cache
    )
    if args.step <= 0 or args.step >= len(schedule):
        raise ValueError(
            "--step must be in 1..{}, got {}".format(len(schedule) - 1, args.step)
        )

    prediction = ensure_plasolver_cache(
        paths,
        store,
        record,
        args.checkpoint,
        device,
        args.force_rerun_plasolver,
        args.skip_plasolver,
        schedule,
    )
    dem_cache = ensure_dem_cache(
        paths,
        args.dem_dir,
        schedule,
        args,
        store.path,
        record.trajectory_id,
        dem_schedule_unchanged,
    )

    fem_pack = packed_method_fields(
        mesh["coordinates"],
        mesh["connectivity"],
        mesh["element_mask"],
        mesh["node_mask"],
        fem,
        args.step,
    )
    plasolver_pack = None
    if prediction is not None:
        plasolver_pack = packed_method_fields(
            mesh["coordinates"],
            mesh["connectivity"],
            mesh["element_mask"],
            mesh["node_mask"],
            prediction,
            args.step,
        )
    dem_pack = None
    if dem_cache is not None:
        if args.step > dem_cache["n_steps"]:
            raise ValueError(
                "DEM cache only has {} steps; requested {}.".format(
                    dem_cache["n_steps"], args.step
                )
            )
        dem_pack = dem_pack_from_cache(dem_cache, args.step)

    packs = [pack for pack in (fem_pack, dem_pack, plasolver_pack) if pack is not None]
    ranges = None if args.independent_colorbar else shared_ranges_from_packs(packs)
    applied = schedule[args.step]
    suffix = "step_{:04d}".format(args.step)
    output_dir = paths["dir"]

    plot_method_row(
        output_dir / "fem_{}".format(suffix),
        "FEM  |  step {}, applied = ({:.4g}, {:.4g})".format(
            args.step, float(applied[0]), float(applied[1])
        ),
        fem_pack,
        ranges,
    )
    if dem_pack is not None:
        plot_method_row(
            output_dir / "dem_{}".format(suffix),
            "DEM  |  step {}, applied = ({:.4g}, {:.4g})".format(
                args.step, float(applied[0]), float(applied[1])
            ),
            dem_pack,
            ranges,
        )
    if plasolver_pack is not None:
        plot_method_row(
            output_dir / "plasolver_{}".format(suffix),
            "Plasolver  |  step {}, applied = ({:.4g}, {:.4g})".format(
                args.step, float(applied[0]), float(applied[1])
            ),
            plasolver_pack,
            ranges,
        )
    print("Done. Results/figures in {}".format(output_dir), flush=True)
    print(
        "Caches: fem={}, plasolver={}, dem={}".format(
            paths["fem"].name, paths["plasolver"].name, paths["dem"].name
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
