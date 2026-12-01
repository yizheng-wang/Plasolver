"""Refine neural-operator displacements with Newton FEM iterations.

The script compares two initial guesses at every loading step:

* neural: the neural-operator displacement at the target load step;
* fem: a zero-displacement initial guess at every load step.

For this labeled benchmark, convergence is determined only by relative
displacement error against the saved FEM solution.
"""

import argparse
import csv
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
from matplotlib.collections import PolyCollection
import numpy as np
import torch

if __package__:
    from .data import TrajectoryStore
    from .evaluate import model_from_config, predict, relative_l2
    from .fem import (
        FemState,
        _newton_force_step,
        _newton_step,
    )
    from .geometry import MeshData
    from .mechanics import Material
    from .physics import IncrementalPlasticity
else:
    from data import TrajectoryStore
    from evaluate import model_from_config, predict, relative_l2
    from fem import (
        FemState,
        _newton_force_step,
        _newton_step,
    )
    from geometry import MeshData
    from mechanics import Material
    from physics import IncrementalPlasticity


def select_record(store, trajectory_id, record_index):
    if trajectory_id:
        for record in store.records:
            if record.trajectory_id == trajectory_id:
                return record
        raise ValueError("Trajectory was not found: {}".format(trajectory_id))
    if record_index < 0 or record_index >= len(store.records):
        raise IndexError(
            "--record-index {} is outside [0, {}].".format(
                record_index,
                len(store.records) - 1,
            )
        )
    return store.records[record_index]


def predict_trajectory(store, record, checkpoint_path, device):
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model = model_from_config(
        checkpoint["model_config"],
        state_dict=checkpoint["model_state"],
    ).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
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
        checkpoint.get("loading_mode", record.loading_mode),
    )
    return prediction, material, checkpoint


def direct_newton_solve(
    mesh,
    geometry,
    initial_u,
    previous_state,
    target_load,
    material,
    args,
    loading_mode,
    reference_displacement,
):
    solver = _newton_force_step if loading_mode == "force" else _newton_step
    if reference_displacement is None:
        raise ValueError(
            "--displacement-rel-tolerance requires a reference FEM displacement."
        )

    node_count = len(mesh.coordinates)
    node_mask = np.broadcast_to(
        geometry["node_mask"][:, None],
        (node_count, 2),
    )
    iterate = initial_u
    for iteration in range(1, args.max_iterations + 1):
        result = solver(
            mesh,
            geometry,
            iterate,
            previous_state,
            target_load,
            material,
            1,
            -1.0,
            args.length,
            args.height,
        )
        result["iterations"] = iteration
        if not np.all(np.isfinite(result["u"])):
            result["converged"] = False
            result["convergence_reason"] = "non_finite_update"
            return result
        relative_error = relative_l2(
            result["u"].reshape(-1, 2),
            reference_displacement,
            node_mask,
        )
        result["reference_displacement_rel_l2"] = relative_error
        if relative_error <= args.displacement_rel_tolerance:
            result["converged"] = True
            result["convergence_reason"] = "reference_displacement"
            return result
        iterate = result["u"]
    result["converged"] = False
    result["convergence_reason"] = "max_iterations"
    return result


def newton_from_initial_guess(
    mesh,
    geometry,
    previous_state,
    target_load,
    initial_u,
    material,
    args,
    loading_mode,
    reference_displacement,
):
    direct = direct_newton_solve(
        mesh,
        geometry,
        initial_u,
        previous_state,
        target_load,
        material,
        args,
        loading_mode,
        reference_displacement,
    )
    direct["substeps"] = 1
    direct["fallback"] = False
    return direct


def run_strategy(
    name,
    mesh,
    geometry,
    schedule,
    material,
    args,
    loading_mode,
    neural_displacement=None,
    neural_fields=None,
    reference_displacement=None,
):
    node_count = len(mesh.coordinates)
    element_count = len(mesh.connectivity)
    gauss_count = mesh.gauss_b.shape[1]
    steps = len(schedule) - 1
    initial_displacement = np.zeros(
        (steps + 1, node_count, 2),
        dtype=np.float64,
    )
    displacement = np.zeros((steps + 1, node_count, 2), dtype=np.float64)
    stress = np.zeros((steps + 1, element_count, gauss_count, 4), dtype=np.float64)
    initial_stress = np.zeros_like(stress)
    initial_plastic_strain = np.zeros_like(stress)
    plastic_strain = np.zeros_like(stress)
    peeq = np.zeros((steps + 1, element_count, gauss_count), dtype=np.float64)
    initial_peeq = np.zeros_like(peeq)
    initial_back_stress = np.zeros_like(stress)
    back_stress = np.zeros_like(stress)
    iterations = []
    elapsed_seconds = []
    initial_relative_errors = []
    refined_relative_errors = []
    fallback_count = 0
    u = np.zeros(2 * node_count, dtype=np.float64)
    state = FemState.zeros(element_count, gauss_count)
    node_mask = geometry["node_mask"]

    for step in range(steps):
        if name == "neural":
            initial_u = neural_displacement[step + 1].reshape(-1).astype(
                np.float64,
                copy=True,
            )
        else:
            initial_u = np.zeros_like(u)
        initial_displacement[step + 1] = initial_u.reshape(-1, 2)
        if name == "neural":
            initial_stress[step + 1] = neural_fields["stress"][step + 1]
            initial_plastic_strain[step + 1] = neural_fields["plastic_strain"][
                step + 1
            ]
            initial_peeq[step + 1] = neural_fields["peeq"][step + 1]
            initial_back_stress[step + 1] = neural_fields["back_stress"][step + 1]
        else:
            initial_stress[step + 1] = stress[step]
            initial_plastic_strain[step + 1] = state.plastic_strain
            initial_peeq[step + 1] = state.peeq
            initial_back_stress[step + 1] = state.back_stress
        initial_relative_error = None
        if reference_displacement is not None:
            initial_relative_error = relative_l2(
                initial_u.reshape(-1, 2),
                reference_displacement[step + 1],
                np.broadcast_to(node_mask[:, None], (node_count, 2)),
            )

        started = time.perf_counter()
        result = newton_from_initial_guess(
            mesh,
            geometry,
            state,
            schedule[step + 1],
            initial_u,
            material,
            args,
            loading_mode,
            reference_displacement[step + 1]
            if reference_displacement is not None
            else None,
        )
        elapsed = time.perf_counter() - started
        u = result["u"]
        state = result["state"]
        element_ids = result["element_ids"]
        displacement[step + 1] = u.reshape(-1, 2)
        stress[step + 1, element_ids] = result["stress"]
        plastic_strain[step + 1] = state.plastic_strain
        peeq[step + 1] = state.peeq
        back_stress[step + 1] = state.back_stress
        iterations.append(int(result["iterations"]))
        elapsed_seconds.append(float(elapsed))
        refined_relative_error = None
        if reference_displacement is not None:
            refined_relative_error = relative_l2(
                displacement[step + 1],
                reference_displacement[step + 1],
                np.broadcast_to(node_mask[:, None], (node_count, 2)),
            )
        initial_relative_errors.append(initial_relative_error)
        refined_relative_errors.append(refined_relative_error)
        fallback_count += int(result.get("fallback", False))
        error_text = ""
        if initial_relative_error is not None:
            error_text += ", initial_displacement_rel_l2={:.3e}".format(
                initial_relative_error
            )
        if refined_relative_error is not None:
            error_text += ", refined_displacement_rel_l2={:.3e}".format(
                refined_relative_error
            )
        status_text = (
            ""
            if result["converged"]
            else " (max iterations reached without convergence)"
        )
        print(
            "[{}] step {:02d}/{:02d}: iterations={}, substeps={}, residual={:.3e}{}{}".format(
                name,
                step + 1,
                steps,
                result["iterations"],
                result["substeps"],
                result["residual"],
                status_text,
                error_text,
            ),
            flush=True,
        )

    return {
        "initial_displacement": initial_displacement,
        "displacement": displacement,
        "initial_stress": initial_stress,
        "stress": stress,
        "initial_plastic_strain": initial_plastic_strain,
        "plastic_strain": plastic_strain,
        "initial_peeq": initial_peeq,
        "peeq": peeq,
        "initial_back_stress": initial_back_stress,
        "back_stress": back_stress,
        "iterations": np.asarray(iterations, dtype=np.int64),
        "elapsed_seconds": np.asarray(elapsed_seconds, dtype=np.float64),
        "initial_displacement_rel_l2": np.asarray(
            initial_relative_errors,
            dtype=np.float64,
        ),
        "refined_displacement_rel_l2": np.asarray(
            refined_relative_errors,
            dtype=np.float64,
        ),
        "fallback_count": fallback_count,
    }


def strategy_summary(result, reference_displacement, node_mask, statistics_steps):
    available_steps = len(result["iterations"])
    counted_steps = min(statistics_steps, available_steps)
    iterations = result["iterations"][:counted_steps]
    elapsed_seconds = result["elapsed_seconds"][:counted_steps]
    summary = {
        "statistics_step_count": int(counted_steps),
        "excluded_final_step_count": int(available_steps - counted_steps),
        "total_iterations": int(iterations.sum()),
        "mean_iterations": float(iterations.mean()),
        "total_seconds": float(elapsed_seconds.sum()),
        "mean_seconds": float(elapsed_seconds.mean()),
        "fallback_count": int(result["fallback_count"]),
    }
    if reference_displacement is not None:
        mask = np.broadcast_to(
            node_mask[None, :, None],
            result["displacement"].shape,
        )
        summary["refined_displacement_rel_l2"] = relative_l2(
            result["displacement"],
            reference_displacement,
            mask,
        )
    return summary


def write_step_table(path, results, statistics_steps):
    rows = []
    for name, result in results.items():
        for step, (iterations, seconds, initial_error, refined_error) in enumerate(
            zip(
                result["iterations"],
                result["elapsed_seconds"],
                result["initial_displacement_rel_l2"],
                result["refined_displacement_rel_l2"],
            ),
            start=1,
        ):
            rows.append(
                {
                    "strategy": name,
                    "step": step,
                    "included_in_summary": step <= statistics_steps,
                    "iterations": int(iterations),
                    "seconds": float(seconds),
                    "initial_displacement_rel_l2": float(initial_error),
                    "refined_displacement_rel_l2": float(refined_error),
                }
            )
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def active_triangles(connectivity, element_mask):
    active_connectivity = connectivity[element_mask]
    if active_connectivity.shape[1] == 3:
        return active_connectivity
    return np.concatenate(
        (
            active_connectivity[:, [0, 1, 2]],
            active_connectivity[:, [0, 2, 3]],
        ),
        axis=0,
    )


def voigt_magnitude(field):
    return np.sqrt(
        np.maximum(
            np.square(field[..., 0])
            + np.square(field[..., 1])
            + np.square(field[..., 2])
            + 2.0 * np.square(field[..., 3]),
            0.0,
        )
    )


def von_mises(field):
    mean_normal = field[..., :3].mean(axis=-1, keepdims=True)
    deviatoric = field.copy()
    deviatoric[..., :3] -= mean_normal
    return np.sqrt(
        np.maximum(
            1.5
            * (
                np.square(deviatoric[..., 0])
                + np.square(deviatoric[..., 1])
                + np.square(deviatoric[..., 2])
                + 2.0 * np.square(deviatoric[..., 3])
            ),
            0.0,
        )
    )


def style_field_axis(axis):
    axis.set_aspect("equal")
    axis.set_xticks([])
    axis.set_yticks([])
    for spine in axis.spines.values():
        spine.set_visible(False)


def plot_field_clouds(
    output_dir,
    strategy,
    result,
    reference_fields,
    mesh,
    geometry,
    requested_steps,
):
    """Plot initial, refined, and reference displacement/plasticity fields."""
    steps = sorted(
        {
            int(step)
            for step in requested_steps
            if 0 < int(step) < len(result["displacement"])
        }
    )
    if not steps:
        return

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "font.size": 8,
            "axes.titlesize": 9,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
        }
    )
    triangles = active_triangles(mesh.connectivity, geometry["element_mask"])
    triangulation = mtri.Triangulation(
        mesh.coordinates[:, 0],
        mesh.coordinates[:, 1],
        triangles,
    )
    active_nodes = geometry["node_mask"]
    active_elements = geometry["element_mask"]
    active_connectivity = mesh.connectivity[active_elements]
    plot_dir = output_dir / "field_plots" / strategy
    plot_dir.mkdir(parents=True, exist_ok=True)

    for step in steps:
        field_specs = (
            (
                "Displacement magnitude |u|",
                np.linalg.norm(result["initial_displacement"][step], axis=-1),
                np.linalg.norm(result["displacement"][step], axis=-1),
                np.linalg.norm(reference_fields["displacement"][step], axis=-1),
                active_nodes,
                True,
            ),
            (
                "von Mises stress σᵥₘ",
                von_mises(result["initial_stress"][step]).mean(axis=-1),
                von_mises(result["stress"][step]).mean(axis=-1),
                von_mises(reference_fields["stress"][step]).mean(axis=-1),
                active_elements,
                False,
            ),
            (
                "Equivalent plastic strain PEEQ",
                result["initial_peeq"][step].mean(axis=-1),
                result["peeq"][step].mean(axis=-1),
                reference_fields["peeq"][step].mean(axis=-1),
                active_elements,
                False,
            ),
            (
                "Back-stress von Mises αᵥₘ",
                von_mises(result["initial_back_stress"][step]).mean(axis=-1),
                von_mises(result["back_stress"][step]).mean(axis=-1),
                von_mises(reference_fields["back_stress"][step]).mean(axis=-1),
                active_elements,
                False,
            ),
        )

        figure, axes = plt.subplots(
            4,
            3,
            figsize=(8.2, 9.6),
            squeeze=False,
            constrained_layout=True,
        )
        for row, (label, initial, refined, reference, mask, nodal) in enumerate(
            field_specs
        ):
            vmax = max(
                float(initial[mask].max()),
                float(refined[mask].max()),
                float(reference[mask].max()),
                1e-12,
            )
            panels = (
                (initial, "Initial\nRel. L2 = {:.3e}".format(relative_l2(initial, reference, mask))),
                (refined, "Newton refined\nRel. L2 = {:.3e}".format(relative_l2(refined, reference, mask))),
                (reference, "FEM reference"),
            )
            for column, (values, panel_title) in enumerate(panels):
                axis = axes[row, column]
                if nodal:
                    image = axis.tripcolor(
                        triangulation,
                        values,
                        shading="gouraud",
                        cmap="viridis",
                        vmin=0.0,
                        vmax=vmax,
                    )
                else:
                    image = PolyCollection(
                        mesh.coordinates[active_connectivity],
                        array=values[active_elements],
                        cmap="viridis",
                        edgecolors="none",
                    )
                    image.set_clim(0.0, vmax)
                    axis.add_collection(image)
                    axis.autoscale_view()
                axis.set_title("{}\n{}".format(label, panel_title))
                style_field_axis(axis)
            colorbar = figure.colorbar(
                image,
                ax=axes[row, :].tolist(),
                fraction=0.030,
                pad=0.015,
            )
            colorbar.ax.tick_params(labelsize=7)
        figure.suptitle(
            "{} warm start, load step {}".format(strategy.title(), step),
            fontsize=10,
        )
        stem = plot_dir / "step_{:04d}_fields.png".format(step)
        figure.savefig(stem, dpi=400, bbox_inches="tight", facecolor="white")
        figure.savefig(
            stem.with_suffix(".svg"),
            bbox_inches="tight",
            facecolor="white",
        )
        plt.close(figure)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Use neural-operator predictions as warm starts for Newton FEM."
    )
    parser.add_argument("--data", type=Path, default="data/50/displacement_nonproportional_plasticity.h5")
    parser.add_argument("--checkpoint", type=Path, default="runs/transolver_pino_material_nodes/50/distance_nonproportional_plasticity/checkpoint_best.pt")
    parser.add_argument(
        "--initial-guess",
        choices=("neural", "fem", "both"),
        default="both",
        help="Initial guess strategy; fem uses zero displacement at every load step.",
    )
    parser.add_argument(
        "--trajectory-id",
        default="",
        help="Trajectory group to refine. Defaults to --record-index.",
    )
    parser.add_argument("--record-index", type=int, default=0)
    parser.add_argument("--output-dir", type=Path, default=Path("warm_start_results"))
    parser.add_argument("--max-iterations", type=int, default=5)
    parser.add_argument(
        "--statistics-steps",
        type=int,
        default=38,
        help="Number of leading load steps included in iteration/time summaries.",
    )
    parser.add_argument(
        "--plot-steps",
        nargs="+",
        type=int,
        default=[10, 20, 30, 40],
        help="Load steps saved as initial/refined/FEM displacement and plasticity cloud plots.",
    )
    parser.add_argument(
        "--displacement-rel-tolerance",
        type=float,
        default=1e-3,
        help=(
            "Relative displacement-error tolerance against the HDF5 FEM label."
        ),
    )
    parser.add_argument("--length", type=float, default=4.0)
    parser.add_argument("--height", type=float, default=4.0)
    parser.add_argument("--cpu", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.displacement_rel_tolerance <= 0.0:
        raise ValueError("--displacement-rel-tolerance must be positive.")
    if args.statistics_steps < 1:
        raise ValueError("--statistics-steps must be at least 1.")
    if not args.data.is_file():
        raise FileNotFoundError("Dataset not found: {}".format(args.data))
    if not args.checkpoint.is_file():
        raise FileNotFoundError("Checkpoint not found: {}".format(args.checkpoint))
    device = torch.device(
        "cpu" if args.cpu or not torch.cuda.is_available() else "cuda"
    )
    store = TrajectoryStore(args.data)
    record = select_record(store, args.trajectory_id, args.record_index)
    geometry = store.geometry(record.geometry_id)
    mesh = MeshData(**store.mesh)
    prediction, material, checkpoint = predict_trajectory(
        store,
        record,
        args.checkpoint,
        device,
    )
    fem = store.fem_fields(record)
    schedule = fem.get("load_schedule")
    if schedule is None:
        schedule = fem.get("force_schedule", fem.get("displacement_schedule"))
    loading_mode = checkpoint.get("loading_mode", record.loading_mode)
    output_dir = args.output_dir / record.trajectory_id
    output_dir.mkdir(parents=True, exist_ok=True)

    strategies = ("neural", "fem") if args.initial_guess == "both" else (args.initial_guess,)
    results = {}
    for strategy in strategies:
        results[strategy] = run_strategy(
            strategy,
            mesh,
            geometry,
            schedule,
            material,
            args,
            loading_mode,
            neural_displacement=(
                prediction["displacement"] if strategy == "neural" else None
            ),
            neural_fields=prediction if strategy == "neural" else None,
            reference_displacement=fem["displacement"],
        )
        np.savez_compressed(
            output_dir / "{}_refined_solution.npz".format(strategy),
            initial_displacement=results[strategy]["initial_displacement"],
            displacement=results[strategy]["displacement"],
            initial_stress=results[strategy]["initial_stress"],
            stress=results[strategy]["stress"],
            initial_plastic_strain=results[strategy]["initial_plastic_strain"],
            plastic_strain=results[strategy]["plastic_strain"],
            initial_peeq=results[strategy]["initial_peeq"],
            peeq=results[strategy]["peeq"],
            initial_back_stress=results[strategy]["initial_back_stress"],
            back_stress=results[strategy]["back_stress"],
            iterations=results[strategy]["iterations"],
            elapsed_seconds=results[strategy]["elapsed_seconds"],
            initial_displacement_rel_l2=results[strategy][
                "initial_displacement_rel_l2"
            ],
            refined_displacement_rel_l2=results[strategy][
                "refined_displacement_rel_l2"
            ],
        )
        plot_field_clouds(
            output_dir,
            strategy,
            results[strategy],
            fem,
            mesh,
            geometry,
            args.plot_steps,
        )

    summary = {
        "trajectory_id": record.trajectory_id,
        "geometry_id": record.geometry_id,
        "loading_mode": loading_mode,
        "checkpoint": str(args.checkpoint),
        "strategies": {
            name: strategy_summary(
                result,
                fem["displacement"],
                geometry["node_mask"],
                args.statistics_steps,
            )
            for name, result in results.items()
        },
    }
    if "neural" in results and "fem" in results:
        neural_iterations = summary["strategies"]["neural"]["total_iterations"]
        fem_iterations = summary["strategies"]["fem"]["total_iterations"]
        summary["iteration_reduction_fraction"] = 1.0 - (
            neural_iterations / max(fem_iterations, 1)
        )
    with open(output_dir / "summary.json", "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    write_step_table(
        output_dir / "step_statistics.csv",
        results,
        args.statistics_steps,
    )
    print(json.dumps(summary, indent=2), flush=True)
    print("Saved warm-start results to {}".format(output_dir), flush=True)


if __name__ == "__main__":
    main()
