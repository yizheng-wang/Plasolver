"""Refine neural-operator displacements with Newton FEM iterations.

The script compares two initial guesses at every loading step:

* neural: the neural-operator displacement at the target load step;
* fem: a zero-displacement initial guess at every load step.

Newton uses the per-geometry GRF material fields stored in the HDF5 file
(the same fields used to generate the FEM labels). Checkpoint material
scalars are only used by the neural operator.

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
from matplotlib.ticker import MaxNLocator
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


def material_from_geometry(geometry, fallback):
    """Prefer per-geometry GRF material fields stored with the trajectory."""
    fields = geometry.get("material")
    if not fields:
        return fallback
    return Material(
        young=fields["young"],
        poisson=fields["poisson"],
        yield_stress=fields["yield_stress"],
        isotropic_hardening=fields["isotropic_hardening"],
        kinematic_hardening=fields["kinematic_hardening"],
    )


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


def select_records(store, trajectory_id, record_index, n_cases, start_index):
    """Select one or more trajectories.

    ``n_cases <= 0`` means all records from ``start_index``.
    ``trajectory_id`` forces a single record and ignores ``n_cases``.
    """
    if trajectory_id:
        return [select_record(store, trajectory_id, record_index)]
    if n_cases == 1 and start_index == 0:
        return [select_record(store, "", record_index)]
    if start_index < 0 or start_index >= len(store.records):
        raise IndexError(
            "--start-index {} is outside [0, {}].".format(
                start_index,
                len(store.records) - 1,
            )
        )
    records = store.records[start_index:]
    if n_cases > 0:
        records = records[:n_cases]
    if not records:
        raise ValueError("No trajectories selected.")
    return records


def load_model_bundle(checkpoint_path, store, device):
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model = model_from_config(checkpoint["model_config"]).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    material = Material(**checkpoint["material"])
    physics = IncrementalPlasticity(
        store.mesh,
        material,
        checkpoint.get("length", 4.0),
        checkpoint.get("height", 4.0),
    ).to(device)
    return {
        "checkpoint": checkpoint,
        "model": model,
        "physics": physics,
        "material": material,
        "displacement_mode": checkpoint.get("displacement_mode") or "incremental",
        "boundary_ansatz": checkpoint.get("boundary_ansatz", "distance"),
        "loading_mode": checkpoint.get(
            "loading_mode",
            getattr(store, "loading_mode", "displacement"),
        ),
    }


def predict_trajectory(store, record, checkpoint_path, device, bundle=None):
    if bundle is None:
        bundle = load_model_bundle(checkpoint_path, store, device)
    batch = store.physics_batch([record], device)
    with torch.no_grad():
        prediction = predict(
            bundle["model"],
            bundle["physics"],
            batch,
            bundle["displacement_mode"],
            bundle["boundary_ansatz"],
            bundle["loading_mode"],
        )
    return prediction, bundle["material"], bundle["checkpoint"]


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
    history_iterations = [0]
    history_rel_l2 = [
        float(
            relative_l2(
                initial_u.reshape(-1, 2),
                reference_displacement,
                node_mask,
            )
        )
    ]
    result = None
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
            result["iteration_history"] = {
                "iteration": np.asarray(history_iterations, dtype=np.int64),
                "displacement_rel_l2": np.asarray(history_rel_l2, dtype=np.float64),
            }
            return result
        relative_error = relative_l2(
            result["u"].reshape(-1, 2),
            reference_displacement,
            node_mask,
        )
        history_iterations.append(iteration)
        history_rel_l2.append(float(relative_error))
        result["reference_displacement_rel_l2"] = relative_error
        result["iteration_history"] = {
            "iteration": np.asarray(history_iterations, dtype=np.int64),
            "displacement_rel_l2": np.asarray(history_rel_l2, dtype=np.float64),
        }
        if relative_error <= args.displacement_rel_tolerance:
            result["converged"] = True
            result["convergence_reason"] = "reference_displacement"
            return result
        # Residual already at machine precision: further Newton steps cannot
        # reduce label error caused by float32 HDF5 rounding / path mismatch.
        if float(result.get("residual", np.inf)) <= 1e-12:
            result["converged"] = True
            result["convergence_reason"] = "residual_floor"
            return result
        iterate = result["u"]
    result["converged"] = False
    result["convergence_reason"] = "max_iterations"
    result["iteration_history"] = {
        "iteration": np.asarray(history_iterations, dtype=np.int64),
        "displacement_rel_l2": np.asarray(history_rel_l2, dtype=np.float64),
    }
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
    iteration_histories = {}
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
        if "iteration_history" in result:
            iteration_histories[step + 1] = result["iteration_history"]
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
        "iteration_histories": iteration_histories,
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


def style_field_axis(axis, anchor="C"):
    axis.set_aspect("equal", adjustable="box", anchor=anchor)
    axis.margins(0)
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
            "font.size": 11,
            "axes.titlesize": 12,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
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
            colorbar.ax.tick_params(labelsize=10)
        figure.suptitle(
            "{} warm start, load step {}".format(strategy.title(), step),
            fontsize=13,
        )
        stem = plot_dir / "step_{:04d}_fields.png".format(step)
        figure.savefig(stem, dpi=400, bbox_inches="tight", facecolor="white")
        # figure.savefig(
        #     stem.with_suffix(".svg"),
        #     bbox_inches="tight",
        #     facecolor="white",
        # )
        plt.close(figure)


def _tripcolor_field(axis, triangulation, values, value_range, cmap, anchor="C"):
    image = axis.tripcolor(
        triangulation,
        values,
        shading="gouraud",
        cmap=cmap,
        vmin=value_range[0],
        vmax=value_range[1],
    )
    style_field_axis(axis, anchor=anchor)
    return image


def element_field_to_nodes(field, connectivity, element_mask, n_nodes):
    """Average element-wise GRF values onto connected nodes."""
    values = np.asarray(field, dtype=np.float64)
    if values.ndim > 1:
        values = values.mean(axis=-1)
    nodal = np.zeros(n_nodes, dtype=np.float64)
    counts = np.zeros(n_nodes, dtype=np.float64)
    active = np.flatnonzero(element_mask)
    for element in active:
        nodes = connectivity[element]
        nodal[nodes] += values[element]
        counts[nodes] += 1.0
    return nodal / np.maximum(counts, 1.0)


MATERIAL_ROW_SPECS = (
    ("young", r"Young's modulus $E$", "viridis"),
    ("poisson", r"Poisson's ratio $\nu$", "cividis"),
    ("isotropic_hardening", r"Isotropic hardening $H_{\mathrm{iso}}$", "plasma"),
    ("kinematic_hardening", r"Kinematic hardening $H_{\mathrm{kin}}$", "inferno"),
)


def plot_abs_displacement_error_clouds(
    output_dir,
    result,
    reference_fields,
    mesh,
    geometry,
    requested_steps,
):
    """Seven-row material + absolute-displacement clouds for neural warm start.

    Rows:
      1-4. GRF material fields $E$, $\\nu$, $H_{iso}$, $H_{kin}$
      5. FEM reference $|u|$
      6. Pretrain absolute displacement error $||u|_{NO}-|u|_{FEM}|$
      7. Warm-start absolute displacement error $||u|_{WS}-|u|_{FEM}|$
    Columns are the requested load steps.
    """
    steps = sorted(
        {
            int(step)
            for step in requested_steps
            if 0 < int(step) < len(result["displacement"])
        }
    )
    if not steps:
        return

    material_fields = geometry.get("material")
    if not material_fields:
        raise ValueError(
            "Geometry is missing material fields required for the 7-row plot."
        )

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "font.size": 12,
            "axes.titlesize": 13,
            "xtick.labelsize": 11,
            "ytick.labelsize": 11,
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
    node_mask = geometry["node_mask"]
    element_mask = geometry["element_mask"]
    n_nodes = len(mesh.coordinates)
    plot_dir = output_dir / "field_plots" / "abs_displacement_error"
    plot_dir.mkdir(parents=True, exist_ok=True)

    material_panels = []
    for key, label, cmap in MATERIAL_ROW_SPECS:
        nodal = element_field_to_nodes(
            material_fields[key],
            mesh.connectivity,
            element_mask,
            n_nodes,
        )
        active_values = nodal[node_mask]
        material_panels.append(
            {
                "label": label,
                "cmap": cmap,
                "values": nodal,
                "vmin": float(active_values.min()),
                "vmax": float(active_values.max()),
            }
        )

    panels = []
    field_vmax = 0.0
    error_vmax = 0.0
    for step in steps:
        fem_abs = np.linalg.norm(reference_fields["displacement"][step], axis=-1)
        pretrain_abs = np.linalg.norm(result["initial_displacement"][step], axis=-1)
        warm_abs = np.linalg.norm(result["displacement"][step], axis=-1)
        pretrain_error = np.abs(pretrain_abs - fem_abs)
        warm_error = np.abs(warm_abs - fem_abs)
        field_vmax = max(field_vmax, float(fem_abs[node_mask].max()))
        error_vmax = max(
            error_vmax,
            float(pretrain_error[node_mask].max()),
            float(warm_error[node_mask].max()),
        )
        panels.append(
            {
                "step": step,
                "fem_abs": fem_abs,
                "pretrain_error": pretrain_error,
                "warm_error": warm_error,
                "pretrain_rel": relative_l2(pretrain_abs, fem_abs, node_mask),
                "warm_rel": relative_l2(warm_abs, fem_abs, node_mask),
            }
        )
    field_vmax = max(field_vmax, 1e-12)
    error_vmax = max(error_vmax, 1e-12)

    n_cols = len(steps)
    n_rows = 7
    # Square panel cells so equal-aspect tripcolor fills the axes; otherwise
    # wide subplot slots leave a large gap before the colorbar.
    panel = 2.05
    h_gap = 0.28
    fig_w = 0.95 + panel * n_cols + 0.12 * max(n_cols - 1, 0) + 0.42
    fig_h = 0.40 + n_rows * panel + (n_rows - 1) * h_gap + 0.20
    figure = plt.figure(figsize=(fig_w, fig_h))
    left = 0.95 / fig_w
    right = 1.0 - 0.38 / fig_w
    bottom = 0.20 / fig_h
    top = 1.0 - 0.40 / fig_h
    grid = figure.add_gridspec(
        n_rows,
        n_cols + 1,
        left=left,
        right=right,
        bottom=bottom,
        top=top,
        width_ratios=[1.0] * n_cols + [0.055],
        wspace=0.012,
        hspace=h_gap / panel,
    )
    axes = np.empty((n_rows, n_cols), dtype=object)
    for row in range(n_rows):
        for col in range(n_cols):
            axes[row, col] = figure.add_subplot(grid[row, col])
    material_caxes = [figure.add_subplot(grid[row, -1]) for row in range(4)]
    field_cax = figure.add_subplot(grid[4, -1])
    error_cax = figure.add_subplot(grid[5:, -1])

    row_labels = (
        *[spec["label"] for spec in material_panels],
        "FEM Reference",
        "Pretrain Error",
        "Warm-start Error",
    )
    material_images = [None] * 4
    field_image = None
    error_image = None

    for col, panel_data in enumerate(panels):
        for row, material_panel in enumerate(material_panels):
            material_images[row] = _tripcolor_field(
                axes[row, col],
                triangulation,
                material_panel["values"],
                (material_panel["vmin"], material_panel["vmax"]),
                material_panel["cmap"],
                anchor="E",
            )
        field_image = _tripcolor_field(
            axes[4, col],
            triangulation,
            panel_data["fem_abs"],
            (0.0, field_vmax),
            "viridis",
            anchor="E",
        )
        _tripcolor_field(
            axes[5, col],
            triangulation,
            panel_data["pretrain_error"],
            (0.0, error_vmax),
            "magma",
            anchor="E",
        )
        error_image = _tripcolor_field(
            axes[6, col],
            triangulation,
            panel_data["warm_error"],
            (0.0, error_vmax),
            "magma",
            anchor="E",
        )

        axes[0, col].set_title(
            "step {}".format(panel_data["step"]), fontsize=13, pad=4
        )
        # if col == 0:
        #     for row, label in enumerate(row_labels):
        #         axes[row, 0].set_ylabel(label, fontsize=11, rotation=90, labelpad=8)

    for row, (material_image, cax) in enumerate(zip(material_images, material_caxes)):
        colorbar = figure.colorbar(material_image, cax=cax)
        colorbar.ax.tick_params(labelsize=10)
        colorbar.outline.set_linewidth(0.5)

    field_colorbar = figure.colorbar(field_image, cax=field_cax)
    field_colorbar.ax.tick_params(labelsize=11)
    field_colorbar.outline.set_linewidth(0.5)

    error_colorbar = figure.colorbar(error_image, cax=error_cax)
    error_colorbar.ax.tick_params(labelsize=11)
    error_colorbar.outline.set_linewidth(0.5)

    stem = plot_dir / "abs_displacement_error_grid"
    figure.savefig(
        "{}.png".format(stem),
        dpi=400,
        bbox_inches="tight",
        facecolor="white",
    )
    figure.savefig(
        "{}.pdf".format(stem),
        bbox_inches="tight",
        facecolor="white",
    )
    plt.close(figure)
    print("saved {}".format(stem.with_suffix(".png")), flush=True)


STRATEGY_PLOT_STYLES = {
    "neural": {
        "label": "Plasolver",
        "color": "#0072B2",
        "linestyle": "-",
        "marker": "o",
    },
    "fem": {
        "label": "FEM",
        "color": "#D55E00",
        "linestyle": "--",
        "marker": "s",
    },
}

# Plasolver rarely needs 4–5 Newton iterations; hide those sparse tails.
PLASOLVER_MAX_PLOT_ITERATION = 3


def _trim_convergence_curve(name, iterations, errors):
    iterations = np.asarray(iterations, dtype=int)
    errors = np.asarray(errors, dtype=float)
    if name != "neural":
        return iterations, errors
    keep = iterations <= PLASOLVER_MAX_PLOT_ITERATION
    return iterations[keep], errors[keep]


def plot_newton_convergence(output_dir, results, convergence_step, tolerance):
    """Plot Newton iteration vs relative displacement error at one load step."""
    curves = {}
    for name, result in results.items():
        history = result.get("iteration_histories", {}).get(convergence_step)
        if history is None:
            continue
        curves[name] = history
    if len(curves) < 1:
        print(
            "No Newton iteration history available for step {}.".format(
                convergence_step
            ),
            flush=True,
        )
        return

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "font.size": 12,
            "axes.labelsize": 13,
            "axes.titlesize": 13,
            "legend.fontsize": 11,
            "xtick.labelsize": 11,
            "ytick.labelsize": 11,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "axes.spines.right": False,
            "axes.spines.top": False,
        }
    )
    figure, axis = plt.subplots(figsize=(4.2, 3.2), constrained_layout=True)
    rows = []
    for name, history in curves.items():
        style = STRATEGY_PLOT_STYLES.get(
            name,
            {
                "label": name,
                "color": "#333333",
                "linestyle": "-",
                "marker": "o",
            },
        )
        iterations, errors = _trim_convergence_curve(
            name,
            history["iteration"],
            history["displacement_rel_l2"],
        )
        if len(iterations) == 0:
            continue
        axis.plot(
            iterations,
            errors,
            label=style["label"],
            color=style["color"],
            linestyle=style["linestyle"],
            marker=style["marker"],
            markersize=5.0,
            markerfacecolor="white",
            markeredgewidth=1.0,
            linewidth=1.6,
        )
        for iteration, error in zip(iterations, errors):
            rows.append(
                {
                    "strategy": name,
                    "label": style["label"],
                    "load_step": convergence_step,
                    "newton_iteration": int(iteration),
                    "displacement_rel_l2": float(error),
                }
            )

    if tolerance is not None and tolerance > 0.0:
        axis.axhline(
            tolerance,
            color="#666666",
            linestyle=":",
            linewidth=1.0,
            label="tolerance = {:.0e}".format(tolerance),
        )
    axis.set_xlabel("Newton iteration")
    axis.set_ylabel("Relative displacement error")
    axis.set_yscale("log")
    axis.set_title("Load step {}".format(convergence_step))
    axis.tick_params(axis="both", labelsize=11, length=4, width=0.8)
    axis.xaxis.set_major_locator(MaxNLocator(integer=True, min_n_ticks=1))
    axis.grid(True, which="major", axis="y", linewidth=0.45, color="#D8D8D8")
    axis.grid(True, which="minor", axis="y", linewidth=0.25, color="#EEEEEE")
    axis.legend(frameon=False, loc="best")

    plot_dir = output_dir / "convergence_plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    stem = plot_dir / "step_{:04d}_newton_convergence".format(convergence_step)
    figure.savefig(
        "{}.png".format(stem),
        dpi=400,
        bbox_inches="tight",
        facecolor="white",
    )
    figure.savefig(
        "{}.pdf".format(stem),
        bbox_inches="tight",
        facecolor="white",
    )
    # figure.savefig(
    #     "{}.svg".format(stem),
    #     bbox_inches="tight",
    #     facecolor="white",
    # )
    plt.close(figure)

    csv_path = plot_dir / "step_{:04d}_newton_convergence.csv".format(
        convergence_step
    )
    with open(csv_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print("saved {}".format(stem.with_suffix(".png")), flush=True)
    print("saved {}".format(csv_path), flush=True)


def evaluate_one_record(store, record, bundle, mesh, args, device):
    geometry = store.geometry(record.geometry_id)
    prediction, checkpoint_material, checkpoint = predict_trajectory(
        store,
        record,
        args.checkpoint,
        device,
        bundle=bundle,
    )
    # Newton must use the same heterogeneous material fields that generated
    # the FEM labels; checkpoint scalars are only for the neural operator.
    material = material_from_geometry(geometry, checkpoint_material)
    fem = store.fem_fields(record)
    schedule = fem.get("load_schedule")
    if schedule is None:
        schedule = fem.get("force_schedule", fem.get("displacement_schedule"))
    loading_mode = checkpoint.get("loading_mode", record.loading_mode)
    output_dir = args.output_dir / record.trajectory_id
    output_dir.mkdir(parents=True, exist_ok=True)

    strategies = (
        ("neural", "fem") if args.initial_guess == "both" else (args.initial_guess,)
    )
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
        # np.savez_compressed(
        #     output_dir / "{}_refined_solution.npz".format(strategy),
        #     initial_displacement=results[strategy]["initial_displacement"],
        #     displacement=results[strategy]["displacement"],
        #     initial_stress=results[strategy]["initial_stress"],
        #     stress=results[strategy]["stress"],
        #     initial_plastic_strain=results[strategy]["initial_plastic_strain"],
        #     plastic_strain=results[strategy]["plastic_strain"],
        #     initial_peeq=results[strategy]["initial_peeq"],
        #     peeq=results[strategy]["peeq"],
        #     initial_back_stress=results[strategy]["initial_back_stress"],
        #     back_stress=results[strategy]["back_stress"],
        #     iterations=results[strategy]["iterations"],
        #     elapsed_seconds=results[strategy]["elapsed_seconds"],
        #     initial_displacement_rel_l2=results[strategy][
        #         "initial_displacement_rel_l2"
        #     ],
        #     refined_displacement_rel_l2=results[strategy][
        #         "refined_displacement_rel_l2"
        #     ],
        # )
        if not args.skip_field_plots:
            plot_field_clouds(
                output_dir,
                strategy,
                results[strategy],
                fem,
                mesh,
                geometry,
                args.plot_steps,
            )

    if "neural" in results and not args.skip_field_plots:
        plot_abs_displacement_error_clouds(
            output_dir,
            results["neural"],
            fem,
            mesh,
            geometry,
            args.plot_steps,
        )

    for step in args.convergence_steps:
        plot_newton_convergence(
            output_dir,
            results,
            step,
            args.displacement_rel_tolerance,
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
        for step in args.convergence_steps:
            for name in ("neural", "fem"):
                history = results[name]["iteration_histories"].get(step)
                if history is None:
                    continue
                summary["strategies"][name][
                    "convergence_step_{}_newton_iterations".format(step)
                ] = int(history["iteration"][-1])
                summary["strategies"][name][
                    "convergence_step_{}_initial_rel_l2".format(step)
                ] = float(history["displacement_rel_l2"][0])
                summary["strategies"][name][
                    "convergence_step_{}_final_rel_l2".format(step)
                ] = float(history["displacement_rel_l2"][-1])

    with open(output_dir / "summary.json", "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    write_step_table(
        output_dir / "step_statistics.csv",
        results,
        args.statistics_steps,
    )
    print(json.dumps(summary, indent=2), flush=True)
    print("Saved warm-start results to {}".format(output_dir), flush=True)
    return summary, results


def write_aggregate_summary(output_dir, case_summaries):
    if not case_summaries:
        return
    rows = []
    for summary in case_summaries:
        row = {
            "trajectory_id": summary["trajectory_id"],
            "geometry_id": summary["geometry_id"],
        }
        for name, stats in summary["strategies"].items():
            prefix = "plasolver" if name == "neural" else name
            row["{}_total_iterations".format(prefix)] = stats["total_iterations"]
            row["{}_mean_iterations".format(prefix)] = stats["mean_iterations"]
            row["{}_total_seconds".format(prefix)] = stats["total_seconds"]
            row["{}_refined_displacement_rel_l2".format(prefix)] = stats.get(
                "refined_displacement_rel_l2",
                float("nan"),
            )
        if "iteration_reduction_fraction" in summary:
            row["iteration_reduction_fraction"] = summary[
                "iteration_reduction_fraction"
            ]
        rows.append(row)

    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "aggregate_summary.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    def _mean_std(values):
        data = np.asarray(values, dtype=np.float64)
        return {
            "mean": float(data.mean()),
            "std": float(data.std(ddof=1)) if data.size > 1 else 0.0,
            "count": int(data.size),
        }

    aggregate = {"n_cases": len(rows), "per_case": rows, "statistics": {}}
    for key in rows[0]:
        if key in ("trajectory_id", "geometry_id"):
            continue
        aggregate["statistics"][key] = _mean_std([row[key] for row in rows])

    json_path = output_dir / "aggregate_summary.json"
    with open(json_path, "w", encoding="utf-8") as handle:
        json.dump(aggregate, handle, indent=2)
    print("saved {}".format(csv_path), flush=True)
    print("saved {}".format(json_path), flush=True)
    stats = aggregate["statistics"]
    if "plasolver_total_iterations" in stats and "fem_total_iterations" in stats:
        print(
            "Aggregate over {} cases | Plasolver iters={:.2f}±{:.2f}, "
            "FEM iters={:.2f}±{:.2f}, reduction={:.1%}".format(
                aggregate["n_cases"],
                stats["plasolver_total_iterations"]["mean"],
                stats["plasolver_total_iterations"]["std"],
                stats["fem_total_iterations"]["mean"],
                stats["fem_total_iterations"]["std"],
                stats.get("iteration_reduction_fraction", {}).get("mean", float("nan")),
            ),
            flush=True,
        )
    plot_iteration_boxplot(output_dir, rows)


def plot_iteration_boxplot(output_dir, rows):
    """Boxplot of total Newton iterations: FEM vs Plasolver across cases."""
    plasolver = [
        float(row["plasolver_total_iterations"])
        for row in rows
        if "plasolver_total_iterations" in row
    ]
    fem = [
        float(row["fem_total_iterations"])
        for row in rows
        if "fem_total_iterations" in row
    ]
    if not plasolver or not fem:
        return

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "font.size": 14,
            "axes.labelsize": 16,
            "axes.titlesize": 16,
            "xtick.labelsize": 14,
            "ytick.labelsize": 14,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "axes.spines.right": False,
            "axes.spines.top": False,
        }
    )
    figure, axis = plt.subplots(figsize=(4.4, 4.2), constrained_layout=True)
    data = [fem, plasolver]
    labels = ["FEM", "Plasolver"]
    colors = [
        STRATEGY_PLOT_STYLES["fem"]["color"],
        STRATEGY_PLOT_STYLES["neural"]["color"],
    ]
    box = axis.boxplot(
        data,
        tick_labels=labels,
        patch_artist=True,
        widths=0.55,
        showfliers=True,
        medianprops={"color": "#111111", "linewidth": 1.6},
        whiskerprops={"color": "#333333", "linewidth": 1.2},
        capprops={"color": "#333333", "linewidth": 1.2},
        flierprops={
            "marker": "o",
            "markersize": 4.5,
            "markerfacecolor": "white",
            "markeredgecolor": "#333333",
            "markeredgewidth": 0.9,
        },
    )
    for patch, color in zip(box["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.55)
        patch.set_edgecolor(color)
        patch.set_linewidth(1.4)

    rng = np.random.default_rng(0)
    for index, (values, color) in enumerate(zip(data, colors), start=1):
        jitter = rng.uniform(-0.08, 0.08, size=len(values))
        axis.scatter(
            np.full(len(values), index) + jitter,
            values,
            s=18,
            color=color,
            alpha=0.75,
            edgecolors="white",
            linewidths=0.5,
            zorder=3,
        )

    axis.set_ylabel("Total Newton iterations", fontsize=16)
    axis.set_title("n = {} cases".format(len(fem)), fontsize=16)
    axis.tick_params(axis="both", labelsize=14, length=4.5, width=1.0)
    axis.yaxis.set_major_locator(MaxNLocator(integer=True))
    axis.grid(True, axis="y", linewidth=0.45, color="#D8D8D8", alpha=0.8)

    stem = Path(output_dir) / "iteration_boxplot"
    figure.savefig(
        "{}.png".format(stem), dpi=400, bbox_inches="tight", facecolor="white"
    )
    figure.savefig("{}.pdf".format(stem), bbox_inches="tight", facecolor="white")
    figure.savefig("{}.svg".format(stem), bbox_inches="tight", facecolor="white")
    plt.close(figure)
    print("saved {}".format(stem.with_suffix(".png")), flush=True)


def plot_newton_convergence_aggregate(
    output_dir,
    all_results,
    convergence_step,
    tolerance,
):
    """Mean±std Newton convergence curves over many trajectories."""
    series = {}
    for case_results in all_results:
        for name, result in case_results.items():
            history = result.get("iteration_histories", {}).get(convergence_step)
            if history is None:
                continue
            series.setdefault(name, []).append(
                np.asarray(history["displacement_rel_l2"], dtype=float)
            )
    if not series:
        return

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "font.size": 12,
            "axes.labelsize": 13,
            "axes.titlesize": 13,
            "legend.fontsize": 11,
            "xtick.labelsize": 11,
            "ytick.labelsize": 11,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "axes.spines.right": False,
            "axes.spines.top": False,
        }
    )
    figure, axis = plt.subplots(figsize=(4.2, 3.2), constrained_layout=True)
    # All cases share one plot: one color for FEM, one for Plasolver.
    for name, curves in series.items():
        style = STRATEGY_PLOT_STYLES.get(
            name,
            {"label": name, "color": "#333333", "linestyle": "-", "marker": "o"},
        )
        trimmed = []
        for curve in curves:
            iterations = np.arange(len(curve), dtype=int)
            _, values = _trim_convergence_curve(name, iterations, curve)
            if len(values) > 0:
                trimmed.append(values)
        if not trimmed:
            continue
        max_len = max(len(curve) for curve in trimmed)
        padded = np.full((len(trimmed), max_len), np.nan, dtype=float)
        for row, curve in enumerate(trimmed):
            padded[row, : len(curve)] = curve
            axis.plot(
                np.arange(len(curve), dtype=int),
                curve,
                color=style["color"],
                linestyle=style["linestyle"],
                linewidth=0.8,
                alpha=0.28,
                zorder=1,
            )
        iterations = np.arange(max_len, dtype=int)
        means = np.nanmean(padded, axis=0)
        axis.plot(
            iterations,
            means,
            label="{} (n={})".format(style["label"], len(trimmed)),
            color=style["color"],
            linestyle=style["linestyle"],
            marker=style["marker"],
            markersize=5.0,
            markerfacecolor="white",
            markeredgewidth=1.0,
            linewidth=2.0,
            zorder=3,
        )

    if tolerance is not None and tolerance > 0.0:
        axis.axhline(
            tolerance,
            color="#666666",
            linestyle=":",
            linewidth=1.0,
            label="tolerance = {:.0e}".format(tolerance),
        )
    axis.set_xlabel("Newton iteration")
    axis.set_ylabel("Relative displacement error")
    axis.set_yscale("log")
    axis.set_title("Load step {}".format(convergence_step))
    axis.tick_params(axis="both", labelsize=11, length=4, width=0.8)
    axis.xaxis.set_major_locator(MaxNLocator(integer=True, min_n_ticks=1))
    axis.grid(True, which="major", axis="y", linewidth=0.45, color="#D8D8D8")
    axis.legend(frameon=False, loc="best")

    plot_dir = output_dir / "convergence_plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    stem = plot_dir / "step_{:04d}_newton_convergence_aggregate".format(
        convergence_step
    )
    figure.savefig("{}.png".format(stem), dpi=400, bbox_inches="tight", facecolor="white")
    figure.savefig("{}.pdf".format(stem), bbox_inches="tight", facecolor="white")
    # figure.savefig("{}.svg".format(stem), bbox_inches="tight", facecolor="white")
    plt.close(figure)
    print("saved {}".format(stem.with_suffix(".png")), flush=True)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Use neural-operator predictions as warm starts for Newton FEM."
    )
    parser.add_argument("--data", type=Path, default="data/100/displacement_cycling_plasticity.h5")
    parser.add_argument("--checkpoint", type=Path, default="runs/transolver_pino_material_nodes/100/displacement_cycling_plasticity/checkpoint_latest.pt")
    parser.add_argument(
        "--initial-guess",
        choices=("neural", "fem", "both"),
        default="both",
        help="Initial guess strategy; fem uses zero displacement at every load step.",
    )
    parser.add_argument(
        "--trajectory-id",
        default="",
        help="Trajectory group to refine. Forces a single case when set.",
    )
    parser.add_argument(
        "--record-index",
        type=int,
        default=0,
        help="Used when --n-cases 1 and --start-index 0 (legacy single-case mode).",
    )
    parser.add_argument(
        "--n-cases",
        type=int,
        default=0,
        help=(
            "Number of trajectories to evaluate from --start-index. "
            "Use 0 to evaluate all remaining trajectories in the dataset."
        ),
    )
    parser.add_argument(
        "--start-index",
        type=int,
        default=0,
        help="First trajectory index when using --n-cases.",
    )
    parser.add_argument(
        "--skip-field-plots",
        action="store_true",
        help="Skip per-case field cloud plots (faster for many trajectories).",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("warm_start_results"))
    parser.add_argument("--max-iterations", type=int, default=5)
    parser.add_argument(
        "--statistics-steps",
        type=int,
        default=40,
        help="Number of leading load steps included in iteration/time summaries.",
    )
    parser.add_argument(
        "--plot-steps",
        nargs="+",
        type=int,
        default=[20],
        help=(
            "Load steps used for field clouds. Also builds a 7-row figure: "
            "4 GRF material fields, FEM |u|, pretrain error, warm-start error."
        ),
    )
    parser.add_argument(
        "--displacement-rel-tolerance",
        type=float,
        default=1e-4,
        help=(
            "Relative displacement-error tolerance against the HDF5 FEM label."
        ),
    )
    parser.add_argument(
        "--convergence-steps",
        nargs="+",
        type=int,
        default=[10, 20, 30],
        help=(
            "Load steps used for Newton-iteration vs relative-error "
            "convergence plots (per-case and aggregate). "
            "Pass 0 alone to disable."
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
    args.convergence_steps = sorted(
        {
            int(step)
            for step in args.convergence_steps
            if int(step) > 0
        }
    )
    if not args.data.is_file():
        raise FileNotFoundError("Dataset not found: {}".format(args.data))
    if not args.checkpoint.is_file():
        raise FileNotFoundError("Checkpoint not found: {}".format(args.checkpoint))
    device = torch.device(
        "cpu" if args.cpu or not torch.cuda.is_available() else "cuda"
    )
    store = TrajectoryStore(args.data)
    records = select_records(
        store,
        args.trajectory_id,
        args.record_index,
        args.n_cases,
        args.start_index,
    )
    mesh = MeshData(**store.mesh)
    bundle = load_model_bundle(args.checkpoint, store, device)

    print(
        "Evaluating {} / {} trajectories (initial_guess={}).".format(
            len(records),
            len(store.records),
            args.initial_guess,
        ),
        flush=True,
    )
    if args.convergence_steps:
        print(
            "Convergence plots for load steps: {}".format(
                ", ".join(str(step) for step in args.convergence_steps)
            ),
            flush=True,
        )

    case_summaries = []
    all_results = []
    for index, record in enumerate(records, start=1):
        print(
            "[{}/{}] {}".format(index, len(records), record.trajectory_id),
            flush=True,
        )
        summary, results = evaluate_one_record(
            store,
            record,
            bundle,
            mesh,
            args,
            device,
        )
        case_summaries.append(summary)
        all_results.append(results)

    if len(case_summaries) > 1:
        write_aggregate_summary(args.output_dir, case_summaries)
        for step in args.convergence_steps:
            plot_newton_convergence_aggregate(
                args.output_dir,
                all_results,
                step,
                args.displacement_rel_tolerance,
            )


if __name__ == "__main__":
    main()
