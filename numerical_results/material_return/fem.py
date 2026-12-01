from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve

if __package__:
    from .mechanics import numerical_tangent_np, radial_return_np
else:
    from mechanics import numerical_tangent_np, radial_return_np


@dataclass
class FemState:
    plastic_strain: np.ndarray
    peeq: np.ndarray
    back_stress: np.ndarray

    @classmethod
    def zeros(cls, n_elements, n_gauss=1):
        return cls(
            np.zeros((n_elements, n_gauss, 4), dtype=np.float64),
            np.zeros((n_elements, n_gauss), dtype=np.float64),
            np.zeros((n_elements, n_gauss, 4), dtype=np.float64),
        )


def boundary_dofs(mesh, node_mask, length=4.0, height=4.0):
    coordinates = mesh.coordinates
    tol = 1e-10
    left = np.flatnonzero(node_mask & np.isclose(coordinates[:, 0], 0.0, atol=tol))
    right = np.flatnonzero(node_mask & np.isclose(coordinates[:, 0], length, atol=tol))
    bottom = np.flatnonzero(node_mask & np.isclose(coordinates[:, 1], 0.0, atol=tol))
    top = np.flatnonzero(node_mask & np.isclose(coordinates[:, 1], height, atol=tol))
    fixed_zero = np.unique(np.r_[2 * left, 2 * bottom + 1])
    right_x = 2 * right
    top_y = 2 * top + 1
    prescribed = np.unique(np.r_[right_x, top_y])
    return fixed_zero, prescribed


def split_prescribed_displacement(value):
    value = np.asarray(value, dtype=np.float64)
    if value.ndim == 0:
        return float(value), float(value)
    if value.shape[-1] != 2:
        raise ValueError("Prescribed displacement must be scalar or [ux, uy].")
    return float(value[..., 0]), float(value[..., 1])


def split_prescribed_force(value):
    value = np.asarray(value, dtype=np.float64)
    if value.ndim == 0:
        return float(value), float(value)
    if value.shape[-1] != 2:
        raise ValueError("Prescribed force must be scalar or [Fx, Fy].")
    return float(value[..., 0]), float(value[..., 1])


def active_dofs(mesh, element_mask):
    return np.unique(mesh.element_dofs[element_mask].ravel())


def boundary_nodes(mesh, node_mask, length=4.0, height=4.0):
    coordinates = mesh.coordinates
    tol = 1e-10
    right = np.flatnonzero(node_mask & np.isclose(coordinates[:, 0], length, atol=tol))
    top = np.flatnonzero(node_mask & np.isclose(coordinates[:, 1], height, atol=tol))
    return right, top


def boundary_force_vector(mesh, node_mask, total_force, length=4.0, height=4.0):
    right_force, top_force = split_prescribed_force(total_force)
    right, top = boundary_nodes(mesh, node_mask, length, height)
    if len(right) == 0 or len(top) == 0:
        raise ValueError("Force loading requires active right and top boundary nodes.")
    external = np.zeros(2 * len(mesh.coordinates), dtype=np.float64)
    right_x = 2 * right
    top_y = 2 * top + 1
    external[right_x] = right_force / len(right)
    external[top_y] = top_force / len(top)
    return external, right_x, top_y


def _element_response(mesh, element_ids, u, state, material, tangent):
    dofs = mesh.element_dofs[element_ids]
    u_element = u[dofs]
    strain = np.einsum("egki,ei->egk", mesh.gauss_b[element_ids], u_element)
    local_material = (
        material.select(element_ids) if hasattr(material, "select") else material
    )
    stress, ep_new, peeq_new, alpha_new = radial_return_np(
        strain,
        state.plastic_strain[element_ids],
        state.peeq[element_ids],
        state.back_stress[element_ids],
        local_material,
    )
    constitutive = None
    if tangent:
        constitutive = numerical_tangent_np(
            strain,
            state.plastic_strain[element_ids],
            state.peeq[element_ids],
            state.back_stress[element_ids],
            local_material,
        )
    return strain, stress, ep_new, peeq_new, alpha_new, constitutive


def assemble(mesh, element_mask, u, state, material, need_stiffness=True):
    element_ids = np.flatnonzero(element_mask)
    response = _element_response(
        mesh, element_ids, u, state, material, need_stiffness
    )
    strain, stress, ep_new, peeq_new, alpha_new, tangent = response
    b = mesh.gauss_b[element_ids]
    det_j = mesh.det_j[element_ids]
    dofs = mesh.element_dofs[element_ids]
    metric = np.array([1.0, 1.0, 1.0, 2.0])
    element_force = np.einsum(
        "egki,egk,eg->ei", b, stress * metric, det_j, optimize=True
    )
    internal = np.zeros(2 * len(mesh.coordinates), dtype=np.float64)
    np.add.at(internal, dofs.ravel(), element_force.ravel())

    stiffness = None
    if need_stiffness:
        weighted_tangent = metric[None, None, :, None] * tangent
        element_stiffness = np.einsum(
            "egki,egkl,eglj,eg->eij",
            b,
            weighted_tangent,
            b,
            det_j,
            optimize=True,
        )
        dofs_per_element = dofs.shape[1]
        rows = np.repeat(dofs, dofs_per_element, axis=1).ravel()
        cols = np.tile(dofs, (1, dofs_per_element)).ravel()
        stiffness = coo_matrix(
            (element_stiffness.ravel(), (rows, cols)),
            shape=(len(internal), len(internal)),
        ).tocsr()
    return internal, stiffness, (element_ids, strain, stress, ep_new, peeq_new, alpha_new)


def _newton_step(
    mesh,
    geometry,
    u_old,
    state_old,
    target_displacement,
    material,
    max_iterations,
    tolerance,
    length,
    height,
):
    element_mask = geometry["element_mask"]
    node_mask = geometry["node_mask"]
    active = active_dofs(mesh, element_mask)
    fixed_zero, prescribed = boundary_dofs(mesh, node_mask, length, height)
    right_displacement, top_displacement = split_prescribed_displacement(
        target_displacement
    )
    right = np.flatnonzero(
        node_mask & np.isclose(mesh.coordinates[:, 0], length, atol=1e-10)
    )
    top = np.flatnonzero(
        node_mask & np.isclose(mesh.coordinates[:, 1], height, atol=1e-10)
    )
    right_x = 2 * right
    top_y = 2 * top + 1
    fixed = np.unique(np.r_[fixed_zero, prescribed])
    free = np.setdiff1d(active, fixed)
    u = u_old.copy()
    u[fixed_zero] = 0.0
    u[right_x] = right_displacement
    u[top_y] = top_displacement
    converged = False
    relative_residual = np.inf

    for iteration in range(1, max_iterations + 1):
        internal, stiffness, _ = assemble(
            mesh, element_mask, u, state_old, material, True
        )
        residual = internal[free]
        relative_residual = np.linalg.norm(residual) / max(
            1.0, np.linalg.norm(internal[active])
        )
        if relative_residual < tolerance:
            converged = True
            break
        delta = spsolve(stiffness[free, :][:, free], -residual)
        if not np.all(np.isfinite(delta)):
            break
        u[free] += delta
        u[fixed_zero] = 0.0
        u[right_x] = right_displacement
        u[top_y] = top_displacement
        if np.linalg.norm(delta) < tolerance * max(1.0, np.linalg.norm(u[active])):
            internal, _, _ = assemble(
                mesh, element_mask, u, state_old, material, False
            )
            relative_residual = np.linalg.norm(internal[free]) / max(
                1.0, np.linalg.norm(internal[active])
            )
            converged = relative_residual < 10.0 * tolerance
            break

    internal, _, response = assemble(
        mesh, element_mask, u, state_old, material, False
    )
    element_ids, strain, stress, ep_new, peeq_new, alpha_new = response
    state_new = FemState(
        state_old.plastic_strain.copy(),
        state_old.peeq.copy(),
        state_old.back_stress.copy(),
    )
    state_new.plastic_strain[element_ids] = ep_new
    state_new.peeq[element_ids] = peeq_new
    state_new.back_stress[element_ids] = alpha_new
    reaction = np.array(
        [np.sum(internal[right_x]), np.sum(internal[top_y])],
        dtype=np.float64,
    )
    return {
        "converged": converged,
        "u": u,
        "state": state_new,
        "strain": strain,
        "stress": stress,
        "element_ids": element_ids,
        "reaction": reaction,
        "iterations": iteration,
        "residual": relative_residual,
    }


def _newton_force_step(
    mesh,
    geometry,
    u_old,
    state_old,
    target_force,
    material,
    max_iterations,
    tolerance,
    length,
    height,
):
    element_mask = geometry["element_mask"]
    node_mask = geometry["node_mask"]
    active = active_dofs(mesh, element_mask)
    fixed_zero, _ = boundary_dofs(mesh, node_mask, length, height)
    external, right_x, top_y = boundary_force_vector(
        mesh, node_mask, target_force, length, height
    )
    free = np.setdiff1d(active, fixed_zero)
    u = u_old.copy()
    u[fixed_zero] = 0.0
    converged = False
    relative_residual = np.inf

    for iteration in range(1, max_iterations + 1):
        internal, stiffness, _ = assemble(
            mesh, element_mask, u, state_old, material, True
        )
        residual = internal[free] - external[free]
        relative_residual = np.linalg.norm(residual) / max(
            1.0,
            np.linalg.norm(external[free]),
            np.linalg.norm(internal[active]),
        )
        if relative_residual < tolerance:
            converged = True
            break
        delta = spsolve(stiffness[free, :][:, free], -residual)
        if not np.all(np.isfinite(delta)):
            break
        u[free] += delta
        u[fixed_zero] = 0.0
        if np.linalg.norm(delta) < tolerance * max(1.0, np.linalg.norm(u[active])):
            internal, _, _ = assemble(
                mesh, element_mask, u, state_old, material, False
            )
            residual = internal[free] - external[free]
            relative_residual = np.linalg.norm(residual) / max(
                1.0,
                np.linalg.norm(external[free]),
                np.linalg.norm(internal[active]),
            )
            converged = relative_residual < 10.0 * tolerance
            break

    internal, _, response = assemble(
        mesh, element_mask, u, state_old, material, False
    )
    element_ids, strain, stress, ep_new, peeq_new, alpha_new = response
    state_new = FemState(
        state_old.plastic_strain.copy(),
        state_old.peeq.copy(),
        state_old.back_stress.copy(),
    )
    state_new.plastic_strain[element_ids] = ep_new
    state_new.peeq[element_ids] = peeq_new
    state_new.back_stress[element_ids] = alpha_new
    reaction = np.array(
        [np.sum(internal[right_x]), np.sum(internal[top_y])],
        dtype=np.float64,
    )
    return {
        "converged": converged,
        "u": u,
        "state": state_new,
        "strain": strain,
        "stress": stress,
        "element_ids": element_ids,
        "reaction": reaction,
        "applied_force": np.asarray(target_force, dtype=np.float64),
        "iterations": iteration,
        "residual": relative_residual,
    }


def solve_increment(
    mesh,
    geometry,
    u_old,
    state_old,
    start_displacement,
    target_displacement,
    material,
    max_iterations=25,
    tolerance=1e-7,
    max_substep_depth=5,
    length=4.0,
    height=4.0,
):
    def recurse(u_start, state_start, start, target, depth):
        result = _newton_step(
            mesh,
            geometry,
            u_start,
            state_start,
            target,
            material,
            max_iterations,
            tolerance,
            length,
            height,
        )
        if result["converged"]:
            result["substeps"] = 1
            return result
        if depth >= max_substep_depth:
            raise RuntimeError(
                "FEM increment failed at displacement {}; residual={:.3e}".format(
                    np.asarray(target).tolist(),
                    result["residual"],
                )
            )
        midpoint = 0.5 * (start + target)
        first = recurse(u_start, state_start, start, midpoint, depth + 1)
        second = recurse(first["u"], first["state"], midpoint, target, depth + 1)
        second["substeps"] += first["substeps"]
        second["iterations"] += first["iterations"]
        second["residual"] = max(first["residual"], second["residual"])
        return second

    return recurse(
        u_old, state_old, start_displacement, target_displacement, 0
    )


def solve_force_increment(
    mesh,
    geometry,
    u_old,
    state_old,
    start_force,
    target_force,
    material,
    max_iterations=25,
    tolerance=1e-7,
    max_substep_depth=5,
    length=4.0,
    height=4.0,
):
    def recurse(u_start, state_start, start, target, depth):
        result = _newton_force_step(
            mesh,
            geometry,
            u_start,
            state_start,
            target,
            material,
            max_iterations,
            tolerance,
            length,
            height,
        )
        if result["converged"]:
            result["substeps"] = 1
            return result
        if depth >= max_substep_depth:
            raise RuntimeError(
                "FEM increment failed at force {}; residual={:.3e}".format(
                    np.asarray(target).tolist(),
                    result["residual"],
                )
            )
        midpoint = 0.5 * (start + target)
        first = recurse(u_start, state_start, start, midpoint, depth + 1)
        second = recurse(first["u"], first["state"], midpoint, target, depth + 1)
        second["substeps"] += first["substeps"]
        second["iterations"] += first["iterations"]
        second["residual"] = max(first["residual"], second["residual"])
        return second

    return recurse(u_old, state_old, start_force, target_force, 0)


def solve_trajectory(
    mesh,
    geometry,
    schedule,
    material,
    max_iterations=25,
    tolerance=1e-7,
    max_substep_depth=5,
    length=4.0,
    height=4.0,
    loading_mode="displacement",
):
    n_steps = len(schedule) - 1
    n_nodes = len(mesh.coordinates)
    n_elements = len(mesh.connectivity)
    n_gauss = mesh.gauss_b.shape[1]
    displacement = np.zeros((n_steps + 1, n_nodes, 2), dtype=np.float32)
    stress = np.zeros((n_steps + 1, n_elements, n_gauss, 4), dtype=np.float32)
    plastic = np.zeros_like(stress)
    peeq = np.zeros((n_steps + 1, n_elements, n_gauss), dtype=np.float32)
    back_stress = np.zeros_like(stress)
    reaction = np.zeros((n_steps + 1, 2), dtype=np.float64)
    applied_force = np.zeros((n_steps + 1, 2), dtype=np.float64)
    convergence = np.zeros((n_steps, 3), dtype=np.float64)

    u = np.zeros(2 * n_nodes, dtype=np.float64)
    state = FemState.zeros(n_elements, n_gauss)
    for step in range(n_steps):
        if loading_mode == "force":
            result = solve_force_increment(
                mesh,
                geometry,
                u,
                state,
                schedule[step],
                schedule[step + 1],
                material,
                max_iterations,
                tolerance,
                max_substep_depth,
                length,
                height,
            )
        elif loading_mode == "displacement":
            result = solve_increment(
                mesh,
                geometry,
                u,
                state,
                schedule[step],
                schedule[step + 1],
                material,
                max_iterations,
                tolerance,
                max_substep_depth,
                length,
                height,
            )
        else:
            raise ValueError("Unknown loading mode: " + str(loading_mode))
        u, state = result["u"], result["state"]
        ids = result["element_ids"]
        displacement[step + 1] = u.reshape(-1, 2)
        stress[step + 1, ids] = result["stress"]
        plastic[step + 1] = state.plastic_strain
        peeq[step + 1] = state.peeq
        back_stress[step + 1] = state.back_stress
        reaction[step + 1] = result["reaction"]
        if "applied_force" in result:
            applied_force[step + 1] = result["applied_force"]
        convergence[step] = (
            result["iterations"],
            result["substeps"],
            result["residual"],
        )
    output = {
        "displacement": displacement,
        "stress": stress,
        "plastic_strain": plastic,
        "peeq": peeq,
        "back_stress": back_stress,
        "reaction": reaction,
        "convergence": convergence,
    }
    if loading_mode == "force":
        output["applied_force"] = applied_force
    return output
