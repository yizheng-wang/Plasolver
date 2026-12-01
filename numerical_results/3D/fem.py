from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import LinearOperator, bicgstab, cg, spsolve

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
            np.zeros((n_elements, n_gauss, 6), dtype=np.float64),
            np.zeros((n_elements, n_gauss), dtype=np.float64),
            np.zeros((n_elements, n_gauss, 6), dtype=np.float64),
        )


def boundary_dofs(mesh, node_mask, length=4.0, height=4.0, depth=4.0):
    coordinates = mesh.coordinates
    tol = 1e-10
    left = np.flatnonzero(node_mask & np.isclose(coordinates[:, 0], 0.0, atol=tol))
    right = np.flatnonzero(node_mask & np.isclose(coordinates[:, 0], length, atol=tol))
    bottom = np.flatnonzero(node_mask & np.isclose(coordinates[:, 1], 0.0, atol=tol))
    top = np.flatnonzero(node_mask & np.isclose(coordinates[:, 1], height, atol=tol))
    back = np.flatnonzero(node_mask & np.isclose(coordinates[:, 2], 0.0, atol=tol))
    front = np.flatnonzero(node_mask & np.isclose(coordinates[:, 2], depth, atol=tol))
    fixed_zero = np.unique(np.r_[3 * left, 3 * bottom + 1, 3 * back + 2])
    right_x = 3 * right
    top_y = 3 * top + 1
    front_z = 3 * front + 2
    prescribed = np.unique(np.r_[right_x, top_y, front_z])
    return fixed_zero, prescribed


def split_prescribed_displacement(value):
    value = np.asarray(value, dtype=np.float64)
    if value.ndim == 0:
        return float(value), float(value), float(value)
    if value.shape[-1] != 3:
        raise ValueError("Prescribed displacement must be scalar or [ux, uy, uz].")
    return tuple(float(value[..., component]) for component in range(3))


def split_prescribed_force(value):
    value = np.asarray(value, dtype=np.float64)
    if value.ndim == 0:
        return float(value), float(value), float(value)
    if value.shape[-1] != 3:
        raise ValueError("Prescribed force must be scalar or [Fx, Fy, Fz].")
    return tuple(float(value[..., component]) for component in range(3))


def active_dofs(mesh, element_mask):
    return np.unique(mesh.element_dofs[element_mask].ravel())


def boundary_nodes(mesh, node_mask, length=4.0, height=4.0, depth=4.0):
    coordinates = mesh.coordinates
    tol = 1e-10
    right = np.flatnonzero(node_mask & np.isclose(coordinates[:, 0], length, atol=tol))
    top = np.flatnonzero(node_mask & np.isclose(coordinates[:, 1], height, atol=tol))
    front = np.flatnonzero(node_mask & np.isclose(coordinates[:, 2], depth, atol=tol))
    return right, top, front


def boundary_force_vector(
    mesh, node_mask, total_force, length=4.0, height=4.0, depth=4.0
):
    right_force, top_force, front_force = split_prescribed_force(total_force)
    right, top, front = boundary_nodes(mesh, node_mask, length, height, depth)
    if len(right) == 0 or len(top) == 0 or len(front) == 0:
        raise ValueError("Force loading requires active positive x/y/z faces.")
    external = np.zeros(3 * len(mesh.coordinates), dtype=np.float64)
    right_x = 3 * right
    top_y = 3 * top + 1
    front_z = 3 * front + 2
    external[right_x] = right_force / len(right)
    external[top_y] = top_force / len(top)
    external[front_z] = front_force / len(front)
    return external, right_x, top_y, front_z


def _element_response(mesh, element_ids, u, state, material, tangent):
    dofs = mesh.element_dofs[element_ids]
    u_element = u[dofs]
    strain = np.einsum("egki,ei->egk", mesh.gauss_b[element_ids], u_element)
    stress, ep_new, peeq_new, alpha_new = radial_return_np(
        strain,
        state.plastic_strain[element_ids],
        state.peeq[element_ids],
        state.back_stress[element_ids],
        material,
    )
    constitutive = None
    if tangent:
        constitutive = numerical_tangent_np(
            strain,
            state.plastic_strain[element_ids],
            state.peeq[element_ids],
            state.back_stress[element_ids],
            material,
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
    metric = np.array([1.0, 1.0, 1.0, 2.0, 2.0, 2.0])
    element_force = np.einsum(
        "egki,egk,eg->ei", b, stress * metric, det_j, optimize=True
    )
    internal = np.zeros(3 * len(mesh.coordinates), dtype=np.float64)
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


def solve_linear_system(
    stiffness,
    free,
    right_hand_side,
    solver="cg",
    tolerance=1e-6,
    max_iterations=1000,
):
    """Solve a Newton linearization with a low-memory iterative method.

    Jacobi scaling costs only one vector.  CG is used by default because the
    associative hardening tangent is expected to be symmetric positive
    definite after applying supports.  BiCGSTAB is used automatically if CG
    does not converge, which also covers small numerical asymmetries in the
    finite-difference material tangent.
    """
    matrix = stiffness[free, :][:, free].tocsr()
    if solver == "direct":
        solution = spsolve(matrix, right_hand_side)
        return solution, bool(np.all(np.isfinite(solution))), 1

    diagonal = matrix.diagonal()
    diagonal_scale = max(float(np.max(np.abs(diagonal))), 1.0)
    safe = np.abs(diagonal) > np.finfo(np.float64).eps * diagonal_scale
    inverse_diagonal = np.ones_like(diagonal)
    inverse_diagonal[safe] = 1.0 / diagonal[safe]
    preconditioner = LinearOperator(
        matrix.shape,
        matvec=lambda vector: inverse_diagonal * vector,
        dtype=matrix.dtype,
    )
    iteration_count = 0

    def count_iteration(_):
        nonlocal iteration_count
        iteration_count += 1

    methods = (cg, bicgstab) if solver == "cg" else (bicgstab, cg)
    initial = None
    for method in methods:
        solution, info = method(
            matrix,
            right_hand_side,
            x0=initial,
            rtol=tolerance,
            atol=0.0,
            maxiter=max_iterations,
            M=preconditioner,
            callback=count_iteration,
        )
        if info == 0 and np.all(np.isfinite(solution)):
            return solution, True, iteration_count
        initial = solution if np.all(np.isfinite(solution)) else None
    return solution, False, iteration_count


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
    depth,
    linear_solver,
    linear_tolerance,
    linear_max_iterations,
):
    element_mask = geometry["element_mask"]
    node_mask = geometry["node_mask"]
    active = active_dofs(mesh, element_mask)
    fixed_zero, prescribed = boundary_dofs(mesh, node_mask, length, height, depth)
    right_displacement, top_displacement, front_displacement = split_prescribed_displacement(
        target_displacement
    )
    right = np.flatnonzero(
        node_mask & np.isclose(mesh.coordinates[:, 0], length, atol=1e-10)
    )
    top = np.flatnonzero(
        node_mask & np.isclose(mesh.coordinates[:, 1], height, atol=1e-10)
    )
    front = np.flatnonzero(
        node_mask & np.isclose(mesh.coordinates[:, 2], depth, atol=1e-10)
    )
    right_x = 3 * right
    top_y = 3 * top + 1
    front_z = 3 * front + 2
    fixed = np.unique(np.r_[fixed_zero, prescribed])
    free = np.setdiff1d(active, fixed)
    u = u_old.copy()
    u[fixed_zero] = 0.0
    u[right_x] = right_displacement
    u[top_y] = top_displacement
    u[front_z] = front_displacement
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
        delta, linear_converged, _ = solve_linear_system(
            stiffness,
            free,
            -residual,
            linear_solver,
            linear_tolerance,
            linear_max_iterations,
        )
        if not linear_converged:
            break
        u[free] += delta
        u[fixed_zero] = 0.0
        u[right_x] = right_displacement
        u[top_y] = top_displacement
        u[front_z] = front_displacement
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
        [
            np.sum(internal[right_x]),
            np.sum(internal[top_y]),
            np.sum(internal[front_z]),
        ],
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
    depth,
    linear_solver,
    linear_tolerance,
    linear_max_iterations,
):
    element_mask = geometry["element_mask"]
    node_mask = geometry["node_mask"]
    active = active_dofs(mesh, element_mask)
    fixed_zero, _ = boundary_dofs(mesh, node_mask, length, height, depth)
    external, right_x, top_y, front_z = boundary_force_vector(
        mesh, node_mask, target_force, length, height, depth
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
        delta, linear_converged, _ = solve_linear_system(
            stiffness,
            free,
            -residual,
            linear_solver,
            linear_tolerance,
            linear_max_iterations,
        )
        if not linear_converged:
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
        [
            np.sum(internal[right_x]),
            np.sum(internal[top_y]),
            np.sum(internal[front_z]),
        ],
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
    depth=4.0,
    linear_solver="cg",
    linear_tolerance=1e-6,
    linear_max_iterations=1000,
):
    def recurse(u_start, state_start, start, target, recursion_level):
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
            depth,
            linear_solver,
            linear_tolerance,
            linear_max_iterations,
        )
        if result["converged"]:
            result["substeps"] = 1
            return result
        if recursion_level >= max_substep_depth:
            raise RuntimeError(
                "FEM increment failed at displacement {}; residual={:.3e}".format(
                    np.asarray(target).tolist(),
                    result["residual"],
                )
            )
        midpoint = 0.5 * (start + target)
        first = recurse(
            u_start, state_start, start, midpoint, recursion_level + 1
        )
        second = recurse(
            first["u"], first["state"], midpoint, target, recursion_level + 1
        )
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
    depth=4.0,
    linear_solver="cg",
    linear_tolerance=1e-6,
    linear_max_iterations=1000,
):
    def recurse(u_start, state_start, start, target, recursion_level):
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
            depth,
            linear_solver,
            linear_tolerance,
            linear_max_iterations,
        )
        if result["converged"]:
            result["substeps"] = 1
            return result
        if recursion_level >= max_substep_depth:
            raise RuntimeError(
                "FEM increment failed at force {}; residual={:.3e}".format(
                    np.asarray(target).tolist(),
                    result["residual"],
                )
            )
        midpoint = 0.5 * (start + target)
        first = recurse(
            u_start, state_start, start, midpoint, recursion_level + 1
        )
        second = recurse(
            first["u"], first["state"], midpoint, target, recursion_level + 1
        )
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
    depth=4.0,
    loading_mode="displacement",
    linear_solver="cg",
    linear_tolerance=1e-6,
    linear_max_iterations=1000,
):
    n_steps = len(schedule) - 1
    n_nodes = len(mesh.coordinates)
    n_elements = len(mesh.connectivity)
    n_gauss = mesh.gauss_b.shape[1]
    displacement = np.zeros((n_steps + 1, n_nodes, 3), dtype=np.float32)
    stress = np.zeros((n_steps + 1, n_elements, n_gauss, 6), dtype=np.float32)
    plastic = np.zeros_like(stress)
    peeq = np.zeros((n_steps + 1, n_elements, n_gauss), dtype=np.float32)
    back_stress = np.zeros_like(stress)
    reaction = np.zeros((n_steps + 1, 3), dtype=np.float64)
    applied_force = np.zeros((n_steps + 1, 3), dtype=np.float64)
    convergence = np.zeros((n_steps, 3), dtype=np.float64)

    u = np.zeros(3 * n_nodes, dtype=np.float64)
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
                depth,
                linear_solver,
                linear_tolerance,
                linear_max_iterations,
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
                depth,
                linear_solver,
                linear_tolerance,
                linear_max_iterations,
            )
        else:
            raise ValueError("Unknown loading mode: " + str(loading_mode))
        u, state = result["u"], result["state"]
        ids = result["element_ids"]
        displacement[step + 1] = u.reshape(-1, 3)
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
