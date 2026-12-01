import argparse
import csv
import glob
import os
import time
from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve

try:
    import pyvista as pv
except ImportError:
    pv = None


@dataclass
class Material:
    young: float = 1000.0
    poisson: float = 0.3
    yield_stress: float = 50.0
    hardening: float = 500.0
    law: str = "isotropic"
    isotropic_hardening: Optional[float] = None
    kinematic_hardening: Optional[float] = None
    hardening_model: str = "linear"
    saturation_stress: float = 500.0
    saturation_rate: float = 1.0
    return_mapping_iterations: int = 20

    @property
    def mu(self):
        return self.young / (2.0 * (1.0 + self.poisson))

    @property
    def lame(self):
        return self.young * self.poisson / ((1.0 + self.poisson) * (1.0 - 2.0 * self.poisson))

    def h_iso(self, peeq):
        if self.law not in ("isotropic", "mixed"):
            return 0.0
        if self.hardening_model == "nonlinear":
            return self.saturation_stress * self.saturation_rate * np.exp(-self.saturation_rate * peeq)
        return self.hardening if self.isotropic_hardening is None else self.isotropic_hardening

    def h_kin(self):
        if self.law not in ("kinematic", "mixed"):
            return 0.0
        return self.hardening if self.kinematic_hardening is None else self.kinematic_hardening

    def flow_stress(self, peeq):
        if self.law not in ("isotropic", "mixed"):
            return self.yield_stress
        if self.hardening_model == "nonlinear":
            return self.yield_stress + self.saturation_stress * (
                1.0 - np.exp(-self.saturation_rate * peeq)
            )
        return self.yield_stress + self.h_iso(peeq) * peeq


def tensor_inner(a, b):
    return a[..., 0] * b[..., 0] + a[..., 1] * b[..., 1] + a[..., 2] * b[..., 2] + 2.0 * a[..., 3] * b[..., 3]


def elastic_stress(strain, mat):
    trace = strain[0] + strain[1] + strain[2]
    return np.array([
        mat.lame * trace + 2.0 * mat.mu * strain[0],
        mat.lame * trace + 2.0 * mat.mu * strain[1],
        mat.lame * trace + 2.0 * mat.mu * strain[2],
        2.0 * mat.mu * strain[3],
    ])


def deviatoric(stress):
    mean = (stress[0] + stress[1] + stress[2]) / 3.0
    return np.array([stress[0] - mean, stress[1] - mean, stress[2] - mean, stress[3]])


def mises(stress):
    dev = deviatoric(stress)
    return np.sqrt(1.5 * tensor_inner(dev, dev))


def alpha_mises(alpha):
    alpha = np.asarray(alpha)
    mean = (alpha[..., 0] + alpha[..., 1] + alpha[..., 2]) / 3.0
    dev11 = alpha[..., 0] - mean
    dev22 = alpha[..., 1] - mean
    dev33 = alpha[..., 2] - mean
    return np.sqrt(1.5 * (dev11**2 + dev22**2 + dev33**2 + 2.0 * alpha[..., 3] ** 2))


def material_update(strain, ep_old, peeq_old, alpha_old, mat):
    sigma_trial = elastic_stress(strain - ep_old, mat)
    dev = deviatoric(sigma_trial)
    ep_new = ep_old.copy()
    peeq_new = float(peeq_old)
    alpha_new = alpha_old.copy()

    alpha_dev = deviatoric(alpha_old)
    if mat.law == "isotropic":
        alpha_dev = np.zeros_like(alpha_dev)
    xi = dev - alpha_dev
    norm_xi = max(np.sqrt(tensor_inner(xi, xi)), 1e-14)
    flow = mat.flow_stress(peeq_old)
    f_trial = np.sqrt(1.5) * norm_xi - flow
    if f_trial <= 1e-12:
        return sigma_trial, ep_new, peeq_new, alpha_new
    n = xi / norm_xi
    h_kin = mat.h_kin()
    if mat.hardening_model == "linear":
        # Linear isotropic/kinematic hardening has an exact radial-return solution.
        dpeeq = f_trial / (3.0 * mat.mu + h_kin + mat.h_iso(peeq_old))
    else:
        dpeeq = max(f_trial / (3.0 * mat.mu + h_kin + mat.h_iso(peeq_old)), 0.0)
        for _ in range(mat.return_mapping_iterations):
            peeq_trial = peeq_old + dpeeq
            residual = np.sqrt(1.5) * norm_xi - (3.0 * mat.mu + h_kin) * dpeeq - mat.flow_stress(peeq_trial)
            if abs(residual) <= 1e-12 * max(1.0, flow):
                break
            tangent = -(3.0 * mat.mu + h_kin + mat.h_iso(peeq_trial))
            dpeeq = max(dpeeq - residual / tangent, 0.0)
    ep_new += np.sqrt(1.5) * n * dpeeq
    peeq_new += dpeeq
    sigma_new = elastic_stress(strain - ep_new, mat)
    if mat.law in ("kinematic", "mixed"):
        alpha_new = alpha_dev + np.sqrt(2.0 / 3.0) * h_kin * n * dpeeq
    return sigma_new, ep_new, peeq_new, alpha_new


def timed_material_update(strain, ep_old, peeq_old, alpha_old, mat, timings=None):
    if timings is None:
        return material_update(strain, ep_old, peeq_old, alpha_old, mat)
    start = time.perf_counter()
    result = material_update(strain, ep_old, peeq_old, alpha_old, mat)
    timings["constitutive_time_s"] += time.perf_counter() - start
    return result


def numerical_tangent(strain, ep_old, peeq_old, alpha_old, mat, timings=None):
    """Closed-form algorithmic tangent for the radial-return update."""
    mu, lam = mat.mu, mat.lame
    c = np.array([
        [lam + 2.0 * mu, lam, lam, 0.0],
        [lam, lam + 2.0 * mu, lam, 0.0],
        [lam, lam, lam + 2.0 * mu, 0.0],
        [0.0, 0.0, 0.0, 2.0 * mu],
    ])
    sigma_trial = elastic_stress(strain - ep_old, mat)
    dev = deviatoric(sigma_trial)
    alpha_dev = np.zeros(4) if mat.law == "isotropic" else deviatoric(alpha_old)
    xi = dev - alpha_dev
    norm_xi = max(np.sqrt(tensor_inner(xi, xi)), 1e-14)
    flow = mat.flow_stress(peeq_old)
    f_trial = np.sqrt(1.5) * norm_xi - flow
    if f_trial <= 1e-12:
        return c

    h_kin = mat.h_kin()
    if mat.hardening_model == "linear":
        dpeeq = f_trial / (3.0 * mu + h_kin + mat.h_iso(peeq_old))
    else:
        dpeeq = max(f_trial / (3.0 * mu + h_kin + mat.h_iso(peeq_old)), 0.0)
        for _ in range(mat.return_mapping_iterations):
            peeq_trial = peeq_old + dpeeq
            residual = np.sqrt(1.5) * norm_xi - (3.0 * mu + h_kin) * dpeeq - mat.flow_stress(peeq_trial)
            if abs(residual) <= 1e-12 * max(1.0, flow):
                break
            dpeeq = max(dpeeq + residual / (3.0 * mu + h_kin + mat.h_iso(peeq_trial)), 0.0)

    n = xi / norm_xi
    pdev = np.array([
        [2/3, -1/3, -1/3, 0.0],
        [-1/3, 2/3, -1/3, 0.0],
        [-1/3, -1/3, 2/3, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ])
    metric = np.diag([1.0, 1.0, 1.0, 2.0])
    pc = pdev @ c
    grad_r = n @ metric @ pc
    denom = 3.0 * mu + h_kin + mat.h_iso(peeq_old + dpeeq)
    grad_dpeeq = np.sqrt(1.5) * grad_r / denom
    return c - 2.0 * mu * np.sqrt(1.5) * (
        np.outer(n, grad_dpeeq)
        + (dpeeq / norm_xi) * (pc - np.outer(n, grad_r))
    )


def elastic_matrix(mat):
    mu, lam = mat.mu, mat.lame
    return np.array([
        [lam + 2.0 * mu, lam, lam, 0.0],
        [lam, lam + 2.0 * mu, lam, 0.0],
        [lam, lam, lam + 2.0 * mu, 0.0],
        [0.0, 0.0, 0.0, 2.0 * mu],
    ])


def material_update_batch(strain, ep_old, peeq_old, alpha_old, mat, need_tangent=True):
    """Vectorized radial return for every element/Gauss point in one call."""
    c = elastic_matrix(mat)
    sigma_trial = np.einsum("ij,...j->...i", c, strain - ep_old)
    mean = np.mean(sigma_trial[..., :3], axis=-1)
    dev = sigma_trial.copy()
    dev[..., :3] -= mean[..., None]

    if mat.law == "isotropic":
        alpha_dev = np.zeros_like(alpha_old)
    else:
        alpha_mean = np.mean(alpha_old[..., :3], axis=-1)
        alpha_dev = alpha_old.copy()
        alpha_dev[..., :3] -= alpha_mean[..., None]
    xi = dev - alpha_dev
    norm_xi = np.sqrt(np.maximum(np.einsum("...i,i,...i->...", xi, np.array([1., 1., 1., 2.]), xi), 1e-28))
    trial_eff = np.sqrt(1.5) * norm_xi
    flow = np.broadcast_to(mat.flow_stress(peeq_old), peeq_old.shape)
    yielded = trial_eff > flow + 1e-12
    dpeeq = np.zeros_like(peeq_old)
    h_kin = mat.h_kin()

    if np.any(yielded):
        if mat.hardening_model == "linear":
            dpeeq[yielded] = (trial_eff[yielded] - flow[yielded]) / (
                3.0 * mat.mu + h_kin + mat.h_iso(peeq_old[yielded])
            )
        else:
            dg = np.maximum(
                (trial_eff[yielded] - flow[yielded]) /
                (3.0 * mat.mu + h_kin + mat.h_iso(peeq_old[yielded])), 0.0
            )
            p0 = peeq_old[yielded]
            qtr = trial_eff[yielded]
            flow0 = flow[yielded]
            for _ in range(mat.return_mapping_iterations):
                p = p0 + dg
                residual = qtr - (3.0 * mat.mu + h_kin) * dg - mat.flow_stress(p)
                if np.max(np.abs(residual) / np.maximum(1.0, np.abs(flow0))) <= 1e-12:
                    break
                dg = np.maximum(dg + residual / (3.0 * mat.mu + h_kin + mat.h_iso(p)), 0.0)
            dpeeq[yielded] = dg

    n = xi / norm_xi[..., None]
    plastic_increment = np.sqrt(1.5) * n * dpeeq[..., None]
    ep_new = ep_old + plastic_increment
    peeq_new = peeq_old + dpeeq
    stress = sigma_trial - 2.0 * mat.mu * plastic_increment
    alpha_new = alpha_old.copy()
    if mat.law in ("kinematic", "mixed"):
        alpha_new[yielded] = alpha_dev[yielded] + (
            np.sqrt(2.0 / 3.0) * h_kin * n[yielded] * dpeeq[yielded, None]
        )

    tangent = None
    if need_tangent:
        tangent = np.broadcast_to(c, strain.shape[:-1] + c.shape).copy()
        if np.any(yielded):
            pdev = np.array([
                [2/3, -1/3, -1/3, 0.0],
                [-1/3, 2/3, -1/3, 0.0],
                [-1/3, -1/3, 2/3, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ])
            metric = np.diag([1.0, 1.0, 1.0, 2.0])
            pc = pdev @ c
            ny = n[yielded]
            grad_r = np.einsum("...i,ij,jk->...k", ny, metric, pc)
            denom = np.broadcast_to(
                3.0 * mat.mu + h_kin + mat.h_iso(peeq_new[yielded]),
                peeq_new[yielded].shape,
            )
            grad_dg = np.sqrt(1.5) * grad_r / denom[..., None]
            outer_ndg = np.einsum("...i,...j->...ij", ny, grad_dg)
            outer_nr = np.einsum("...i,...j->...ij", ny, grad_r)
            tangent[yielded] = c - 2.0 * mat.mu * np.sqrt(1.5) * (
                outer_ndg + (dpeeq[yielded] / norm_xi[yielded])[..., None, None] *
                (pc - outer_nr)
            )
    return stress, ep_new, peeq_new, alpha_new, tangent


def make_box_mesh(nx, ny, lx, ly):
    xs = np.linspace(0.0, lx, nx + 1)
    ys = np.linspace(0.0, ly, ny + 1)
    points = np.array([[x, y] for y in ys for x in xs], dtype=float)

    def node_id(i, j):
        return j * (nx + 1) + i

    cells = []
    for j in range(ny):
        for i in range(nx):
            cells.append([node_id(i, j), node_id(i + 1, j), node_id(i + 1, j + 1), node_id(i, j + 1)])
    return points, np.asarray(cells, dtype=int)


def compact_mesh(points, cells):
    used = np.unique(cells.ravel())
    remap = -np.ones(len(points), dtype=int)
    remap[used] = np.arange(len(used))
    return points[used], remap[cells]


def make_plate_hole_mesh(nx, ny, lx, ly, radius, center=None):
    points, cells = make_box_mesh(nx, ny, lx, ly)
    cx, cy = center if center is not None else (0.5 * lx, 0.5 * ly)
    centers = points[cells].mean(axis=1)
    keep = (centers[:, 0] - cx) ** 2 + (centers[:, 1] - cy) ** 2 >= radius ** 2
    if np.all(keep):
        raise ValueError("Hole radius is too small for this mesh; no elements were removed.")
    return compact_mesh(points, cells[keep])


def write_inp(path, points, cells):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write("*Node\n")
        for i, p in enumerate(points, start=1):
            f.write("{}, {:.16g}, {:.16g}\n".format(i, p[0], p[1]))
        f.write("*Element, type=CPE4\n")
        for i, conn in enumerate(cells, start=1):
            f.write("{}, {}\n".format(i, ", ".join(str(v + 1) for v in conn)))


def shape_grad_nat(xi, eta):
    return np.array([
        [-(1.0 - eta) / 4.0, -(1.0 - xi) / 4.0],
        [ (1.0 - eta) / 4.0, -(1.0 + xi) / 4.0],
        [ (1.0 + eta) / 4.0,  (1.0 + xi) / 4.0],
        [-(1.0 + eta) / 4.0,  (1.0 - xi) / 4.0],
    ], dtype=float)


def b_matrix(element_points, xi, eta):
    grad_nat = shape_grad_nat(xi, eta)
    jac = element_points.T @ grad_nat
    det_j = np.linalg.det(jac)
    if det_j <= 0.0:
        raise ValueError("Element has non-positive Jacobian.")
    grad = grad_nat @ np.linalg.inv(jac)
    b = np.zeros((4, 8), dtype=float)
    for a, (dnx, dny) in enumerate(grad):
        col = 2 * a
        b[0, col] = dnx
        b[1, col + 1] = dny
        b[3, col] = 0.5 * dny
        b[3, col + 1] = 0.5 * dnx
    return b, det_j


def gauss_points():
    a = 1.0 / np.sqrt(3.0)
    return [(xi, eta, 1.0) for xi in (-a, a) for eta in (-a, a)]


def plate_hole_bcs(points, ly, applied_disp):
    tol = 1e-10
    fixed = {}
    for n, (x, y) in enumerate(points):
        if abs(x) < tol:
            fixed[2 * n] = 0.0
        if abs(y) < tol:
            fixed[2 * n + 1] = 0.0
        if abs(y - ly) < tol:
            fixed[2 * n + 1] = applied_disp
    return fixed


_GEOMETRY_CACHE = {}


def prepare_geometry(points, cells):
    """Cache all load-step-invariant element geometry and sparse indices."""
    key = (id(points), id(cells))
    cached = _GEOMETRY_CACHE.get(key)
    if cached is not None:
        return cached
    gps = gauss_points()
    b_all = np.empty((len(cells), len(gps), 4, 8))
    det_all = np.empty((len(cells), len(gps)))
    for e, conn in enumerate(cells):
        xe = points[conn]
        for g, (xi, eta, _) in enumerate(gps):
            b_all[e, g], det_all[e, g] = b_matrix(xe, xi, eta)
    dofs = (2 * cells[..., None] + np.arange(2)).reshape(len(cells), 8)
    rows = np.repeat(dofs, 8, axis=1).ravel()
    cols = np.tile(dofs, (1, 8)).ravel()
    cached = (b_all, det_all, dofs, rows, cols)
    _GEOMETRY_CACHE.clear()
    _GEOMETRY_CACHE[key] = cached
    return cached


def assemble(points, cells, u, states, mat, update_states=False, need_stiffness=True, timings=None):
    ndof = 2 * len(points)
    ep_old, peeq_old, alpha_old = states
    b_all, det_all, dofs, rows, cols = prepare_geometry(points, cells)
    strain = np.einsum("egij,ej->egi", b_all, u[dofs])

    start = time.perf_counter()
    sigma, ep_new, peeq_new, alpha_new, tangent = material_update_batch(
        strain, ep_old, peeq_old, alpha_old, mat, need_stiffness
    )
    if timings is not None:
        timings["constitutive_time_s"] += time.perf_counter() - start

    weight_vec = np.array([1.0, 1.0, 1.0, 2.0])
    element_force = np.einsum("egki,egk,eg->ei", b_all, sigma * weight_vec, det_all)
    fint = np.bincount(dofs.ravel(), weights=element_force.ravel(), minlength=ndof)

    ktan = None
    if need_stiffness:
        weighted_tangent = weight_vec[:, None] * tangent
        tangent_b = np.einsum("egab,egbj->egaj", weighted_tangent, b_all)
        ke = np.einsum("egai,egaj,eg->eij", b_all, tangent_b, det_all)
        ktan = coo_matrix((ke.ravel(), (rows, cols)), shape=(ndof, ndof)).tocsr()

    dev = sigma.copy()
    dev[..., :3] -= np.mean(sigma[..., :3], axis=-1)[..., None]
    mises_gp = np.sqrt(1.5 * np.einsum("...i,i,...i->...", dev, weight_vec, dev))
    out = {
        "mises": np.mean(mises_gp, axis=1),
        "peeq": np.mean(peeq_new, axis=1),
        "s12": np.mean(sigma[..., 3], axis=1),
        "alpha": np.mean(alpha_new, axis=1),
    }
    if not update_states:
        ep_new, peeq_new, alpha_new = ep_old, peeq_old, alpha_old
    return fint, ktan, (ep_new, peeq_new, alpha_new), out


def solve_step(points, cells, u, states, mat, ly, applied_disp, max_iter, tol):
    step_start = time.perf_counter()
    timings = {"constitutive_time_s": 0.0}
    fixed = plate_hole_bcs(points, ly, applied_disp)
    fixed_dofs = np.array(sorted(fixed), dtype=int)
    fixed_vals = np.array([fixed[d] for d in fixed_dofs], dtype=float)
    all_dofs = np.arange(2 * len(points))
    free_dofs = np.setdiff1d(all_dofs, fixed_dofs)
    u = u.copy()
    u[fixed_dofs] = fixed_vals

    for itr in range(max_iter):
        fint, ktan, _, _ = assemble(points, cells, u, states, mat, update_states=False, timings=timings)
        residual = fint[free_dofs]
        if np.linalg.norm(residual) < tol:
            break
        kff = ktan[free_dofs, :][:, free_dofs]
        du = spsolve(kff, -residual)
        u[free_dofs] += du
        u[fixed_dofs] = fixed_vals
        if np.linalg.norm(du) < tol * max(1.0, np.linalg.norm(u)):
            break

    fint, _, new_states, cell_out = assemble(
        points, cells, u, states, mat, update_states=True, need_stiffness=False, timings=timings
    )
    top_dofs = [2 * n + 1 for n, p in enumerate(points) if abs(p[1] - ly) < 1e-10]
    total_time = time.perf_counter() - step_start
    timings["total_time_s"] = total_time
    timings["equilibrium_time_s"] = max(0.0, total_time - timings["constitutive_time_s"])
    return u, new_states, cell_out, float(np.sum(fint[top_dofs])), itr + 1, timings


def save_vtk(path, points, cells, u, cell_out):
    if pv is None:
        return
    vtk_points = np.column_stack((points, np.zeros(len(points))))
    vtk_cells = np.concatenate([np.full((len(cells), 1), 4, dtype=np.int32), cells], axis=1).ravel()
    grid = pv.UnstructuredGrid(vtk_cells, np.full(len(cells), 9, dtype=np.uint8), vtk_points)
    grid.point_data["Ux"] = u[0::2]
    grid.point_data["Uy"] = u[1::2]
    grid.cell_data["Mises"] = cell_out["mises"]
    grid.cell_data["PEEQ"] = cell_out["peeq"]
    grid.cell_data["S12"] = cell_out["s12"]
    for idx, name in enumerate(["Alpha11", "Alpha22", "Alpha33", "Alpha12"]):
        grid.cell_data[name] = cell_out["alpha"][:, idx]
    grid.save(path)


def add_error_columns(row, name, dem_values, fem_values):
    abs_error = np.abs(np.asarray(dem_values) - np.asarray(fem_values))
    mean_abs = float(np.mean(abs_error))
    scale = max(float(np.mean(np.abs(fem_values))), 1e-12)
    row[name + "_mean_abs"] = mean_abs
    row[name + "_rel_l1"] = mean_abs / scale
    row[name + "_rel_l1_percent"] = 100.0 * row[name + "_rel_l1"]


def compare_dem(step, dem_pattern, points, cells, u, cell_out):
    if not dem_pattern:
        return None
    matches = sorted(glob.glob(dem_pattern.format(step=step, i=step)))
    if not matches:
        return None
    path = matches[0]
    row = {"step": step, "path": path, "status": "ok"}
    if path.lower().endswith(".npz"):
        data = np.load(path)
        if data["points"].shape != points.shape or data["cells"].shape != cells.shape:
            return {"step": step, "path": path, "status": "mesh-mismatch"}
        dem_u = np.asarray(data["U"])
        fem_u = np.column_stack((u[0::2], u[1::2]))
        add_error_columns(row, "U_magnitude", np.linalg.norm(dem_u, axis=1), np.linalg.norm(fem_u, axis=1))
        add_error_columns(row, "PEEQ", data["peeq"].reshape(-1), cell_out["peeq"])
        add_error_columns(row, "Mises", data["mises"].reshape(-1), cell_out["mises"])
        add_error_columns(row, "Q_mises", alpha_mises(data["alpha"]), alpha_mises(cell_out["alpha"]))
        return row
    if pv is None:
        return None
    grid = pv.read(path)
    dem_u = np.column_stack((np.asarray(grid.point_data["Ux"]), np.asarray(grid.point_data["Uy"])))
    fem_u = np.column_stack((u[0::2], u[1::2]))
    add_error_columns(row, "U_magnitude", np.linalg.norm(dem_u, axis=1), np.linalg.norm(fem_u, axis=1))
    add_error_columns(row, "PEEQ", np.asarray(grid.cell_data["PEEQ"]), cell_out["peeq"])
    add_error_columns(row, "Mises", np.asarray(grid.cell_data["Mises"]), cell_out["mises"])
    dem_alpha = np.column_stack([
        np.asarray(grid.cell_data[name]) for name in ["Alpha11", "Alpha22", "Alpha33", "Alpha12"]
    ])
    add_error_columns(row, "Q_mises", alpha_mises(dem_alpha), alpha_mises(cell_out["alpha"]))
    return row


def write_csv(path, rows):
    if not rows:
        return
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def default_plate_schedule():
    points = [0.0]
    segments = [(0.0, 1.0), (1.0, -1.0), (-1.0, 1.0), (1.0, 0.0)]
    for start, end in segments:
        points.extend(np.linspace(start, end, 11)[1:].tolist())
    return points


def run(args):
    points, cells = make_plate_hole_mesh(args.nx, args.ny, args.lx, args.ly, args.hole_radius)
    os.makedirs(args.outdir, exist_ok=True)
    if args.write_inp:
        write_inp(os.path.join(args.outdir, "Hole.inp"), points, cells)

    mat = Material(
        args.young,
        args.poisson,
        args.yield_stress,
        args.hardening,
        args.law,
        args.isotropic_hardening_modulus,
        args.kinematic_hardening_modulus,
        args.hardening_model,
        args.saturation_stress,
        args.saturation_rate,
        args.return_mapping_iterations,
    )
    ngp = len(gauss_points())
    states = (
        np.zeros((len(cells), ngp, 4), dtype=float),
        np.zeros((len(cells), ngp), dtype=float),
        np.zeros((len(cells), ngp, 4), dtype=float),
    )
    u = np.zeros(2 * len(points), dtype=float)
    schedule = args.disp_schedule or default_plate_schedule()
    rows, cmp_rows = [], []
    for step, disp in enumerate(schedule[1:], start=1):
        u, states, cell_out, reaction, niter, timings = solve_step(
            points, cells, u, states, mat, args.ly, disp, args.max_iter, args.tol
        )
        rows.append({
            "step": step,
            "applied_disp": disp,
            "engineering_strain": disp / args.ly,
            "mean_mises": float(np.mean(cell_out["mises"])),
            "mean_peeq": float(np.mean(cell_out["peeq"])),
            "top_reaction_y": reaction,
            "nominal_stress": reaction / args.lx,
            "newton_iterations": niter,
            "fem_constitutive_time_s": timings["constitutive_time_s"],
            "fem_equilibrium_time_s": timings["equilibrium_time_s"],
            "fem_total_time_s": timings["total_time_s"],
        })
        if not args.timing_only:
            save_vtk(os.path.join(args.outdir, "FEM_Step{}Results.vtk".format(step)), points, cells, u, cell_out)
            cmp = compare_dem(step, args.dem_vtk_pattern, points, cells, u, cell_out)
            if cmp is not None:
                cmp_rows.append(cmp)
        print("FEM plate-hole step {}: disp={}, SvM(mean)={:.6g}, PEEQ(mean)={:.6g}".format(
            step, disp, rows[-1]["mean_mises"], rows[-1]["mean_peeq"]
        ))

    write_csv(os.path.join(args.outdir, "fem_stress_strain.csv"), rows)
    if cmp_rows:
        write_csv(os.path.join(args.outdir, "fem_dem_comparison.csv"), cmp_rows)


def parse_args():
    parser = argparse.ArgumentParser(description="Pure 2D FEM validator for the plate-with-hole DEM example.")
    parser.add_argument("--outdir", default="./FEM_Validation")
    parser.add_argument("--nx", type=int, default=100)
    parser.add_argument("--ny", type=int, default=100)
    parser.add_argument("--lx", type=float, default=4.0)
    parser.add_argument("--ly", type=float, default=4.0)
    parser.add_argument("--hole-radius", type=float, default=0.65)
    parser.add_argument("--young", type=float, default=1000.0)
    parser.add_argument("--poisson", type=float, default=0.3)
    parser.add_argument("--yield-stress", type=float, default=50.0)
    parser.add_argument("--hardening-modulus", "--hardening", dest="hardening", type=float, default=500.0)
    parser.add_argument("--law", choices=["isotropic", "kinematic", "mixed"], default="mixed")
    parser.add_argument("--isotropic-hardening-modulus", type=float, default=None)
    parser.add_argument("--kinematic-hardening-modulus", type=float, default=None)
    parser.add_argument("--hardening-model", choices=["linear", "nonlinear"], default="linear")
    parser.add_argument("--saturation-stress", type=float, default=500.0)
    parser.add_argument("--saturation-rate", type=float, default=1.0)
    parser.add_argument("--return-mapping-iterations", type=int, default=20)
    parser.add_argument("--disp-schedule", type=float, nargs="+", default=None)
    parser.add_argument("--max-iter", type=int, default=20)
    parser.add_argument("--tol", type=float, default=1e-8)
    parser.add_argument("--write-inp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--dem-vtk-pattern", default=None)
    parser.add_argument(
        "--timing-only",
        action="store_true",
        help="Keep solver/timing calculations but skip per-step VTK files.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
