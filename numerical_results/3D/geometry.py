from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter


@dataclass
class MeshData:
    coordinates: np.ndarray
    connectivity: np.ndarray
    element_dofs: np.ndarray
    gauss_b: np.ndarray
    det_j: np.ndarray
    gauss_coordinates: np.ndarray


def make_background_mesh(
    nx=16, ny=16, nz=16, length=4.0, height=4.0, depth=4.0
):
    """Structured H8 background mesh with 2x2x2 Gauss integration."""
    xs = np.linspace(0.0, length, nx + 1)
    ys = np.linspace(0.0, height, ny + 1)
    zs = np.linspace(0.0, depth, nz + 1)
    coordinates = np.array(
        [[x, y, z] for z in zs for y in ys for x in xs], dtype=np.float64
    )

    def node(i, j, k):
        return k * (ny + 1) * (nx + 1) + j * (nx + 1) + i

    connectivity = []
    for k in range(nz):
        for j in range(ny):
            for i in range(nx):
                connectivity.append(
                    [
                        node(i, j, k),
                        node(i + 1, j, k),
                        node(i + 1, j + 1, k),
                        node(i, j + 1, k),
                        node(i, j, k + 1),
                        node(i + 1, j, k + 1),
                        node(i + 1, j + 1, k + 1),
                        node(i, j + 1, k + 1),
                    ]
                )
    connectivity = np.asarray(connectivity, dtype=np.int64)
    element_dofs = np.stack(
        [3 * connectivity, 3 * connectivity + 1, 3 * connectivity + 2], axis=-1
    ).reshape(len(connectivity), 24)
    gauss_b, det_j, gauss_coordinates = precompute_h8(
        coordinates, connectivity
    )
    return MeshData(
        coordinates, connectivity, element_dofs, gauss_b, det_j, gauss_coordinates
    )


def precompute_h8(coordinates, connectivity):
    element_xyz = coordinates[connectivity]
    signs = np.asarray(
        [
            [-1, -1, -1],
            [1, -1, -1],
            [1, 1, -1],
            [-1, 1, -1],
            [-1, -1, 1],
            [1, -1, 1],
            [1, 1, 1],
            [-1, 1, 1],
        ],
        dtype=np.float64,
    )
    g = 1.0 / np.sqrt(3.0)
    gauss_points = g * signs
    n_elem = len(connectivity)
    b_all = np.zeros((n_elem, 8, 6, 24), dtype=np.float64)
    det_all = np.zeros((n_elem, 8), dtype=np.float64)
    coord_all = np.zeros((n_elem, 8, 3), dtype=np.float64)
    for gp, (xi, eta, zeta) in enumerate(gauss_points):
        local = np.asarray([xi, eta, zeta])
        shape = np.prod(1.0 + signs * local[None], axis=1) / 8.0
        derivatives = np.empty((8, 3), dtype=np.float64)
        derivatives[:, 0] = (
            signs[:, 0]
            * (1.0 + signs[:, 1] * eta)
            * (1.0 + signs[:, 2] * zeta)
            / 8.0
        )
        derivatives[:, 1] = (
            signs[:, 1]
            * (1.0 + signs[:, 0] * xi)
            * (1.0 + signs[:, 2] * zeta)
            / 8.0
        )
        derivatives[:, 2] = (
            signs[:, 2]
            * (1.0 + signs[:, 0] * xi)
            * (1.0 + signs[:, 1] * eta)
            / 8.0
        )
        jacobian = np.einsum("eia,ib->eab", element_xyz, derivatives)
        det = np.linalg.det(jacobian)
        if np.any(det <= 0.0):
            raise ValueError("Background mesh contains a non-positive hexahedron.")
        # grad(N) = dN/dxi @ inv(J) for J_ab = dx_a / dxi_b.
        gradients = np.einsum(
            "ib,eba->eia", derivatives, np.linalg.inv(jacobian)
        )
        b = b_all[:, gp]
        b[:, 0, 0::3] = gradients[:, :, 0]
        b[:, 1, 1::3] = gradients[:, :, 1]
        b[:, 2, 2::3] = gradients[:, :, 2]
        b[:, 3, 0::3] = 0.5 * gradients[:, :, 1]
        b[:, 3, 1::3] = 0.5 * gradients[:, :, 0]
        b[:, 4, 1::3] = 0.5 * gradients[:, :, 2]
        b[:, 4, 2::3] = 0.5 * gradients[:, :, 1]
        b[:, 5, 0::3] = 0.5 * gradients[:, :, 2]
        b[:, 5, 2::3] = 0.5 * gradients[:, :, 0]
        det_all[:, gp] = det
        coord_all[:, gp] = np.einsum("i,eia->ea", shape, element_xyz)
    return b_all, det_all, coord_all


def _structured_node_grid(mesh):
    xs = np.unique(mesh.coordinates[:, 0])
    ys = np.unique(mesh.coordinates[:, 1])
    zs = np.unique(mesh.coordinates[:, 2])
    if len(xs) * len(ys) * len(zs) != len(mesh.coordinates):
        raise ValueError("GRF geometry requires a structured 3D mesh.")
    return len(xs), len(ys), len(zs)


def build_grf_geometry(
    mesh,
    rng,
    length=4.0,
    height=4.0,
    depth=4.0,
    alpha=10.0,
    tau=7.0,
    hole_frac=0.12,
    max_attempts=100,
):
    """Generate a smooth random 3D void while retaining all six outer faces."""
    nx, ny, nz = _structured_node_grid(mesh)
    sigma = max(0.7, min(nx, ny, nz) / max(tau, 1.0))
    padding = max(1, min(nx, ny, nz) // 6)
    for _ in range(max_attempts):
        field = gaussian_filter(
            rng.standard_normal((nz, ny, nx)), sigma=sigma, mode="reflect"
        )
        interior = np.zeros_like(field, dtype=bool)
        core = tuple(slice(padding, -padding) for _ in range(3))
        core_values = field[core]
        if core_values.size == 0:
            raise ValueError("3D GRF grid is too small for boundary padding.")
        interior[core] = core_values <= np.quantile(
            core_values, np.clip(hole_frac, 0.01, 0.8)
        )
        solid_node_mask = (~interior).reshape(-1)
        element_mask = np.all(solid_node_mask[mesh.connectivity], axis=1)
        node_mask = np.zeros(len(mesh.coordinates), dtype=bool)
        node_mask[np.unique(mesh.connectivity[element_mask])] = True
        if _valid_geometry(
            mesh, element_mask, node_mask, length, height, depth
        ):
            return {
                "element_mask": element_mask,
                "node_mask": node_mask,
                "r0": hole_frac,
                "amplitude": float(field.std()),
                "cosine": np.asarray([alpha, tau], dtype=np.float64),
                "sine": np.asarray([], dtype=np.float64),
            }
    raise RuntimeError("Unable to sample a valid 3D GRF geometry.")


def _spherical_geometry(mesh, center, radius, length, height, depth):
    gp_radius = np.linalg.norm(mesh.gauss_coordinates - center, axis=-1)
    element_mask = np.all(gp_radius >= radius, axis=1)
    node_mask = np.zeros(len(mesh.coordinates), dtype=bool)
    node_mask[np.unique(mesh.connectivity[element_mask])] = True
    if not _valid_geometry(mesh, element_mask, node_mask, length, height, depth):
        raise RuntimeError("Spherical-hole geometry is not valid.")
    return {
        "element_mask": element_mask,
        "node_mask": node_mask,
        "r0": radius,
        "amplitude": 0.0,
        "cosine": np.asarray(center, dtype=np.float64),
        "sine": np.asarray([], dtype=np.float64),
    }


def build_center_sphere_geometry(
    mesh, length=4.0, height=4.0, depth=4.0, radius=0.65
):
    return _spherical_geometry(
        mesh,
        np.asarray([length / 2.0, height / 2.0, depth / 2.0]),
        radius,
        length,
        height,
        depth,
    )


def build_octant_sphere_geometry(
    mesh, length=4.0, height=4.0, depth=4.0, radius=0.65
):
    return _spherical_geometry(
        mesh, np.zeros(3), radius, length, height, depth
    )


# Backward-compatible names used by older launch scripts.
build_center_circle_geometry = build_center_sphere_geometry
build_quarter_circle_geometry = build_octant_sphere_geometry


def _valid_geometry(mesh, element_mask, node_mask, length, height, depth):
    if element_mask.sum() == 0:
        return False
    xyz = mesh.coordinates
    bounds = ((0, 0.0), (0, length), (1, 0.0), (1, height), (2, 0.0), (2, depth))
    if any(
        not np.any(node_mask & np.isclose(xyz[:, axis], value, atol=1e-12))
        for axis, value in bounds
    ):
        return False
    active = np.flatnonzero(element_mask)
    node_to_elements = {}
    for element in active:
        for node in mesh.connectivity[element]:
            node_to_elements.setdefault(int(node), []).append(int(element))
    seen = {int(active[0])}
    frontier = [int(active[0])]
    while frontier:
        element = frontier.pop()
        for node in mesh.connectivity[element]:
            for neighbor in node_to_elements[int(node)]:
                if neighbor not in seen:
                    seen.add(neighbor)
                    frontier.append(neighbor)
    return len(seen) == len(active)


def interpolate_control_points(values, n_steps=40):
    control_t = np.linspace(0.0, 1.0, len(values))
    target_t = np.linspace(0.0, 1.0, n_steps + 1)
    values = np.asarray(values, dtype=float)
    return np.stack(
        [
            np.interp(target_t, control_t, values[:, component])
            for component in range(values.shape[1])
        ],
        axis=-1,
    )


def _nonproportional_loading_points(rng):
    final = rng.uniform(0.6, 1.0, size=3)
    points = [np.zeros(3)]
    for fraction in np.sort(rng.uniform(0.18, 0.82, size=4)):
        point = np.minimum(final * fraction * rng.uniform(0.25, 1.25, 3), final * 0.95)
        points.append(np.maximum(point, points[-1] + 0.02))
    points.append(final)
    return np.asarray(points)


def _loading_unloading_points(rng):
    peak = rng.uniform(0.65, 1.0, size=3)
    return np.asarray(
        [
            np.zeros(3),
            peak * rng.uniform([0.2, 0.5, 0.3], [0.55, 0.9, 0.7]),
            peak * rng.uniform([0.55, 0.2, 0.5], [0.9, 0.55, 0.9]),
            peak,
            peak * rng.uniform(0.0, 0.3, size=3),
            peak * rng.uniform(0.45, 0.85, size=3),
        ]
    )


def _cycling_points(rng, return_to_zero=True):
    count = int(rng.integers(4, 8))
    vertices = rng.normal(size=(count, 3))
    vertices /= np.linalg.norm(vertices, axis=1, keepdims=True).clip(1e-12)
    vertices *= rng.uniform(0.45, 1.0, size=(count, 1))
    points = np.vstack((np.zeros(3), vertices, vertices[0]))
    if return_to_zero:
        points = np.vstack((points, np.zeros(3)))
    return points


def make_load_path(path_type, rng, n_steps=40):
    if path_type == "nonproportional":
        values = _nonproportional_loading_points(rng)
    elif path_type == "loading_unloading":
        values = _loading_unloading_points(rng)
    elif path_type == "cycling":
        values = _cycling_points(rng)
    elif path_type == "open_cycling":
        values = _cycling_points(rng, return_to_zero=False)
    else:
        raise ValueError("Unknown load path type: " + str(path_type))
    return interpolate_control_points(values, n_steps)
