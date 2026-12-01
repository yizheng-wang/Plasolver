from dataclasses import dataclass

import numpy as np
from scipy.fftpack import idct


@dataclass
class MeshData:
    coordinates: np.ndarray
    connectivity: np.ndarray
    element_dofs: np.ndarray
    gauss_b: np.ndarray
    det_j: np.ndarray
    gauss_coordinates: np.ndarray


def make_background_mesh(nx=32, ny=32, length=4.0, height=4.0):
    xs = np.linspace(0.0, length, nx + 1)
    ys = np.linspace(0.0, height, ny + 1)
    coordinates = np.array([[x, y] for y in ys for x in xs], dtype=np.float64)

    def node(i, j):
        return j * (nx + 1) + i

    connectivity = []
    for j in range(ny):
        for i in range(nx):
            lower_left = node(i, j)
            lower_right = node(i + 1, j)
            upper_right = node(i + 1, j + 1)
            upper_left = node(i, j + 1)
            connectivity.append([lower_left, lower_right, upper_right, upper_left])
    connectivity = np.asarray(connectivity, dtype=np.int64)
    element_dofs = np.stack(
        [2 * connectivity, 2 * connectivity + 1], axis=-1
    ).reshape(len(connectivity), 8)
    gauss_b, det_j, gauss_coordinates = precompute_q4(coordinates, connectivity)
    return MeshData(
        coordinates, connectivity, element_dofs, gauss_b, det_j, gauss_coordinates
    )


def precompute_q4(coordinates, connectivity):
    n_elem = len(connectivity)
    element_xy = coordinates[connectivity]
    gauss = 1.0 / np.sqrt(3.0)
    gauss_points = np.array(
        [
            [-gauss, -gauss],
            [gauss, -gauss],
            [gauss, gauss],
            [-gauss, gauss],
        ],
        dtype=np.float64,
    )
    b_all = np.zeros((n_elem, len(gauss_points), 4, 8), dtype=np.float64)
    det_all = np.zeros((n_elem, len(gauss_points)), dtype=np.float64)
    coord_all = np.zeros((n_elem, len(gauss_points), 2), dtype=np.float64)

    x = element_xy[:, :, 0]
    y = element_xy[:, :, 1]
    for index, (xi, eta) in enumerate(gauss_points):
        shape = 0.25 * np.array(
            [
                (1.0 - xi) * (1.0 - eta),
                (1.0 + xi) * (1.0 - eta),
                (1.0 + xi) * (1.0 + eta),
                (1.0 - xi) * (1.0 + eta),
            ],
            dtype=np.float64,
        )
        dxi = 0.25 * np.array(
            [-(1.0 - eta), 1.0 - eta, 1.0 + eta, -(1.0 + eta)],
            dtype=np.float64,
        )
        deta = 0.25 * np.array(
            [-(1.0 - xi), -(1.0 + xi), 1.0 + xi, 1.0 - xi],
            dtype=np.float64,
        )

        dx_dxi = x @ dxi
        dy_dxi = y @ dxi
        dx_deta = x @ deta
        dy_deta = y @ deta
        det = dx_dxi * dy_deta - dx_deta * dy_dxi
        if np.any(det <= 0.0):
            raise ValueError("Background mesh contains a non-positive quadrilateral.")

        grad_x = (dy_deta[:, None] * dxi[None] - dy_dxi[:, None] * deta[None]) / det[:, None]
        grad_y = (-dx_deta[:, None] * dxi[None] + dx_dxi[:, None] * deta[None]) / det[:, None]

        b_all[:, index, 0, 0::2] = grad_x
        b_all[:, index, 1, 1::2] = grad_y
        b_all[:, index, 3, 0::2] = 0.5 * grad_y
        b_all[:, index, 3, 1::2] = 0.5 * grad_x
        det_all[:, index] = det
        coord_all[:, index] = np.einsum("n,eni->ei", shape, element_xy)

    return b_all, det_all, coord_all


def precompute_t3(coordinates, connectivity):
    n_elem = len(connectivity)
    element_xy = coordinates[connectivity]
    x1 = element_xy[:, 0, 0]
    y1 = element_xy[:, 0, 1]
    x2 = element_xy[:, 1, 0]
    y2 = element_xy[:, 1, 1]
    x3 = element_xy[:, 2, 0]
    y3 = element_xy[:, 2, 1]
    det = (x2 - x1) * (y3 - y1) - (x3 - x1) * (y2 - y1)
    if np.any(det <= 0.0):
        raise ValueError("Background mesh contains a non-positive triangle.")

    grad = np.empty((n_elem, 3, 2), dtype=np.float64)
    grad[:, 0, 0] = (y2 - y3) / det
    grad[:, 0, 1] = (x3 - x2) / det
    grad[:, 1, 0] = (y3 - y1) / det
    grad[:, 1, 1] = (x1 - x3) / det
    grad[:, 2, 0] = (y1 - y2) / det
    grad[:, 2, 1] = (x2 - x1) / det

    b = np.zeros((n_elem, 4, 6), dtype=np.float64)
    b[:, 0, 0::2] = grad[:, :, 0]
    b[:, 1, 1::2] = grad[:, :, 1]
    b[:, 3, 0::2] = 0.5 * grad[:, :, 1]
    b[:, 3, 1::2] = 0.5 * grad[:, :, 0]

    b_all = b[:, None]
    det_all = (0.5 * det)[:, None]
    coord_all = element_xy.mean(axis=1)[:, None]
    return b_all, det_all, coord_all


def grf(alpha, tau, s1, s2=None, seed=None):
    """2D Gaussian random field sampled with the DCT construction."""
    if s2 is None:
        s2 = s1

    rng = np.random.default_rng(seed)
    xi = rng.standard_normal((s1, s2))
    k1, k2 = np.meshgrid(np.arange(s1), np.arange(s2), indexing="ij")
    coef = tau ** (alpha - 1.0) * (
        np.pi ** 2 * (k1 ** 2 + k2 ** 2) + tau ** 2
    ) ** (-alpha / 2.0)
    values = np.sqrt(s1 * s2) * coef * xi
    values[0, 0] = 0.0
    return idct(idct(values, axis=0, norm="ortho"), axis=1, norm="ortho")


def hole_mask_grf_blob(
    x_grid,
    y_grid,
    alpha=10.0,
    tau=7.0,
    seed=0,
    hole_frac=0.12,
):
    """GRF blob mask following data_generate_elasticity.py."""
    ny, nx = x_grid.shape
    pad_y = ny // 5
    pad_x = nx // 5
    inner_ny = ny - 2 * pad_y
    inner_nx = nx - 2 * pad_x
    if inner_ny < 2 or inner_nx < 2:
        raise ValueError("GRF grid is too small for the boundary padding.")

    field = grf(alpha=alpha, tau=tau, s1=inner_ny, s2=inner_nx, seed=seed)
    xi = np.linspace(0.0, 1.0, inner_nx + 1, dtype=np.float64)[1:]
    eta = np.linspace(0.0, 1.0, inner_ny + 1, dtype=np.float64)[1:]
    x_weight, y_weight = np.meshgrid(xi, eta)
    inside = field * x_weight * y_weight * (1.0 - x_weight) * (1.0 - y_weight)
    inside = inside + np.abs(inside.min()) - 0.5 * inside.std()
    if 0.0 < hole_frac < 1.0:
        inside = inside - np.quantile(inside, hole_frac)

    padded = np.pad(
        inside,
        ((pad_y, pad_y), (pad_x, pad_x)),
        mode="constant",
        constant_values=1.0,
    )
    return padded < 0.0


def _structured_node_grid(mesh):
    xs = np.unique(mesh.coordinates[:, 0])
    ys = np.unique(mesh.coordinates[:, 1])
    if len(xs) * len(ys) != len(mesh.coordinates):
        raise ValueError("GRF blob geometry requires a structured background mesh.")
    x_grid, y_grid = np.meshgrid(xs, ys)
    order = np.lexsort((mesh.coordinates[:, 0], mesh.coordinates[:, 1]))
    expected = np.stack((x_grid.ravel(), y_grid.ravel()), axis=1)
    if not np.allclose(mesh.coordinates[order], expected):
        raise ValueError("Unexpected node ordering for structured GRF geometry.")
    return x_grid, y_grid, order


def build_grf_geometry(
    mesh,
    rng,
    length=4.0,
    height=4.0,
    alpha=10.0,
    tau=7.0,
    hole_frac=0.12,
    max_attempts=100,
):
    x_grid, y_grid, order = _structured_node_grid(mesh)
    inverse_order = np.empty_like(order)
    inverse_order[order] = np.arange(len(order))
    for _ in range(max_attempts):
        seed = int(rng.integers(0, 2**31 - 1))
        hole = hole_mask_grf_blob(
            x_grid,
            y_grid,
            alpha=alpha,
            tau=tau,
            seed=seed,
            hole_frac=hole_frac,
        )
        solid_grid = ~hole
        solid_ordered = solid_grid.ravel()
        solid_node_mask = solid_ordered[inverse_order]
        element_mask = np.all(solid_node_mask[mesh.connectivity], axis=1)

        node_mask = np.zeros(len(mesh.coordinates), dtype=bool)
        node_mask[np.unique(mesh.connectivity[element_mask])] = True
        if not _valid_geometry(mesh, element_mask, node_mask, length, height):
            continue

        return {
            "element_mask": element_mask,
            "node_mask": node_mask,
            "r0": hole_frac,
            "amplitude": 0.0,
            "cosine": np.asarray([alpha, tau], dtype=np.float64),
            "sine": np.asarray([seed], dtype=np.float64),
        }
    raise RuntimeError("Unable to sample a valid GRF-blob geometry.")


def build_center_circle_geometry(mesh, length=4.0, height=4.0, radius=0.65):
    center = np.array([length / 2.0, height / 2.0])
    gp_radius = np.linalg.norm(mesh.gauss_coordinates - center, axis=-1)
    element_mask = np.all(gp_radius >= radius, axis=1)
    node_mask = np.zeros(len(mesh.coordinates), dtype=bool)
    node_mask[np.unique(mesh.connectivity[element_mask])] = True
    if not _valid_geometry(mesh, element_mask, node_mask, length, height):
        raise RuntimeError("Center circular-hole geometry is not valid.")
    return {
        "element_mask": element_mask,
        "node_mask": node_mask,
        "r0": radius,
        "amplitude": 0.0,
        "cosine": np.zeros(1, dtype=np.float64),
        "sine": np.zeros(1, dtype=np.float64),
    }


def build_quarter_circle_geometry(mesh, length=4.0, height=4.0, radius=0.65):
    node_radius = np.linalg.norm(mesh.coordinates[mesh.connectivity], axis=-1)
    element_mask = np.all(node_radius >= radius, axis=1)
    node_mask = np.zeros(len(mesh.coordinates), dtype=bool)
    node_mask[np.unique(mesh.connectivity[element_mask])] = True
    if not _valid_geometry(mesh, element_mask, node_mask, length, height):
        raise RuntimeError("Quarter circular-hole geometry is not valid.")
    return {
        "element_mask": element_mask,
        "node_mask": node_mask,
        "r0": radius,
        "amplitude": 0.0,
        "cosine": np.zeros(1, dtype=np.float64),
        "sine": np.zeros(1, dtype=np.float64),
    }


def _valid_geometry(mesh, element_mask, node_mask, length, height):
    if element_mask.sum() == 0:
        return False
    coords = mesh.coordinates
    tol = 1e-12
    required = [
        node_mask & np.isclose(coords[:, 0], 0.0, atol=tol),
        node_mask & np.isclose(coords[:, 0], length, atol=tol),
        node_mask & np.isclose(coords[:, 1], 0.0, atol=tol),
        node_mask & np.isclose(coords[:, 1], height, atol=tol),
    ]
    if any(not np.any(side) for side in required):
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
    if values.ndim == 1:
        return np.interp(target_t, control_t, values)
    return np.stack(
        [
            np.interp(target_t, control_t, values[:, component])
            for component in range(values.shape[1])
        ],
        axis=-1,
    )


def _nonproportional_loading_points(rng):
    final = rng.uniform(0.6, 1.0, size=2)
    fractions = np.sort(rng.uniform(0.18, 0.82, size=3))
    points = [np.zeros(2, dtype=np.float64)]
    previous_ratio = None
    for fraction in fractions:
        for _ in range(100):
            weights = rng.uniform(0.25, 1.25, size=2)
            point = final * fraction * weights
            point = np.minimum(point, final * 0.95)
            point = np.maximum(point, points[-1] + 0.03)
            ratio = point[1] / max(point[0], 1e-12)
            if previous_ratio is None or abs(np.log(ratio / previous_ratio)) > 0.12:
                previous_ratio = ratio
                points.append(point)
                break
        else:
            points.append(final * fraction)
    points.append(final)
    return np.asarray(points, dtype=np.float64)


def _loading_unloading_points(rng):
    peak = rng.uniform(0.65, 1.0, size=2)
    first_turn = peak * rng.uniform([0.25, 0.55], [0.55, 0.9])
    second_turn = peak * rng.uniform([0.55, 0.25], [0.9, 0.55])
    unload = peak * rng.uniform(0.0, 0.3, size=2)
    reload = peak * rng.uniform(0.45, 0.85, size=2)
    return np.asarray(
        [
            [0.0, 0.0],
            first_turn,
            second_turn,
            peak,
            unload,
            reload,
        ],
        dtype=np.float64,
    )


def _cycling_polygon_points(rng, return_to_zero=True):
    vertex_count = int(rng.integers(3, 7))
    angles = np.sort(rng.uniform(0.0, 2.0 * np.pi, size=vertex_count))
    radii = rng.uniform(0.45, 1.0, size=vertex_count)
    vertices = np.stack(
        (radii * np.cos(angles), radii * np.sin(angles)),
        axis=-1,
    )
    if np.max(np.linalg.norm(vertices, axis=1)) < 0.6:
        vertices[np.argmax(np.linalg.norm(vertices, axis=1))] *= 1.5
    start_index = int(np.argmin(np.linalg.norm(vertices - np.array([0.6, 0.0]), axis=1)))
    vertices = np.roll(vertices, -start_index, axis=0)
    points = np.vstack((np.zeros(2), vertices, vertices[0]))
    if return_to_zero:
        points = np.vstack((points, np.zeros(2)))
    return points


def make_load_path(path_type, rng, n_steps=40):
    if path_type == "nonproportional":
        values = _nonproportional_loading_points(rng)
    elif path_type == "loading_unloading":
        values = _loading_unloading_points(rng)
    elif path_type == "cycling":
        values = _cycling_polygon_points(rng)
    elif path_type == "open_cycling":
        values = _cycling_polygon_points(rng, return_to_zero=False)
    else:
        raise ValueError("Unknown load path type: " + str(path_type))
    return interpolate_control_points(values, n_steps)


def _element_grid_shape(mesh):
    xs = np.unique(mesh.coordinates[:, 0])
    ys = np.unique(mesh.coordinates[:, 1])
    nx = len(xs) - 1
    ny = len(ys) - 1
    if nx * ny != len(mesh.connectivity):
        raise ValueError("Material GRF sampling requires a structured background mesh.")
    return ny, nx


def _normalized_grf(ny, nx, alpha, tau, rng):
    seed = int(rng.integers(0, 2**31 - 1))
    field = grf(alpha=alpha, tau=tau, s1=ny, s2=nx, seed=seed)
    field = field - field.mean()
    std = field.std()
    if std > 1e-12:
        field = field / std
    return field.reshape(-1), seed


def sample_material_fields(
    mesh,
    rng,
    young=1000.0,
    poisson=0.3,
    yield_stress=50.0,
    isotropic_hardening=500.0,
    kinematic_hardening=500.0,
    alpha=10.0,
    tau=7.0,
    young_rel_std=0.1,
    poisson_std=0.05,
    isotropic_hardening_rel_std=0.1,
    kinematic_hardening_rel_std=0.1,
):
    """Sample element-wise GRF material fields near the given mean values.

    ``isotropic_hardening`` is the linear H_iso or, for nonlinear Voce hardening,
    the saturation stress Q in sigma_y = sigma_y0 + Q*(1-exp(-b*peeq)).
    """
    ny, nx = _element_grid_shape(mesh)
    n_gauss = mesh.gauss_coordinates.shape[1]
    seeds = {}

    def expand(values):
        return np.repeat(np.asarray(values, dtype=np.float64)[:, None], n_gauss, axis=1)

    young_z, seeds["young"] = _normalized_grf(ny, nx, alpha, tau, rng)
    poisson_z, seeds["poisson"] = _normalized_grf(ny, nx, alpha, tau, rng)
    iso_z, seeds["isotropic_hardening"] = _normalized_grf(ny, nx, alpha, tau, rng)
    kin_z, seeds["kinematic_hardening"] = _normalized_grf(ny, nx, alpha, tau, rng)

    young_field = np.clip(young * (1.0 + young_rel_std * young_z), young * 0.2, None)
    poisson_field = np.clip(poisson + poisson_std * poisson_z, 0.05, 0.45)
    iso_field = np.clip(
        isotropic_hardening * (1.0 + isotropic_hardening_rel_std * iso_z),
        0.0,
        None,
    )
    kin_field = np.clip(
        kinematic_hardening * (1.0 + kinematic_hardening_rel_std * kin_z),
        0.0,
        None,
    )

    return {
        "young": expand(young_field),
        "poisson": expand(poisson_field),
        "yield_stress": float(yield_stress),
        "isotropic_hardening": expand(iso_field),
        "kinematic_hardening": expand(kin_field),
        "seeds": seeds,
    }
