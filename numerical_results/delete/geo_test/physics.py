from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

if __package__:
    from .mechanics import (
        incremental_potential_torch,
        radial_return_torch,
    )
else:
    from mechanics import (
        incremental_potential_torch,
        radial_return_torch,
    )


@dataclass
class PlasticState:
    plastic_strain: torch.Tensor
    peeq: torch.Tensor
    back_stress: torch.Tensor

    def detach(self):
        return PlasticState(
            self.plastic_strain.detach(),
            self.peeq.detach(),
            self.back_stress.detach(),
        )


class IncrementalPlasticity(nn.Module):
    def __init__(self, mesh, material, length=4.0, height=4.0):
        super().__init__()
        self.material = material
        self.length = length
        self.height = height
        self.register_buffer(
            "coordinates",
            torch.as_tensor(mesh["coordinates"], dtype=torch.float64),
        )
        self.register_buffer(
            "connectivity",
            torch.as_tensor(mesh["connectivity"], dtype=torch.long),
        )
        self.register_buffer(
            "element_dofs",
            torch.as_tensor(mesh["element_dofs"], dtype=torch.long),
        )
        self.register_buffer(
            "gauss_b", torch.as_tensor(mesh["gauss_b"], dtype=torch.float64)
        )
        self.register_buffer(
            "det_j", torch.as_tensor(mesh["det_j"], dtype=torch.float64)
        )

    def zero_state(self, batch_size):
        shape = (batch_size, len(self.connectivity), self.gauss_b.shape[1])
        return PlasticState(
            torch.zeros(*shape, 4, dtype=torch.float64, device=self.det_j.device),
            torch.zeros(*shape, dtype=torch.float64, device=self.det_j.device),
            torch.zeros(*shape, 4, dtype=torch.float64, device=self.det_j.device),
        )

    def strains(self, displacement):
        flat = displacement.reshape(displacement.shape[0], -1)
        element_u = flat[:, self.element_dofs]
        return torch.einsum("egki,bei->begk", self.gauss_b, element_u)

    def step(self, displacement, state, element_mask):
        strain = self.strains(displacement)
        stress, ep_new, peeq_new, alpha_new = radial_return_torch(
            strain,
            state.plastic_strain,
            state.peeq,
            state.back_stress,
            self.material,
        )
        density = incremental_potential_torch(
            strain,
            stress,
            state.plastic_strain,
            ep_new,
            state.peeq,
            peeq_new,
            state.back_stress,
            alpha_new,
            self.material,
        )
        weights = self.det_j[None] * element_mask[:, :, None]
        volume = weights.sum(dim=(1, 2)).clamp_min(1e-12)
        sample_loss = (density * weights).sum(dim=(1, 2)) / (
            volume * self.material.young
        )
        new_state = PlasticState(ep_new, peeq_new, alpha_new)
        reaction = self.reaction(stress, element_mask)
        return sample_loss, new_state, {
            "strain": strain,
            "stress": stress,
            "reaction": reaction,
        }

    def reaction(self, stress, element_mask):
        internal = self.internal_force(stress, element_mask)
        _, right, _, top = self.boundary_masks(internal.dtype)
        return torch.stack(
            (internal[:, right, 0].sum(dim=1), internal[:, top, 1].sum(dim=1)),
            dim=-1,
        )

    def boundary_masks(self, dtype=None):
        if dtype is None:
            dtype = self.coordinates.dtype
        coordinates = self.coordinates.to(dtype)
        zero = torch.tensor(0.0, dtype=dtype, device=coordinates.device)
        length = torch.tensor(self.length, dtype=dtype, device=coordinates.device)
        height = torch.tensor(self.height, dtype=dtype, device=coordinates.device)
        left = torch.isclose(coordinates[:, 0], zero)
        right = torch.isclose(coordinates[:, 0], length)
        bottom = torch.isclose(coordinates[:, 1], zero)
        top = torch.isclose(coordinates[:, 1], height)
        return left, right, bottom, top

    def internal_force(self, stress, element_mask):
        metric = torch.tensor(
            [1.0, 1.0, 1.0, 2.0],
            dtype=stress.dtype,
            device=stress.device,
        )
        element_force = torch.einsum(
            "egki,begk,eg,be->bei",
            self.gauss_b,
            stress * metric,
            self.det_j,
            element_mask,
        )
        batch = stress.shape[0]
        internal = torch.zeros(
            batch,
            2 * len(self.coordinates),
            dtype=stress.dtype,
            device=stress.device,
        )
        indices = self.element_dofs.reshape(1, -1).expand(batch, -1)
        internal.scatter_add_(1, indices, element_force.reshape(batch, -1))
        return internal.reshape(batch, len(self.coordinates), 2)

    def free_dof_mask(self, node_mask):
        active = node_mask.to(torch.bool)
        left, right, bottom, top = self.boundary_masks()
        free = active[..., None].expand(-1, -1, 2).clone()
        free[:, left, 0] = False
        free[:, right, 0] = False
        free[:, bottom, 1] = False
        free[:, top, 1] = False
        return free

    def project_state_to_nodes(self, state, element_mask):
        ep = self._project(state.plastic_strain, element_mask)
        peeq = self._project(state.peeq[..., None], element_mask)
        alpha = self._project(state.back_stress, element_mask)
        return ep, peeq, alpha

    def gather_active_nodes(
        self,
        field,
        active_node_indices,
        token_mask,
    ):
        channels = field.shape[-1]
        indices = active_node_indices[..., None].expand(-1, -1, channels)
        compact = torch.gather(field, 1, indices)
        return compact * token_mask[..., None].to(compact.dtype)

    def scatter_active_nodes(
        self,
        compact_field,
        active_node_indices,
        token_mask,
    ):
        batch, _, channels = compact_field.shape
        output = torch.zeros(
            batch,
            len(self.coordinates),
            channels,
            dtype=compact_field.dtype,
            device=compact_field.device,
        )
        indices = active_node_indices[..., None].expand(-1, -1, channels)
        values = compact_field * token_mask[..., None].to(compact_field.dtype)
        output.scatter_add_(1, indices, values)
        return output

    def _project(self, gauss_field, element_mask):
        nodes_per_element = self.connectivity.shape[1]
        gp_weight = self.det_j[None, :, :, None]
        element_weight = self.det_j.sum(dim=1)[None, :, None]
        element_field = (gauss_field * gp_weight).sum(dim=2) / element_weight
        element_field = element_field * element_mask[..., None]
        batch, _, channels = element_field.shape
        output = torch.zeros(
            batch,
            len(self.coordinates),
            channels,
            dtype=gauss_field.dtype,
            device=gauss_field.device,
        )
        counts = torch.zeros(
            batch,
            len(self.coordinates),
            1,
            dtype=gauss_field.dtype,
            device=gauss_field.device,
        )
        node_indices = self.connectivity.reshape(1, -1, 1).expand(
            batch, -1, channels
        )
        values = (
            element_field[:, :, None, :]
            .expand(-1, -1, nodes_per_element, -1)
            .reshape(batch, -1, channels)
        )
        output.scatter_add_(1, node_indices, values)
        count_indices = self.connectivity.reshape(1, -1, 1).expand(batch, -1, 1)
        count_values = (
            element_mask[:, :, None, None]
            .expand(-1, -1, nodes_per_element, 1)
            .reshape(batch, -1, 1)
        )
        counts.scatter_add_(1, count_indices, count_values)
        return output / counts.clamp_min(1.0)

    def force_support_dof_mask(self, node_mask):
        active = node_mask.to(torch.bool)
        left, _, bottom, _ = self.boundary_masks()
        free = active[..., None].expand(-1, -1, 2).clone()
        free[:, left, 0] = False
        free[:, bottom, 1] = False
        return free

    def enforce_force_supports(self, displacement, node_mask):
        zero = torch.tensor(
            0.0,
            dtype=displacement.dtype,
            device=displacement.device,
        )
        left, _, bottom, _ = self.boundary_masks(displacement.dtype)
        u_x = torch.where(left[None], zero, displacement[..., 0])
        u_y = torch.where(bottom[None], zero, displacement[..., 1])
        return torch.stack((u_x, u_y), dim=-1) * node_mask[..., None]

    def apply_force_displacement(self, raw_displacement, node_mask):
        return self.enforce_force_supports(raw_displacement, node_mask)

    def apply_force_increment(self, raw_increment, node_mask):
        return self.enforce_force_supports(raw_increment, node_mask)

    def external_work(self, displacement, total_force, node_mask, element_mask):
        if total_force.ndim == 1:
            total_force = torch.stack((total_force, total_force), dim=-1)
        if total_force.shape[-1] != 2:
            raise ValueError("Applied force must be scalar or [Fx, Fy].")
        _, right, _, top = self.boundary_masks(displacement.dtype)
        active = node_mask.to(torch.bool)
        right_active = active & right[None]
        top_active = active & top[None]
        right_count = right_active.sum(dim=1).to(displacement.dtype).clamp_min(1.0)
        top_count = top_active.sum(dim=1).to(displacement.dtype).clamp_min(1.0)
        right_work = (
            total_force[:, 0]
            * (displacement[..., 0] * right_active.to(displacement.dtype)).sum(dim=1)
            / right_count
        )
        top_work = (
            total_force[:, 1]
            * (displacement[..., 1] * top_active.to(displacement.dtype)).sum(dim=1)
            / top_count
        )
        weights = self.det_j[None] * element_mask[:, :, None]
        volume = weights.sum(dim=(1, 2)).clamp_min(1e-12)
        return (right_work + top_work) / (volume * self.material.young)

    def apply_boundary_increment(
        self,
        raw_increment,
        node_mask,
        delta_applied,
        ansatz="direct",
    ):
        if ansatz == "direct":
            return self._project_dirichlet(
                raw_increment,
                node_mask,
                delta_applied,
            )
        if ansatz not in ("distance", "tapered"):
            raise ValueError("Unknown boundary ansatz: " + str(ansatz))
        distance = self._dirichlet_distance_functions(raw_increment.dtype)
        right_applied, top_applied = self._split_applied(delta_applied)
        scale = torch.maximum(right_applied.abs(), top_applied.abs())
        du_x = (
            distance["right_lift"][None] * right_applied[:, None]
            + distance["horizontal_bubble"][None]
            * scale[:, None]
            * raw_increment[..., 0]
        )
        du_y = (
            distance["top_lift"][None] * top_applied[:, None]
            + distance["vertical_bubble"][None]
            * scale[:, None]
            * raw_increment[..., 1]
        )
        increment = torch.stack((du_x, du_y), dim=-1)
        return increment * node_mask[..., None]

    def apply_boundary_displacement(
        self,
        raw_displacement,
        node_mask,
        applied_displacement,
        ansatz="direct",
    ):
        if ansatz == "direct":
            return self._project_dirichlet(
                raw_displacement,
                node_mask,
                applied_displacement,
            )
        if ansatz not in ("distance", "tapered"):
            raise ValueError("Unknown boundary ansatz: " + str(ansatz))
        distance = self._dirichlet_distance_functions(raw_displacement.dtype)
        right_applied, top_applied = self._split_applied(applied_displacement)
        scale = torch.maximum(right_applied.abs(), top_applied.abs())
        u_x = (
            distance["right_lift"][None] * right_applied[:, None]
            + distance["horizontal_bubble"][None]
            * raw_displacement[..., 0]
        )
        u_y = (
            distance["top_lift"][None] * top_applied[:, None]
            + distance["vertical_bubble"][None]
            * raw_displacement[..., 1]
        )
        displacement = torch.stack((u_x, u_y), dim=-1)
        return displacement * node_mask[..., None]

    def _dirichlet_distance_functions(self, dtype):
        coordinates = self.coordinates.to(dtype)
        x = coordinates[:, 0]
        y = coordinates[:, 1]
        right = (x / self.length).clamp(0.0, 1.0)
        left = ((self.length - x) / self.length).clamp(0.0, 1.0)
        bottom = (y / self.height).clamp(0.0, 1.0)
        top = ((self.height - y) / self.height).clamp(0.0, 1.0)
        horizontal_denominator = (left + right).clamp_min(1e-12)
        vertical_denominator = (bottom + top).clamp_min(1e-12)
        return {
            "left": left,
            "right": right,
            "bottom": bottom,
            "top": top,
            "right_lift": right / horizontal_denominator,
            "top_lift": bottom / vertical_denominator,
            "horizontal_bubble": left * right,
            "vertical_bubble": bottom * top,
        }

    def _split_applied(self, applied):
        if applied.ndim == 1:
            return applied, applied
        if applied.shape[-1] != 2:
            raise ValueError("Applied displacement must be scalar or [ux, uy].")
        return applied[..., 0], applied[..., 1]

    def _project_dirichlet(self, raw_field, node_mask, prescribed_displacement):
        return self.enforce_boundary_displacement(
            raw_field,
            node_mask,
            prescribed_displacement,
        )

    def enforce_boundary_displacement(
        self,
        displacement,
        node_mask,
        prescribed_displacement,
    ):
        zero = torch.tensor(
            0.0,
            dtype=displacement.dtype,
            device=displacement.device,
        )
        coordinates = self.coordinates.to(displacement.dtype)
        right_prescribed, top_prescribed = self._split_applied(
            prescribed_displacement
        )
        left = torch.isclose(coordinates[:, 0], zero)
        right = torch.isclose(
            coordinates[:, 0],
            torch.tensor(
                self.length,
                dtype=displacement.dtype,
                device=displacement.device,
            ),
        )
        bottom = torch.isclose(coordinates[:, 1], zero)
        top = torch.isclose(
            coordinates[:, 1],
            torch.tensor(
                self.height,
                dtype=displacement.dtype,
                device=displacement.device,
            ),
        )
        u_x = torch.where(left[None], zero, displacement[..., 0])
        u_x = torch.where(right[None], right_prescribed[:, None], u_x)
        u_y = torch.where(bottom[None], zero, displacement[..., 1])
        u_y = torch.where(top[None], top_prescribed[:, None], u_y)
        return torch.stack((u_x, u_y), dim=-1) * node_mask[..., None]


def make_node_features(
    physics,
    displacement,
    state,
    element_mask,
    active_node_indices,
    token_mask,
    current_applied,
    delta_applied,
    loading_mode="displacement",
    displacement_scale=None,
    strain_scale=1.0,
):
    ep, peeq, alpha = physics.project_state_to_nodes(state, element_mask)
    batch, nodes = active_node_indices.shape

    def full_boundary_features(target_applied):
        dtype = displacement.dtype
        device = displacement.device
        node_count = len(physics.coordinates)
        displacement_mask = torch.zeros(
            batch, node_count, 2, dtype=dtype, device=device
        )
        displacement_value = torch.zeros(
            batch, node_count, 2, dtype=dtype, device=device
        )
        force_mask = torch.zeros(batch, node_count, 2, dtype=dtype, device=device)
        force_value = torch.zeros(batch, node_count, 2, dtype=dtype, device=device)
        left, right, bottom, top = physics.boundary_masks(dtype)
        displacement_mask[:, left, 0] = 1.0
        displacement_mask[:, bottom, 1] = 1.0
        right_prescribed, top_prescribed = physics._split_applied(target_applied)
        if loading_mode == "displacement":
            displacement_mask[:, right, 0] = 2.0
            displacement_mask[:, top, 1] = 2.0
            displacement_value[:, right, 0] = right_prescribed[:, None]
            displacement_value[:, top, 1] = top_prescribed[:, None]
        elif loading_mode == "force":
            force_mask[:, right, 0] = 2.0
            force_mask[:, top, 1] = 2.0
            force_value[:, right, 0] = right_prescribed[:, None]
            force_value[:, top, 1] = top_prescribed[:, None]
        else:
            raise ValueError("Unknown loading mode: " + str(loading_mode))
        return displacement_mask, displacement_value, force_mask, force_value

    displacement = physics.gather_active_nodes(
        displacement,
        active_node_indices,
        token_mask,
    )
    ep = physics.gather_active_nodes(ep, active_node_indices, token_mask)
    peeq = physics.gather_active_nodes(peeq, active_node_indices, token_mask)
    alpha = physics.gather_active_nodes(alpha, active_node_indices, token_mask)
    target_applied = current_applied + delta_applied
    displacement_mask, displacement_value, force_mask, force_value = (
        full_boundary_features(target_applied)
    )
    displacement_mask = physics.gather_active_nodes(
        displacement_mask, active_node_indices, token_mask
    )
    displacement_value = physics.gather_active_nodes(
        displacement_value, active_node_indices, token_mask
    )
    force_mask = physics.gather_active_nodes(
        force_mask, active_node_indices, token_mask
    )
    force_value = physics.gather_active_nodes(
        force_value, active_node_indices, token_mask
    )
    if displacement_scale is None:
        displacement_scale = max(float(physics.length), float(physics.height))
    strain_scale = max(float(strain_scale), 1e-12)
    stress_scale = max(float(physics.material.yield_stress), 1e-12)
    young_scale = max(float(physics.material.young), 1e-12)
    material = torch.tensor(
        (
            physics.material.young / young_scale,
            physics.material.poisson,
            physics.material.isotropic_hardening / young_scale,
            physics.material.kinematic_hardening / young_scale,
        ),
        dtype=displacement.dtype,
        device=displacement.device,
    )[None, None, :].expand(batch, nodes, -1)
    current_right, current_top = physics._split_applied(current_applied)
    delta_right, delta_top = physics._split_applied(delta_applied)
    global_loading = torch.stack(
        (current_right, current_top, delta_right, delta_top), dim=-1
    )
    if loading_mode == "displacement":
        global_loading = global_loading / (displacement_scale * strain_scale)
    else:
        global_loading = global_loading / (
            young_scale * displacement_scale * strain_scale
        )
    global_loading = global_loading[:, None, :].expand(batch, nodes, -1)
    features = torch.cat(
        (
            displacement / (displacement_scale * strain_scale),
            ep / strain_scale,
            peeq / strain_scale,
            alpha / stress_scale,
            material,
            displacement_mask,
            displacement_value / (displacement_scale * strain_scale),
            force_mask,
            force_value / (young_scale * displacement_scale * strain_scale),
            global_loading,
        ),
        dim=-1,
    )
    return features * token_mask[..., None].to(features.dtype)


def make_geometry_node_features(
    physics,
    node_mask,
    active_node_indices,
    token_mask,
):
    """Return shared, parameter-free descriptors of the input geometry.

    The six channels are distance and direction to the nearest inactive grid
    node, inactive-region centroid, and inactive-node fraction.  They expose
    the hole geometry to a shared operator without introducing per-geometry
    trainable parameters.
    """
    device = active_node_indices.device
    dtype = torch.float32
    scale = torch.tensor(
        (physics.length, physics.height), dtype=dtype, device=device
    ).clamp_min(1e-12)
    full_coordinates = physics.coordinates.to(device=device, dtype=dtype) / scale
    batch_size, padded_nodes = active_node_indices.shape
    output = torch.zeros(
        batch_size, padded_nodes, 6, dtype=dtype, device=device
    )
    for row in range(batch_size):
        valid_count = int(token_mask[row].to(torch.bool).sum().item())
        if valid_count == 0:
            continue
        query_indices = active_node_indices[row, :valid_count]
        query_coordinates = full_coordinates[query_indices]
        inactive = ~node_mask[row].to(torch.bool)
        inactive_coordinates = full_coordinates[inactive]
        if inactive_coordinates.numel() == 0:
            continue
        distances = torch.cdist(
            query_coordinates[None], inactive_coordinates[None]
        )[0]
        nearest_distance, nearest_index = distances.min(dim=1)
        nearest_direction = (
            inactive_coordinates[nearest_index] - query_coordinates
        )
        centroid = inactive_coordinates.mean(dim=0).expand(valid_count, -1)
        inactive_fraction = inactive.to(dtype).mean().expand(valid_count, 1)
        output[row, :valid_count] = torch.cat(
            (
                nearest_distance[:, None],
                nearest_direction,
                centroid,
                inactive_fraction,
            ),
            dim=-1,
        )
    return output * token_mask[..., None].to(dtype)
