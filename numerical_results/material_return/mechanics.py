from dataclasses import dataclass

import numpy as np
import torch


def _broadcast_param(value, like):
    """Broadcast a scalar/field parameter to multiply with a Voigt vector field."""
    if torch.is_tensor(value) or torch.is_tensor(like):
        tensor = torch.as_tensor(value, dtype=like.dtype, device=like.device)
        if tensor.ndim == 0:
            return tensor
        while tensor.ndim < like.ndim:
            tensor = tensor.unsqueeze(-1)
        return tensor
    array = np.asarray(value, dtype=like.dtype)
    if array.ndim == 0:
        return array
    while array.ndim < like.ndim:
        array = array[..., None]
    return array


@dataclass(frozen=True)
class Material:
    young: object = 1000.0
    poisson: object = 0.3
    yield_stress: object = 50.0
    # Linear: H_iso. Nonlinear Voce: saturation stress Q in
    #   sigma_y = sigma_y0 + Q * (1 - exp(-b * peeq))
    isotropic_hardening: object = 500.0
    kinematic_hardening: object = 500.0
    hardening_model: str = "nonlinear"
    saturation_rate: object = 1.0
    return_mapping_iterations: int = 20

    @property
    def mu(self):
        return self.young / (2.0 * (1.0 + self.poisson))

    @property
    def lame(self):
        return self.young * self.poisson / (
            (1.0 + self.poisson) * (1.0 - 2.0 * self.poisson)
        )

    def select(self, element_ids):
        def take(value):
            array = np.asarray(value)
            if array.ndim == 0:
                return float(array)
            return array[element_ids]

        return Material(
            young=take(self.young),
            poisson=take(self.poisson),
            yield_stress=take(self.yield_stress),
            isotropic_hardening=take(self.isotropic_hardening),
            kinematic_hardening=take(self.kinematic_hardening),
            hardening_model=self.hardening_model,
            saturation_rate=take(self.saturation_rate),
            return_mapping_iterations=self.return_mapping_iterations,
        )

    def mean_scalars(self):
        def mean(value):
            array = np.asarray(value, dtype=np.float64)
            return float(array.mean())

        return {
            "young": mean(self.young),
            "poisson": mean(self.poisson),
            "yield_stress": mean(self.yield_stress),
            "isotropic_hardening": mean(self.isotropic_hardening),
            "kinematic_hardening": mean(self.kinematic_hardening),
            "hardening_model": self.hardening_model,
            "saturation_rate": mean(self.saturation_rate),
            "return_mapping_iterations": int(self.return_mapping_iterations),
        }


def material_h_iso_np(material, peeq):
    """Tangent isotropic hardening modulus H_iso(peeq)."""
    peeq = np.asarray(peeq)
    isotropic = np.asarray(material.isotropic_hardening, dtype=peeq.dtype)
    if material.hardening_model == "nonlinear":
        rate = np.asarray(material.saturation_rate, dtype=peeq.dtype)
        return isotropic * rate * np.exp(-rate * peeq)
    return np.asarray(isotropic + np.zeros_like(peeq), dtype=peeq.dtype)


def material_flow_stress_np(material, peeq):
    """Current yield stress sigma_y(peeq)."""
    peeq = np.asarray(peeq)
    yield_stress = np.asarray(material.yield_stress, dtype=peeq.dtype)
    isotropic = np.asarray(material.isotropic_hardening, dtype=peeq.dtype)
    if material.hardening_model == "nonlinear":
        rate = np.asarray(material.saturation_rate, dtype=peeq.dtype)
        return yield_stress + isotropic * (1.0 - np.exp(-rate * peeq))
    return yield_stress + isotropic * peeq


def material_h_iso_torch(material, peeq):
    isotropic = torch.as_tensor(
        material.isotropic_hardening, dtype=peeq.dtype, device=peeq.device
    )
    if material.hardening_model == "nonlinear":
        rate = torch.as_tensor(
            material.saturation_rate, dtype=peeq.dtype, device=peeq.device
        )
        return isotropic * rate * torch.exp(-rate * peeq)
    return isotropic


def material_flow_stress_torch(material, peeq):
    yield_stress = torch.as_tensor(
        material.yield_stress, dtype=peeq.dtype, device=peeq.device
    )
    isotropic = torch.as_tensor(
        material.isotropic_hardening, dtype=peeq.dtype, device=peeq.device
    )
    if material.hardening_model == "nonlinear":
        rate = torch.as_tensor(
            material.saturation_rate, dtype=peeq.dtype, device=peeq.device
        )
        return yield_stress + isotropic * (1.0 - torch.exp(-rate * peeq))
    return yield_stress + isotropic * peeq


def voigt_inner_np(a, b):
    return (
        a[..., 0] * b[..., 0]
        + a[..., 1] * b[..., 1]
        + a[..., 2] * b[..., 2]
        + 2.0 * a[..., 3] * b[..., 3]
    )


def deviatoric_np(stress):
    mean = np.sum(stress[..., :3], axis=-1, keepdims=True) / 3.0
    out = stress.copy()
    out[..., :3] -= mean
    return out


def elastic_stress_np(strain, material):
    mu = _broadcast_param(material.mu, strain)
    lame = _broadcast_param(material.lame, strain)
    trace = np.sum(strain[..., :3], axis=-1, keepdims=True)
    out = 2.0 * mu * strain
    out[..., :3] += lame * trace
    return out


def radial_return_np(strain, ep_old, peeq_old, alpha_old, material):
    """J2 return mapping with linear kinematic + linear/nonlinear isotropic hardening."""
    sigma_trial = elastic_stress_np(strain - ep_old, material)
    dev = deviatoric_np(sigma_trial)
    alpha_dev = deviatoric_np(alpha_old)
    xi = dev - alpha_dev
    q_trial = np.sqrt(np.maximum(1.5 * voigt_inner_np(xi, xi), 1e-30))
    kinematic = np.asarray(material.kinematic_hardening, dtype=strain.dtype)
    mu = np.asarray(material.mu, dtype=strain.dtype)
    flow0 = material_flow_stress_np(material, peeq_old)
    h_iso0 = material_h_iso_np(material, peeq_old)
    dpeeq = np.maximum((q_trial - flow0) / (3.0 * mu + h_iso0 + kinematic), 0.0)

    if material.hardening_model != "linear":
        for _ in range(int(material.return_mapping_iterations)):
            peeq_trial = peeq_old + dpeeq
            residual = (
                q_trial
                - (3.0 * mu + kinematic) * dpeeq
                - material_flow_stress_np(material, peeq_trial)
            )
            denom = 3.0 * mu + kinematic + material_h_iso_np(material, peeq_trial)
            dpeeq = np.maximum(dpeeq + residual / denom, 0.0)

    direction = 1.5 * xi / q_trial[..., None]
    ep_new = ep_old + direction * dpeeq[..., None]
    peeq_new = peeq_old + dpeeq
    alpha_new = (
        alpha_dev
        + (2.0 / 3.0)
        * _broadcast_param(kinematic, direction)
        * direction
        * dpeeq[..., None]
    )
    stress = elastic_stress_np(strain - ep_new, material)
    return stress, ep_new, peeq_new, alpha_new


def numerical_tangent_np(strain, ep_old, peeq_old, alpha_old, material):
    tangent = np.empty(strain.shape + (4,), dtype=strain.dtype)
    h = 1e-7 * np.maximum(1.0, np.linalg.norm(strain, axis=-1))
    for component in range(4):
        perturb = np.zeros_like(strain)
        perturb[..., component] = h
        plus = radial_return_np(
            strain + perturb, ep_old, peeq_old, alpha_old, material
        )[0]
        minus = radial_return_np(
            strain - perturb, ep_old, peeq_old, alpha_old, material
        )[0]
        tangent[..., :, component] = (plus - minus) / (2.0 * h[..., None])
    return tangent


def voigt_inner_torch(a, b):
    return (
        a[..., 0] * b[..., 0]
        + a[..., 1] * b[..., 1]
        + a[..., 2] * b[..., 2]
        + 2.0 * a[..., 3] * b[..., 3]
    )


def deviatoric_torch(stress):
    mean = stress[..., :3].sum(dim=-1, keepdim=True) / 3.0
    return torch.cat((stress[..., :3] - mean, stress[..., 3:4]), dim=-1)


def elastic_stress_torch(strain, material):
    mu = _broadcast_param(material.mu, strain)
    lame = _broadcast_param(material.lame, strain)
    trace = strain[..., :3].sum(dim=-1, keepdim=True)
    normal = 2.0 * mu * strain[..., :3] + lame * trace
    shear = 2.0 * mu * strain[..., 3:4]
    return torch.cat((normal, shear), dim=-1)


def radial_return_torch(strain, ep_old, peeq_old, alpha_old, material):
    """J2 return mapping with linear kinematic + linear/nonlinear isotropic hardening."""
    sigma_trial = elastic_stress_torch(strain - ep_old, material)
    dev = deviatoric_torch(sigma_trial)
    alpha_dev = deviatoric_torch(alpha_old)
    xi = dev - alpha_dev
    q_trial = torch.sqrt(
        torch.clamp(1.5 * voigt_inner_torch(xi, xi), min=1e-30)
    )
    kinematic = torch.as_tensor(
        material.kinematic_hardening, dtype=strain.dtype, device=strain.device
    )
    mu = torch.as_tensor(material.mu, dtype=strain.dtype, device=strain.device)
    flow0 = material_flow_stress_torch(material, peeq_old)
    h_iso0 = material_h_iso_torch(material, peeq_old)
    dpeeq = torch.relu(q_trial - flow0) / (3.0 * mu + h_iso0 + kinematic)

    if material.hardening_model != "linear":
        for _ in range(int(material.return_mapping_iterations)):
            peeq_trial = peeq_old + dpeeq
            residual = (
                q_trial
                - (3.0 * mu + kinematic) * dpeeq
                - material_flow_stress_torch(material, peeq_trial)
            )
            denom = 3.0 * mu + kinematic + material_h_iso_torch(material, peeq_trial)
            dpeeq = torch.relu(dpeeq + residual / denom)

    direction = 1.5 * xi / q_trial[..., None]
    ep_new = ep_old + direction * dpeeq[..., None]
    peeq_new = peeq_old + dpeeq
    alpha_new = (
        alpha_dev
        + (2.0 / 3.0)
        * _broadcast_param(kinematic, direction)
        * direction
        * dpeeq[..., None]
    )
    stress = elastic_stress_torch(strain - ep_new, material)
    return stress, ep_new, peeq_new, alpha_new


def _isotropic_hardening_energy_torch(peeq_new, delta_peeq, material):
    """psi(alpha) - R(alpha) * Delta alpha for linear or Voce isotropic hardening."""
    isotropic = torch.as_tensor(
        material.isotropic_hardening, dtype=peeq_new.dtype, device=peeq_new.device
    )
    if material.hardening_model == "nonlinear":
        rate = torch.as_tensor(
            material.saturation_rate, dtype=peeq_new.dtype, device=peeq_new.device
        )
        # R = Q (1 - exp(-b alpha)),  psi = int_0^alpha R(s) ds
        psi = isotropic * (
            peeq_new + (torch.exp(-rate * peeq_new) - 1.0) / rate
        )
        resistance = isotropic * (1.0 - torch.exp(-rate * peeq_new))
        return psi - resistance * delta_peeq
    return 0.5 * isotropic * peeq_new.square() - isotropic * peeq_new * delta_peeq


def incremental_potential_torch(
    strain,
    stress,
    ep_old,
    ep_new,
    peeq_old,
    peeq_new,
    alpha_old,
    alpha_new,
    material,
):
    elastic_strain = strain - ep_new
    delta_ep = ep_new - ep_old
    delta_peeq = peeq_new - peeq_old
    elastic_energy = 0.5 * voigt_inner_torch(stress, elastic_strain)
    plastic_work = voigt_inner_torch(stress, delta_ep)
    hardening = _isotropic_hardening_energy_torch(peeq_new, delta_peeq, material)
    kinematic = torch.as_tensor(
        material.kinematic_hardening, dtype=strain.dtype, device=strain.device
    )
    if torch.is_tensor(kinematic):
        active = kinematic > 0.0
        kinematic_modulus = torch.where(
            active,
            2.0 * kinematic / 3.0,
            torch.ones_like(kinematic),
        )
        kinematic_term = (
            0.5 * voigt_inner_torch(alpha_new, alpha_new) / kinematic_modulus
            - voigt_inner_torch(alpha_new, alpha_new - alpha_old) / kinematic_modulus
        )
        if kinematic.ndim == 0:
            if bool(active):
                hardening = hardening + kinematic_term
        else:
            hardening = hardening + torch.where(active, kinematic_term, 0.0)
    elif kinematic > 0.0:
        kinematic_modulus = 2.0 * kinematic / 3.0
        hardening = hardening + (
            0.5 * voigt_inner_torch(alpha_new, alpha_new) / kinematic_modulus
            - voigt_inner_torch(alpha_new, alpha_new - alpha_old)
            / kinematic_modulus
        )
    return elastic_energy + plastic_work + hardening
