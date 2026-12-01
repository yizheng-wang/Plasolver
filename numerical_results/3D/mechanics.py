from dataclasses import dataclass

import numpy as np
import torch


@dataclass(frozen=True)
class Material:
    young: float = 1000.0
    poisson: float = 0.3
    yield_stress: float = 50.0
    isotropic_hardening: float = 500.0
    kinematic_hardening: float = 500.0

    @property
    def mu(self):
        return self.young / (2.0 * (1.0 + self.poisson))

    @property
    def lame(self):
        return self.young * self.poisson / (
            (1.0 + self.poisson) * (1.0 - 2.0 * self.poisson)
        )


def voigt_inner_np(a, b):
    return (
        a[..., 0] * b[..., 0]
        + a[..., 1] * b[..., 1]
        + a[..., 2] * b[..., 2]
        + 2.0 * a[..., 3] * b[..., 3]
        + 2.0 * a[..., 4] * b[..., 4]
        + 2.0 * a[..., 5] * b[..., 5]
    )


def deviatoric_np(stress):
    mean = np.sum(stress[..., :3], axis=-1, keepdims=True) / 3.0
    out = stress.copy()
    out[..., :3] -= mean
    return out


def elastic_stress_np(strain, material):
    trace = np.sum(strain[..., :3], axis=-1, keepdims=True)
    out = 2.0 * material.mu * strain
    out[..., :3] += material.lame * trace
    return out


def radial_return_np(strain, ep_old, peeq_old, alpha_old, material):
    sigma_trial = elastic_stress_np(strain - ep_old, material)
    hydro = sigma_trial - deviatoric_np(sigma_trial)
    dev = deviatoric_np(sigma_trial)
    alpha_dev = deviatoric_np(alpha_old)
    xi = dev - alpha_dev
    q_trial = np.sqrt(np.maximum(1.5 * voigt_inner_np(xi, xi), 1e-30))
    flow = material.yield_stress + material.isotropic_hardening * peeq_old
    dpeeq = np.maximum(
        (q_trial - flow)
        / (
            3.0 * material.mu
            + material.isotropic_hardening
            + material.kinematic_hardening
        ),
        0.0,
    )
    direction = 1.5 * xi / q_trial[..., None]
    ep_new = ep_old + direction * dpeeq[..., None]
    peeq_new = peeq_old + dpeeq
    alpha_new = (
        alpha_dev
        + (2.0 / 3.0)
        * material.kinematic_hardening
        * direction
        * dpeeq[..., None]
    )
    stress = elastic_stress_np(strain - ep_new, material)
    return stress, ep_new, peeq_new, alpha_new


def numerical_tangent_np(strain, ep_old, peeq_old, alpha_old, material):
    tangent = np.empty(strain.shape + (6,), dtype=strain.dtype)
    h = 1e-7 * np.maximum(1.0, np.linalg.norm(strain, axis=-1))
    for component in range(6):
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
        + 2.0 * a[..., 4] * b[..., 4]
        + 2.0 * a[..., 5] * b[..., 5]
    )


def deviatoric_torch(stress):
    mean = stress[..., :3].sum(dim=-1, keepdim=True) / 3.0
    return torch.cat((stress[..., :3] - mean, stress[..., 3:]), dim=-1)


def elastic_stress_torch(strain, material):
    trace = strain[..., :3].sum(dim=-1, keepdim=True)
    normal = 2.0 * material.mu * strain[..., :3] + material.lame * trace
    shear = 2.0 * material.mu * strain[..., 3:]
    return torch.cat((normal, shear), dim=-1)


def radial_return_torch(strain, ep_old, peeq_old, alpha_old, material):
    sigma_trial = elastic_stress_torch(strain - ep_old, material)
    dev = deviatoric_torch(sigma_trial)
    hydro = sigma_trial - dev
    alpha_dev = deviatoric_torch(alpha_old)
    xi = dev - alpha_dev
    q_trial = torch.sqrt(
        torch.clamp(1.5 * voigt_inner_torch(xi, xi), min=1e-30)
    )
    flow = material.yield_stress + material.isotropic_hardening * peeq_old
    dpeeq = torch.relu(q_trial - flow) / (
        3.0 * material.mu
        + material.isotropic_hardening
        + material.kinematic_hardening
    )
    direction = 1.5 * xi / q_trial[..., None]
    ep_new = ep_old + direction * dpeeq[..., None]
    peeq_new = peeq_old + dpeeq
    alpha_new = (
        alpha_dev
        + (2.0 / 3.0)
        * material.kinematic_hardening
        * direction
        * dpeeq[..., None]
    )
    stress = elastic_stress_torch(strain - ep_new, material)
    return stress, ep_new, peeq_new, alpha_new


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
    hardening = (
        0.5 * material.isotropic_hardening * peeq_new.square()
        - material.isotropic_hardening * peeq_new * delta_peeq
    )
    if material.kinematic_hardening > 0.0:
        kinematic_modulus = 2.0 * material.kinematic_hardening / 3.0
        hardening = hardening + (
            0.5 * voigt_inner_torch(alpha_new, alpha_new) / kinematic_modulus
            - voigt_inner_torch(alpha_new, alpha_new - alpha_old)
            / kinematic_modulus
        )
    return elastic_energy + plastic_work + hardening
