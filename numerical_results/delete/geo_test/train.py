import argparse
import json
from pathlib import Path

import numpy as np
import torch

if __package__:
    from .data import TrajectoryStore, shuffled_batches
    from .mechanics import Material, voigt_inner_np
    from .model import FNO, Transolver
    from .physics import (
        IncrementalPlasticity,
        PlasticState,
        make_geometry_node_features,
        make_node_features,
    )
else:
    from data import TrajectoryStore, shuffled_batches
    from mechanics import Material, voigt_inner_np
    from model import FNO, Transolver
    from physics import (
        IncrementalPlasticity,
        PlasticState,
        make_geometry_node_features,
        make_node_features,
    )


def build_model(args):
    geometry_feature_dim = 6 if args.geometry_features else 0
    if args.model == "fno":
        return FNO(
            feature_dim=28 + geometry_feature_dim,
            hidden_dim=args.hidden_dim,
            layers=args.layers,
            modes1=args.modes1,
            modes2=args.modes2,
            zero_output=args.zero_output,
            geometry_feature_dim=geometry_feature_dim,
        )
    return Transolver(
        feature_dim=27 + geometry_feature_dim,
        hidden_dim=args.hidden_dim,
        layers=args.layers,
        heads=args.heads,
        slice_num=args.slice_num,
        mlp_ratio=args.mlp_ratio,
        dropout=args.dropout,
        zero_output=args.zero_output,
        fourier_features=args.fourier_features,
        history_feature_dim=11 if args.disable_history_features else 0,
        normalize_strain_features=args.normalize_strain_features,
        time_fourier_features=args.time_fourier_features,
        time_one_hot_steps=args.time_one_hot_steps,
        pointwise_decoder=args.pointwise_decoder,
        pointwise_time_steps=args.pointwise_time_steps,
        separate_time_decoders=args.separate_time_decoders,
        geometry_feature_dim=geometry_feature_dim,
    )


def physics_objective(
    sample_potential,
    external_work,
    target_load,
    physics,
    objective,
    loading_mode,
):
    total_potential = sample_potential
    if loading_mode == "force":
        total_potential = total_potential - external_work
    if objective == "potential":
        sample_loss = total_potential
    elif objective == "normalized_potential":
        if loading_mode == "force":
            if target_load.ndim == 1:
                load = torch.stack((target_load, target_load), dim=-1)
            else:
                load = target_load
            load_scale = torch.linalg.norm(load, dim=-1) / (
                physics.material.young * physics.length
            )
            scale = load_scale + physics.material.yield_stress / physics.material.young
        else:
            if target_load.ndim == 1:
                right = target_load / physics.length
                top = target_load / physics.height
            else:
                right = target_load[..., 0] / physics.length
                top = target_load[..., 1] / physics.height
            scale = torch.sqrt(right.square() + top.square())
            scale = scale + physics.material.yield_stress / physics.material.young
        sample_loss = total_potential / scale.square().clamp_min(1e-12)
    else:
        raise ValueError("Unknown physics objective: " + str(objective))
    return sample_loss.mean()


def equilibrium_objective(stress, physics, batch, loading_mode):
    """Squared normalized free-DOF residual; uses no FEM field labels."""
    internal_force = physics.internal_force(stress, batch["element_mask"])
    if loading_mode == "force":
        free_dofs = physics.force_support_dof_mask(batch["node_mask"])
    else:
        free_dofs = physics.free_dof_mask(batch["node_mask"])
    free_force = internal_force * free_dofs.to(internal_force.dtype)
    numerator = free_force.square().sum(dim=(1, 2))
    # Detaching the scale prevents the optimizer from reducing the ratio by
    # artificially increasing reaction forces on prescribed boundaries.
    denominator = (
        internal_force.detach().square().sum(dim=(1, 2)).clamp_min(1e-12)
    )
    return (numerator / denominator).mean()


def pde_step_objective(
    sample_potential,
    external_work,
    target_load,
    stress,
    physics,
    batch,
    objective,
    loading_mode,
    equilibrium_weight=0.0,
):
    if objective == "equilibrium":
        return equilibrium_objective(stress, physics, batch, loading_mode)
    potential_kind = "normalized_potential" if objective == "hybrid" else objective
    loss = physics_objective(
        sample_potential,
        external_work,
        target_load,
        physics,
        potential_kind,
        loading_mode,
    )
    if objective == "hybrid":
        loss = loss + equilibrium_weight * equilibrium_objective(
            stress, physics, batch, loading_mode
        )
    return loss


def apply_model_displacement(
    physics,
    raw,
    batch,
    previous_displacement,
    target_load,
    delta_load,
    displacement_mode,
    boundary_ansatz,
    loading_mode,
):
    if loading_mode == "force":
        if displacement_mode == "total":
            return physics.apply_force_displacement(raw, batch["node_mask"])
        increment = physics.apply_force_increment(raw, batch["node_mask"])
        return previous_displacement + increment
    if displacement_mode == "total":
        return physics.apply_boundary_displacement(
            raw,
            batch["node_mask"],
            target_load,
            boundary_ansatz,
        )
    increment = physics.apply_boundary_increment(
        raw,
        batch["node_mask"],
        delta_load,
        boundary_ansatz,
    )
    return previous_displacement + increment


def learning_rate_at_epoch(initial_lr, minimum_lr, epoch, epochs):
    if epochs <= 1:
        return initial_lr
    progress = (epoch - 1) / (epochs - 1)
    cosine = 0.5 * (1.0 + np.cos(np.pi * progress))
    return minimum_lr + (initial_lr - minimum_lr) * cosine


def training_learning_rate(args, epoch):
    if args.lr_schedule == "cosine":
        return learning_rate_at_epoch(
            args.lr, args.min_lr, epoch, args.epochs
        )
    if args.lr_schedule != "full_path_staged":
        raise ValueError("Unknown learning-rate schedule: " + args.lr_schedule)
    if epoch <= args.lr_stage1_epochs:
        return learning_rate_at_epoch(
            args.lr,
            args.lr_stage2,
            epoch,
            args.lr_stage1_epochs,
        )
    if epoch <= args.lr_stage2_epochs:
        return args.lr_stage2
    return args.min_lr


def training_grad_clip(args, epoch):
    if (
        args.lr_schedule == "full_path_staged"
        and epoch > args.lr_stage1_epochs
    ):
        return args.grad_clip_after_stage1
    return args.grad_clip


def ensure_finite_tensor(name, tensor, context=""):
    if torch.isfinite(tensor).all():
        return
    suffix = " ({})".format(context) if context else ""
    raise FloatingPointError(
        "Non-finite values detected in {}{}.".format(name, suffix)
    )


def ensure_finite_state_dict(state_dict, source):
    bad_names = []
    for name, value in state_dict.items():
        if not torch.is_tensor(value):
            continue
        if not (value.is_floating_point() or value.is_complex()):
            continue
        if not torch.isfinite(value).all():
            bad_names.append(name)
    if not bad_names:
        return
    preview = ", ".join(bad_names[:8])
    if len(bad_names) > 8:
        preview += ", ..."
    raise FloatingPointError(
        "Checkpoint {} contains non-finite model tensors: {}".format(
            source,
            preview,
        )
    )


def prepare_model_inputs(model, physics, batch, batch_size):
    full_coordinates = (
        physics.coordinates.to(torch.float32)[None].expand(batch_size, -1, -1)
        / physics.length
    )
    if getattr(model, "model_kind", "transolver") == "fno":
        node_count = len(physics.coordinates)
        node_indices = torch.arange(
            node_count,
            dtype=torch.long,
            device=full_coordinates.device,
        )[None].expand(batch_size, -1)
        token_mask = batch["node_mask"].to(torch.float32)
        return full_coordinates, node_indices, token_mask
    coordinates = physics.gather_active_nodes(
        full_coordinates,
        batch["active_node_indices"],
        batch["token_mask"],
    )
    return coordinates, batch["active_node_indices"], batch["token_mask"]


def model_node_features(
    model,
    physics,
    displacement,
    state,
    batch,
    node_indices,
    token_mask,
    current,
    delta,
    loading_mode,
    time_coordinate=None,
):
    strain_scale = 1.0
    if getattr(model, "normalize_strain_features", False):
        strain_scale = physics.material.yield_stress / physics.material.young
    features = make_node_features(
        physics,
        displacement,
        state,
        batch["element_mask"],
        node_indices,
        token_mask,
        current,
        delta,
        loading_mode,
        strain_scale=strain_scale,
    ).to(torch.float32)
    if int(getattr(model, "geometry_feature_dim", 0)):
        geometry_features = make_geometry_node_features(
            physics,
            batch["node_mask"],
            node_indices,
            token_mask,
        )
        features = torch.cat((features, geometry_features), dim=-1)
    time_bands = int(getattr(model, "time_fourier_features", 0))
    time_one_hot_steps = int(getattr(model, "time_one_hot_steps", 0))
    if time_bands or time_one_hot_steps:
        if time_coordinate is None:
            raise ValueError("time_coordinate is required with time features")
        time_coordinate = time_coordinate.to(features.dtype)
    if time_bands:
        frequency = (2.0 ** torch.arange(
            time_bands,
            dtype=features.dtype,
            device=features.device,
        )) * (2.0 * np.pi)
        phase = time_coordinate[:, None] * frequency[None]
        time_features = torch.cat(
            (time_coordinate[:, None], phase.sin(), phase.cos()), dim=-1
        )
        time_features = time_features[:, None, :].expand(
            -1, features.shape[1], -1
        )
        features = torch.cat((features, time_features), dim=-1) # 时间9个维度：1+4+4，总共36个维度。这里没有坐标，换成了位移场，然后4个全局坐标
    if time_one_hot_steps:
        step_index = torch.round(
            time_coordinate * time_one_hot_steps
        ).to(torch.long).clamp(1, time_one_hot_steps) - 1
        one_hot = torch.nn.functional.one_hot(
            step_index, num_classes=time_one_hot_steps
        ).to(features.dtype)
        one_hot = one_hot[:, None, :].expand(-1, features.shape[1], -1)
        features = torch.cat((features, one_hot), dim=-1)
    if getattr(model, "model_kind", "transolver") == "fno":
        mask_feature = batch["node_mask"][..., None].to(features.dtype)
        features = torch.cat((features, mask_feature), dim=-1)
    return features


def full_model_output(model, physics, raw, batch, node_indices, token_mask):
    if getattr(model, "model_kind", "transolver") == "fno":
        return raw.to(torch.float64)
    return physics.scatter_active_nodes(
        raw.to(torch.float64),
        node_indices,
        token_mask,
    )


def rollout_physics(
    model,
    physics,
    batch,
    training,
    amp_enabled,
    displacement_mode,
    boundary_ansatz,
    objective,
    loading_mode,
    equilibrium_weight=0.0,
):
    schedule = batch["schedule"]
    batch_size = schedule.shape[0]
    schedule_length = schedule.shape[1]
    displacement = torch.zeros(
        batch_size,
        len(physics.coordinates),
        2,
        dtype=torch.float64,
        device=schedule.device,
    )
    state = physics.zero_state(batch_size)
    coordinates, node_indices, model_token_mask = prepare_model_inputs(
        model,
        physics,
        batch,
        batch_size,
    )
    objective_total = 0.0
    potential_total = 0.0
    n_steps = schedule_length - 1
    context = torch.enable_grad if training else torch.no_grad
    with context():
        for step in range(n_steps):
            current = schedule[:, step]
            delta = schedule[:, step + 1] - current
            features = model_node_features(
                model,
                physics,
                displacement,
                state,
                batch,
                node_indices,
                model_token_mask,
                current,
                delta,
                loading_mode,
                torch.full_like(current[..., 0] if current.ndim > 1 else current, (step + 1) / n_steps),
            )
            with torch.autocast(
                device_type=schedule.device.type,
                dtype=torch.float16,
                enabled=amp_enabled,
            ):
                raw = model(
                    coordinates,
                    features,
                    model_token_mask,
                )
            raw = full_model_output(
                model,
                physics,
                raw,
                batch,
                node_indices,
                model_token_mask,
            )
            displacement_new = apply_model_displacement(
                physics,
                raw,
                batch,
                displacement,
                schedule[:, step + 1],
                delta,
                displacement_mode,
                boundary_ansatz,
                loading_mode,
            )
            sample_potential, state_new, fields = physics.step(
                displacement_new,
                state,
                batch["element_mask"],
            )
            external_work = torch.zeros_like(sample_potential)
            if loading_mode == "force":
                external_work = physics.external_work(
                    displacement_new,
                    schedule[:, step + 1],
                    batch["node_mask"],
                    batch["element_mask"],
                )
            loss = pde_step_objective(
                sample_potential, external_work, schedule[:, step + 1],
                fields["stress"], physics, batch, objective, loading_mode,
                equilibrium_weight,
            )
            ensure_finite_tensor(
                "loss",
                loss,
                "rollout step {}".format(step),
            )
            if training:
                (loss / n_steps).backward()
            objective_total += float(loss.detach())
            potential_total += float(
                sample_potential.mean().detach()
            )
            displacement = displacement_new.detach()
            state = state_new.detach()
    return {
        "objective": objective_total / n_steps,
        "potential": potential_total / n_steps,
    }


def target_state_at_step(batch, step):
    return PlasticState(
        batch["target_plastic_strain"][:, step],
        batch["target_peeq"][:, step],
        batch["target_back_stress"][:, step],
    )


def supervised_displacement_loss(
    prediction,
    target,
    node_mask,
    normalization="step",
    trajectory_scale=None,
):
    mask = node_mask[..., None].to(prediction.dtype)
    error = (prediction - target).square() * mask
    target_norm = target.square() * mask
    sample_error = error.sum(dim=(1, 2))
    if normalization == "trajectory":
        if trajectory_scale is None:
            raise ValueError("trajectory_scale is required for trajectory normalization")
        sample_scale = trajectory_scale
    elif normalization == "step":
        sample_scale = target_norm.sum(dim=(1, 2)).clamp_min(1e-12)
    elif normalization == "mse":
        active_values = (mask.sum(dim=(1, 2)) * prediction.shape[-1]).clamp_min(1.0)
        sample_scale = active_values
    else:
        raise ValueError("Unknown data loss normalization: " + str(normalization))
    return (sample_error / sample_scale).mean()


def rollout_data_driven(
    model,
    physics,
    batch,
    training,
    amp_enabled,
    displacement_mode,
    boundary_ansatz,
    loading_mode,
    data_rollout,
    data_loss_normalization,
    focus_step,
    focus_weight,
    optimizer=None,
    optimizer_mode="trajectory",
    grad_clip=1.0,
    inner_steps=1,
    focus_only=False,
):
    schedule = batch["schedule"]
    target_displacement = batch["target_displacement"]
    batch_size = schedule.shape[0]
    schedule_length = schedule.shape[1]
    displacement = torch.zeros(
        batch_size,
        len(physics.coordinates),
        2,
        dtype=torch.float64,
        device=schedule.device,
    )
    state = physics.zero_state(batch_size)
    coordinates, node_indices, model_token_mask = prepare_model_inputs(
        model,
        physics,
        batch,
        batch_size,
    )
    loss_total = 0.0
    stepwise_grad_norms = []
    n_steps = schedule_length - 1
    trajectory_scale = None
    if data_loss_normalization == "trajectory":
        mask = batch["node_mask"][:, None, :, None].to(target_displacement.dtype)
        trajectory_scale = (
            target_displacement[:, 1:].square().mul(mask).sum(dim=(1, 2, 3))
            / n_steps
        ).clamp_min(1e-12)
    context = torch.enable_grad if training else torch.no_grad
    with context():
        step_order = list(range(n_steps))
        if (
            training
            and optimizer_mode == "stepwise"
            and data_rollout == "teacher_forcing"
        ):
            # Teacher-forced steps are independent. Random order prevents the
            # final load steps from consistently overwriting earlier updates.
            step_order = torch.randperm(n_steps).tolist()
            if focus_weight > 0.0 and 1 <= focus_step <= n_steps:
                focus_index = focus_step - 1
                step_order = (
                    []
                    if focus_only
                    else [step for step in step_order if step != focus_index]
                )
                step_order.extend([focus_index] * max(1, inner_steps))
        for step in step_order:
            if training and optimizer_mode == "stepwise":
                if optimizer is None:
                    raise ValueError("Stepwise data training requires an optimizer.")
                optimizer.zero_grad(set_to_none=True)
            current = schedule[:, step]
            delta = schedule[:, step + 1] - current
            if data_rollout == "teacher_forcing":
                previous_displacement = target_displacement[:, step].detach()
                previous_state = target_state_at_step(batch, step).detach()
            else:
                previous_displacement = displacement.detach()
                previous_state = state.detach()
            features = model_node_features(
                model,
                physics,
                previous_displacement,
                previous_state,
                batch,
                node_indices,
                model_token_mask,
                current,
                delta,
                loading_mode,
                torch.full_like(current[..., 0] if current.ndim > 1 else current, (step + 1) / n_steps),
            )
            with torch.autocast(
                device_type=schedule.device.type,
                dtype=torch.float16,
                enabled=amp_enabled,
            ):
                raw = model(
                    coordinates,
                    features,
                    model_token_mask,
                )
            raw = full_model_output(
                model,
                physics,
                raw,
                batch,
                node_indices,
                model_token_mask,
            )
            prediction = apply_model_displacement(
                physics,
                raw,
                batch,
                previous_displacement,
                schedule[:, step + 1],
                delta,
                displacement_mode,
                boundary_ansatz,
                loading_mode,
            )
            loss = supervised_displacement_loss(
                prediction,
                target_displacement[:, step + 1],
                batch["node_mask"],
                data_loss_normalization,
                trajectory_scale,
            )
            if focus_weight > 0.0 and step + 1 == focus_step:
                focus_loss = supervised_displacement_loss(
                    prediction,
                    target_displacement[:, step + 1],
                    batch["node_mask"],
                    "step",
                )
                # The outer loop divides every step loss by n_steps.  Multiply
                # here so focus_weight is the effective coefficient of this
                # one relative-error term in the full trajectory objective.
                loss = loss + focus_weight * n_steps * focus_loss
            ensure_finite_tensor(
                "data loss",
                loss,
                "data-driven rollout step {}".format(step),
            )
            if training:
                if optimizer_mode == "stepwise":
                    loss.backward()
                    grad_norm = float(
                        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                    )
                    ensure_finite_tensor(
                        "gradient norm",
                        torch.as_tensor(grad_norm),
                        "data-driven rollout step {}".format(step),
                    )
                    optimizer.step()
                    stepwise_grad_norms.append(grad_norm)
                else:
                    (loss / n_steps).backward()
            loss_total += float(loss.detach())
            if data_rollout == "teacher_forcing":
                displacement = target_displacement[:, step + 1].detach()
                state = target_state_at_step(batch, step + 1).detach()
            else:
                with torch.no_grad():
                    _, state, _ = physics.step(
                        prediction.detach(),
                        previous_state,
                        batch["element_mask"],
                    )
                displacement = prediction.detach()
    return {
        "objective": loss_total / n_steps,
        "potential": 0.0,
        "grad_norm": (
            float(max(stepwise_grad_norms)) if stepwise_grad_norms else None
        ),
    }


def data_step_from_cached_state(
    model,
    physics,
    batch,
    previous_displacement,
    previous_state,
    step,
    amp_enabled,
    displacement_mode,
    boundary_ansatz,
    loading_mode,
    data_loss_normalization,
):
    """Predict one physical step from a previously optimized cached state."""
    schedule = batch["schedule"]
    n_steps = schedule.shape[1] - 1
    coordinates, node_indices, model_token_mask = prepare_model_inputs(
        model, physics, batch, schedule.shape[0]
    )
    current = schedule[:, step]
    delta = schedule[:, step + 1] - current
    features = model_node_features(
        model,
        physics,
        previous_displacement,
        previous_state,
        batch,
        node_indices,
        model_token_mask,
        current,
        delta,
        loading_mode,
        torch.full_like(
            current[..., 0] if current.ndim > 1 else current,
            (step + 1) / n_steps,
        ),
    )
    with torch.autocast(
        device_type=schedule.device.type,
        dtype=torch.float16,
        enabled=amp_enabled,
    ):
        raw = model(coordinates, features, model_token_mask)
    raw = full_model_output(
        model, physics, raw, batch, node_indices, model_token_mask
    )
    prediction = apply_model_displacement(
        physics,
        raw,
        batch,
        previous_displacement,
        schedule[:, step + 1],
        delta,
        displacement_mode,
        boundary_ansatz,
        loading_mode,
    )
    trajectory_scale = None
    if data_loss_normalization == "trajectory":
        mask = batch["node_mask"][:, None, :, None].to(
            batch["target_displacement"].dtype
        )
        trajectory_scale = (
            batch["target_displacement"][:, 1:]
            .square()
            .mul(mask)
            .sum(dim=(1, 2, 3))
            / n_steps
        ).clamp_min(1e-12)
    loss = supervised_displacement_loss(
        prediction,
        batch["target_displacement"][:, step + 1],
        batch["node_mask"],
        data_loss_normalization,
        trajectory_scale,
    )
    mask = batch["node_mask"][..., None].to(prediction.dtype)
    difference_norm = ((prediction - batch["target_displacement"][:, step + 1])
                       .square().mul(mask).sum(dim=(1, 2))).sqrt()
    target_norm = (batch["target_displacement"][:, step + 1]
                   .square().mul(mask).sum(dim=(1, 2))).sqrt().clamp_min(1e-12)
    relative_error = (difference_norm / target_norm).mean()
    _, next_state, _ = physics.step(
        prediction, previous_state, batch["element_mask"]
    )
    return prediction, next_state, loss, relative_error


def global_stepwise_data_update(
    model,
    physics,
    store,
    records,
    optimizer,
    batch_size,
    rng,
    device,
    amp_enabled,
    displacement_mode,
    boundary_ansatz,
    loading_mode,
    data_loss_normalization,
    inner_steps,
    grad_clip,
    step_target_error,
):
    """Converge each physical step over every record before advancing."""
    node_count = len(physics.coordinates)
    zero_state = physics.zero_state(1)
    displacement_cache = {
        record.trajectory_id: torch.zeros(
            node_count, 2, dtype=torch.float64
        )
        for record in records
    }
    state_cache = {
        record.trajectory_id: PlasticState(
            zero_state.plastic_strain[0].cpu().clone(),
            zero_state.peeq[0].cpu().clone(),
            zero_state.back_stress[0].cpu().clone(),
        )
        for record in records
    }
    schedule_length = store.physics_batch([records[0]], device)["schedule"].shape[1]
    objectives = []
    grad_norms = []
    for step in range(schedule_length - 1):
        final_pass_error = np.inf
        passes_used = 0
        for pass_index in range(inner_steps):
            pass_errors = []
            pass_objectives = []
            for records_batch in shuffled_batches(records, batch_size, rng):
                batch = store.supervised_batch(records_batch, device)
                previous_displacement = torch.stack(
                    [displacement_cache[r.trajectory_id] for r in records_batch]
                ).to(device)
                previous_state = PlasticState(
                    torch.stack([
                        state_cache[r.trajectory_id].plastic_strain
                        for r in records_batch
                    ]).to(device),
                    torch.stack([
                        state_cache[r.trajectory_id].peeq for r in records_batch
                    ]).to(device),
                    torch.stack([
                        state_cache[r.trajectory_id].back_stress
                        for r in records_batch
                    ]).to(device),
                )
                optimizer.zero_grad(set_to_none=True)
                _, _, loss, relative_error = data_step_from_cached_state(
                    model,
                    physics,
                    batch,
                    previous_displacement,
                    previous_state,
                    step,
                    amp_enabled,
                    displacement_mode,
                    boundary_ansatz,
                    loading_mode,
                    data_loss_normalization,
                )
                ensure_finite_tensor(
                    "data loss", loss, "global stepwise step {}".format(step + 1)
                )
                loss.backward()
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    model.parameters(), grad_clip
                )
                ensure_finite_tensor(
                    "gradient norm",
                    grad_norm,
                    "global stepwise step {}".format(step + 1),
                )
                optimizer.step()
                grad_norms.append(float(grad_norm))
                pass_errors.append(float(relative_error.detach()))
                pass_objectives.append(float(loss.detach()))
            passes_used = pass_index + 1
            final_pass_error = float(np.mean(pass_errors))
            if step_target_error > 0.0 and final_pass_error < step_target_error:
                break

        commit_errors = []
        commit_objectives = []
        model.eval()
        with torch.no_grad():
            for records_batch in shuffled_batches(records, batch_size, rng):
                batch = store.supervised_batch(records_batch, device)
                previous_displacement = torch.stack(
                    [displacement_cache[r.trajectory_id] for r in records_batch]
                ).to(device)
                previous_state = PlasticState(
                    torch.stack([
                        state_cache[r.trajectory_id].plastic_strain
                        for r in records_batch
                    ]).to(device),
                    torch.stack([
                        state_cache[r.trajectory_id].peeq for r in records_batch
                    ]).to(device),
                    torch.stack([
                        state_cache[r.trajectory_id].back_stress
                        for r in records_batch
                    ]).to(device),
                )
                prediction, next_state, loss, relative_error = (
                    data_step_from_cached_state(
                        model,
                        physics,
                        batch,
                        previous_displacement,
                        previous_state,
                        step,
                        amp_enabled,
                        displacement_mode,
                        boundary_ansatz,
                        loading_mode,
                        data_loss_normalization,
                    )
                )
                commit_errors.append(float(relative_error))
                commit_objectives.append(float(loss))
                for row, record in enumerate(records_batch):
                    displacement_cache[record.trajectory_id] = (
                        prediction[row].detach().cpu()
                    )
                    state_cache[record.trajectory_id] = PlasticState(
                        next_state.plastic_strain[row].detach().cpu(),
                        next_state.peeq[row].detach().cpu(),
                        next_state.back_stress[row].detach().cpu(),
                    )
        model.train()
        step_error = float(np.mean(commit_errors))
        step_objective = float(np.mean(commit_objectives))
        objectives.append(step_objective)
        print(
            "global stepwise {}/{}: passes={}, displacement_rel_l2={:.6e}, loss={:.6e}".format(
                step + 1,
                schedule_length - 1,
                passes_used,
                step_error,
                step_objective,
            ),
            flush=True,
        )
    return {
        "objective": float(np.mean(objectives)),
        "potential": 0.0,
        "grad_norm": float(np.mean(grad_norms)),
    }


def stepwise_physics_update(
    model,
    physics,
    batch,
    optimizer,
    amp_enabled,
    displacement_mode,
    boundary_ansatz,
    objective,
    loading_mode,
    inner_steps,
    grad_clip,
    equilibrium_weight=0.0,
):
    schedule = batch["schedule"]
    batch_size = schedule.shape[0]
    schedule_length = schedule.shape[1]
    displacement = torch.zeros(
        batch_size,
        len(physics.coordinates),
        2,
        dtype=torch.float64,
        device=schedule.device,
    )
    state = physics.zero_state(batch_size)
    coordinates, node_indices, model_token_mask = prepare_model_inputs(
        model,
        physics,
        batch,
        batch_size,
    )
    objectives = []
    potentials = []
    grad_norms = []

    def model_step(step):
        current = schedule[:, step]
        delta = schedule[:, step + 1] - current
        features = model_node_features(
            model,
            physics,
            displacement,
            state,
            batch,
            node_indices,
            model_token_mask,
            current,
            delta,
            loading_mode,
            torch.full_like(current[..., 0] if current.ndim > 1 else current, (step + 1) / (schedule_length - 1)),
        )
        with torch.autocast(
            device_type=schedule.device.type,
            dtype=torch.float16,
            enabled=amp_enabled,
        ):
            raw = model(coordinates, features, model_token_mask) # 模型最直接的输出
        raw = full_model_output(
            model,
            physics,
            raw,
            batch,
            node_indices,
            model_token_mask,
        )
        displacement_new = apply_model_displacement(
            physics,
            raw,
            batch,
            displacement,
            schedule[:, step + 1],
            delta,
            displacement_mode,
            boundary_ansatz,
            loading_mode,
        )
        sample_potential, state_new, fields = physics.step(
            displacement_new,
            state,
            batch["element_mask"],
        )
        external_work = torch.zeros_like(sample_potential)
        if loading_mode == "force":
            external_work = physics.external_work(
                displacement_new,
                schedule[:, step + 1],
                batch["node_mask"],
                batch["element_mask"],
            )
        loss = pde_step_objective(
            sample_potential, external_work, schedule[:, step + 1],
            fields["stress"], physics, batch, objective, loading_mode,
            equilibrium_weight,
        )
        ensure_finite_tensor(
            "loss",
            loss,
            "stepwise step {}".format(step),
        )
        return displacement_new, state_new, sample_potential, loss

    def optimize_step(step):
        nonlocal displacement, state
        displacement = displacement.detach()
        state = state.detach()
        for _ in range(inner_steps):
            optimizer.zero_grad(set_to_none=True)
            _, _, _, loss = model_step(step)
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                grad_clip,
            )
            ensure_finite_tensor(
                "gradient norm",
                grad_norm,
                "stepwise step {}".format(step),
            )
            grad_norms.append(float(grad_norm))
            optimizer.step()
        with torch.no_grad():
            displacement, state, sample_potential, loss = model_step(step)
        objectives.append(float(loss))
        potentials.append(float(sample_potential.mean()))

    model.train()
    for step in range(schedule_length - 1):
        optimize_step(step)
    return {
        "objective": float(np.mean(objectives)),
        "potential": float(np.mean(potentials)),
        "grad_norm": float(np.mean(grad_norms)),
    }


def replay_physics_update(
    model,
    physics,
    batch,
    optimizer,
    amp_enabled,
    displacement_mode,
    boundary_ansatz,
    objective,
    loading_mode,
    inner_steps,
    grad_clip,
    equilibrium_weight=0.0,
):
    """Optimize cached rollout steps in random order using PDE losses only."""
    schedule = batch["schedule"]
    batch_size, schedule_length = schedule.shape[:2]
    n_steps = schedule_length - 1
    coordinates, node_indices, model_token_mask = prepare_model_inputs(
        model, physics, batch, batch_size
    )

    def model_step(step, displacement, state):
        current = schedule[:, step]
        delta = schedule[:, step + 1] - current
        time_coordinate = torch.full_like(
            current[..., 0] if current.ndim > 1 else current,
            (step + 1) / n_steps,
        )
        features = model_node_features(
            model, physics, displacement, state, batch,
            node_indices, model_token_mask, current, delta,
            loading_mode, time_coordinate,
        )
        with torch.autocast(
            device_type=schedule.device.type,
            dtype=torch.float16,
            enabled=amp_enabled,
        ):
            raw = model(coordinates, features, model_token_mask)
        raw = full_model_output(
            model, physics, raw, batch, node_indices, model_token_mask
        )
        displacement_new = apply_model_displacement(
            physics, raw, batch, displacement, schedule[:, step + 1], delta,
            displacement_mode, boundary_ansatz, loading_mode,
        )
        sample_potential, state_new, fields = physics.step(
            displacement_new, state, batch["element_mask"]
        )
        external_work = torch.zeros_like(sample_potential)
        if loading_mode == "force":
            external_work = physics.external_work(
                displacement_new, schedule[:, step + 1],
                batch["node_mask"], batch["element_mask"],
            )
        loss = pde_step_objective(
            sample_potential, external_work, schedule[:, step + 1],
            fields["stress"], physics, batch, objective, loading_mode,
            equilibrium_weight,
        )
        return displacement_new, state_new, sample_potential, loss

    displacement = torch.zeros(
        batch_size, len(physics.coordinates), 2,
        dtype=torch.float64, device=schedule.device,
    )
    state = physics.zero_state(batch_size)
    cached_displacements = []
    cached_states = []
    model.eval()
    with torch.no_grad():
        for step in range(n_steps):
            cached_displacements.append(displacement.detach())
            cached_states.append(PlasticState(
                state.plastic_strain.detach(),
                state.peeq.detach(),
                state.back_stress.detach(),
            ))
            displacement, state, _, _ = model_step(step, displacement, state)

    objectives = []
    potentials = []
    grad_norms = []
    model.train()
    replay_order = torch.randperm(n_steps).tolist()
    for step in replay_order:
        displacement = cached_displacements[step]
        state = cached_states[step]
        for _ in range(inner_steps):
            optimizer.zero_grad(set_to_none=True)
            _, _, _, loss = model_step(step, displacement, state)
            ensure_finite_tensor("loss", loss, "replay step {}".format(step))
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), grad_clip
            )
            ensure_finite_tensor(
                "gradient norm", grad_norm, "replay step {}".format(step)
            )
            optimizer.step()
            grad_norms.append(float(grad_norm))
        with torch.no_grad():
            _, _, sample_potential, loss = model_step(step, displacement, state)
        objectives.append(float(loss))
        potentials.append(float(sample_potential.mean()))
    return {
        "objective": float(np.mean(objectives)),
        "potential": float(np.mean(potentials)),
        "grad_norm": float(np.mean(grad_norms)),
    }


def relative_l2(prediction, target, mask=None):
    prediction = np.asarray(prediction)
    target = np.asarray(target)
    if mask is not None:
        mask = np.asarray(mask, dtype=bool)
        prediction = prediction[mask]
        target = target[mask]
    return float(
        np.linalg.norm(prediction - target)
        / max(np.linalg.norm(target), 1e-12)
    )


def von_mises(stress):
    stress = np.asarray(stress)
    mean = stress[..., :3].mean(axis=-1, keepdims=True)
    deviatoric = stress.copy()
    deviatoric[..., :3] -= mean
    return np.sqrt(np.maximum(1.5 * voigt_inner_np(deviatoric, deviatoric), 0.0))


def predict_evaluation_step(
    model,
    physics,
    batch,
    evaluation_step,
    amp_enabled,
    displacement_mode,
    boundary_ansatz,
    loading_mode,
):
    schedule = batch["schedule"]
    batch_size = schedule.shape[0]
    schedule_length = schedule.shape[1]
    if evaluation_step < 1 or evaluation_step >= schedule_length:
        raise ValueError(
            "Evaluation step {} is outside the available range [1, {}].".format(
                evaluation_step,
                schedule_length - 1,
            )
        )
    displacement = torch.zeros(
        batch_size,
        len(physics.coordinates),
        2,
        dtype=torch.float64,
        device=schedule.device,
    )
    state = physics.zero_state(batch_size)
    coordinates, node_indices, model_token_mask = prepare_model_inputs(
        model,
        physics,
        batch,
        batch_size,
    )
    stress = torch.zeros(
        batch_size,
        len(physics.connectivity),
        physics.gauss_b.shape[1],
        4,
        dtype=torch.float64,
        device=schedule.device,
    )
    model.eval()
    with torch.no_grad():
        for step in range(schedule_length - 1):
            current = schedule[:, step]
            delta = schedule[:, step + 1] - current
            features = model_node_features(
                model,
                physics,
                displacement,
                state,
                batch,
                node_indices,
                model_token_mask,
                current,
                delta,
                loading_mode,
                torch.full_like(
                    current[..., 0] if current.ndim > 1 else current,
                    (step + 1) / (schedule_length - 1),
                ),
            )
            with torch.autocast(
                device_type=schedule.device.type,
                dtype=torch.float16,
                enabled=amp_enabled,
            ):
                raw = model(coordinates, features, model_token_mask)
            raw = full_model_output(
                model,
                physics,
                raw,
                batch,
                node_indices,
                model_token_mask,
            )
            displacement = apply_model_displacement(
                physics,
                raw,
                batch,
                displacement,
                schedule[:, step + 1],
                delta,
                displacement_mode,
                boundary_ansatz,
                loading_mode,
            )
            _, state, fields = physics.step(
                displacement,
                state,
                batch["element_mask"],
            )
            stress = fields["stress"]
            displacement = displacement.detach()
            state = state.detach()
            if step + 1 == evaluation_step:
                break
    return {
        "displacement": displacement.cpu().numpy(),
        "stress": stress.cpu().numpy(),
        "peeq": state.peeq.cpu().numpy(),
        "back_stress": state.back_stress.cpu().numpy(),
    }


def summarize_errors(values):
    values = np.asarray(values, dtype=np.float64)
    return float(np.mean(values)), float(np.std(values))


def evaluate_step_errors(
    model,
    physics,
    store,
    records,
    batch_size,
    device,
    evaluation_step,
    amp_enabled,
    displacement_mode,
    boundary_ansatz,
    loading_mode,
):
    displacement_errors = []
    peeq_errors = []
    von_mises_errors = []
    back_stress_mises_errors = []
    equilibrium_residuals = []
    for records_batch in shuffled_batches(
        records,
        batch_size,
        np.random.default_rng(0),
    ):
        batch = store.physics_batch(records_batch, device)
        prediction = predict_evaluation_step(
            model,
            physics,
            batch,
            evaluation_step,
            amp_enabled,
            displacement_mode,
            boundary_ansatz,
            loading_mode,
        )
        predicted_stress = torch.as_tensor(
            prediction["stress"], dtype=torch.float64, device=device
        )
        internal_force = physics.internal_force(
            predicted_stress, batch["element_mask"]
        )
        free_dofs = physics.free_dof_mask(batch["node_mask"])
        for row, record in enumerate(records_batch):
            geometry = store.geometry(record.geometry_id)
            fem = store.fem_fields(record)
            node_mask = np.broadcast_to(
                geometry["node_mask"][:, None],
                prediction["displacement"][row].shape,
            )
            gp_mask = np.broadcast_to(
                geometry["element_mask"][:, None],
                prediction["peeq"][row].shape,
            )
            displacement_errors.append(
                relative_l2(
                    prediction["displacement"][row],
                    fem["displacement"][evaluation_step],
                    node_mask,
                )
            )
            peeq_errors.append(
                relative_l2(
                    prediction["peeq"][row],
                    fem["peeq"][evaluation_step],
                    gp_mask,
                )
            )
            von_mises_errors.append(
                relative_l2(
                    von_mises(prediction["stress"][row]),
                    von_mises(fem["stress"][evaluation_step]),
                    gp_mask,
                )
            )
            back_stress_mises_errors.append(
                relative_l2(
                    von_mises(prediction["back_stress"][row]),
                    von_mises(fem["back_stress"][evaluation_step]),
                    gp_mask,
                )
            )
            free_norm = torch.linalg.norm(internal_force[row][free_dofs[row]])
            full_norm = torch.linalg.norm(internal_force[row]).clamp_min(1e-12)
            equilibrium_residuals.append(float((free_norm / full_norm).cpu()))
    displacement_mean, displacement_std = summarize_errors(displacement_errors)
    peeq_mean, peeq_std = summarize_errors(peeq_errors)
    von_mises_mean, von_mises_std = summarize_errors(von_mises_errors)
    back_stress_mises_mean, back_stress_mises_std = summarize_errors(
        back_stress_mises_errors
    )
    equilibrium_mean, equilibrium_std = summarize_errors(equilibrium_residuals)
    return {
        "evaluation_step": int(evaluation_step),
        "step_displacement_rel_l2_mean": displacement_mean,
        "step_displacement_rel_l2_std": displacement_std,
        "step_peeq_rel_l2_mean": peeq_mean,
        "step_peeq_rel_l2_std": peeq_std,
        "step_von_mises_rel_l2_mean": von_mises_mean,
        "step_von_mises_rel_l2_std": von_mises_std,
        "step_back_stress_mises_rel_l2_mean": back_stress_mises_mean,
        "step_back_stress_mises_rel_l2_std": back_stress_mises_std,
        "step_equilibrium_residual_mean": equilibrium_mean,
        "step_equilibrium_residual_std": equilibrium_std,
    }


def split_train_test_records(records, test_fraction, seed):
    records = list(records)
    if not 0.0 <= test_fraction < 1.0:
        raise ValueError("--test-fraction must be in [0, 1).")
    if test_fraction == 0.0:
        return records, records
    if len(records) < 2:
        raise ValueError("At least two trajectories are required for a train/test split.")

    rng = np.random.default_rng(seed)
    order = rng.permutation(len(records))
    test_count = int(round(len(records) * test_fraction))
    test_count = min(max(test_count, 1), len(records) - 1)
    test_indices = set(order[:test_count])
    train_records = [
        record for index, record in enumerate(records) if index not in test_indices
    ]
    test_records = [
        record for index, record in enumerate(records) if index in test_indices
    ]
    return train_records, test_records


def train(args):
    if args.inner_steps < 1:
        raise ValueError("--inner-steps must be at least 1.")
    if args.evaluation_step < 1:
        raise ValueError("--evaluation-step must be at least 1.")
    if args.optimizer_mode == "global_stepwise" and args.training_mode != "data":
        raise ValueError("--optimizer-mode global_stepwise requires --training-mode data.")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(
        "cpu" if args.cpu or not torch.cuda.is_available() else "cuda"
    )
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    store = TrajectoryStore(args.data)
    loading_mode = args.loading_mode
    if loading_mode == "auto":
        loading_mode = getattr(store, "loading_mode", "displacement")
    records = store.records
    if not records:
        raise ValueError("Dataset must contain at least one trajectory.")
    if args.max_trajectories:
        records = records[: args.max_trajectories]
    split_seed = args.seed if args.split_seed is None else args.split_seed
    train_records, test_records = split_train_test_records(
        records,
        args.test_fraction,
        split_seed,
    )
    material = Material(**{key: float(value) for key, value in store.material.items()})
    physics = IncrementalPlasticity(
        store.mesh, material, args.length, args.height
    ).to(device)
    model = build_model(args).to(device)
    if args.freeze_transolver_backbone:
        if not hasattr(model, "net"):
            raise ValueError("The selected model has no Transolver backbone to freeze.")
        for parameter in model.net.parameters():
            parameter.requires_grad_(False)
    resume_checkpoint = None
    start_epoch = 1
    history = []
    nonfinite_events = []
    best_physics_loss = np.inf
    if args.resume:
        resume_checkpoint = torch.load(
            args.resume,
            map_location=device,
            weights_only=False,
        )
        ensure_finite_state_dict(resume_checkpoint["model_state"], args.resume)
        model.load_state_dict(resume_checkpoint["model_state"])
        start_epoch = int(resume_checkpoint["epoch"]) + 1
        history_path = output_dir / "history.json"
        # A checkpoint can be used as initialization for a different rollout or
        # objective.  Its selection metric is comparable only when continuing
        # the same run directory with its existing history.
        checkpoint_loss = resume_checkpoint.get(
            "selection_physics_loss",
            resume_checkpoint.get("validation_physics_loss"),
        )
        if history_path.exists() and checkpoint_loss is not None:
            best_physics_loss = float(checkpoint_loss)
        if history_path.exists():
            with open(history_path) as handle:
                history = json.load(handle)
            previous = []
            for row in history:
                value = row.get(
                    "selection_physics_loss",
                    row.get("train_physics_loss"),
                )
                if value is not None:
                    previous.append(value)
            if previous:
                best_physics_loss = min(best_physics_loss, min(previous))
        nonfinite_path = output_dir / "nonfinite_trajectories.json"
        if nonfinite_path.exists():
            with open(nonfinite_path) as handle:
                nonfinite_events = json.load(handle)
            excluded_ids = {
                event["trajectory_id"] for event in nonfinite_events
            }
            train_records = [
                record
                for record in train_records
                if record.trajectory_id not in excluded_ids
            ]
            print(
                "excluding {} previously recorded non-finite trajectories".format(
                    len(excluded_ids)
                ),
                flush=True,
            )
        print(
            "resuming {} from epoch {}".format(args.resume, start_epoch),
            flush=True,
        )
    if start_epoch > args.epochs:
        raise ValueError(
            "Resume checkpoint is already at or beyond the requested epochs."
        )
    trainable_parameters = [
        parameter for parameter in model.parameters() if parameter.requires_grad
    ]
    if not trainable_parameters:
        raise ValueError("No trainable model parameters remain.")
    optimizer = torch.optim.AdamW(
        trainable_parameters, lr=args.lr, weight_decay=args.weight_decay
    )
    if (
        resume_checkpoint
        and not args.reset_optimizer
        and "optimizer_state" in resume_checkpoint
    ):
        optimizer.load_state_dict(resume_checkpoint["optimizer_state"])
    amp_enabled = device.type == "cuda" and not args.no_amp
    if amp_enabled and getattr(model, "model_kind", "transolver") == "fno":
        amp_enabled = False
        print(
            "disabling AMP for FNO spectral layers to keep FFT training in fp32",
            flush=True,
        )
    rng = np.random.default_rng(args.seed)
    optimizer_label = args.optimizer_mode
    if args.optimizer_mode in ("stepwise", "replay", "global_stepwise"):
        optimizer_label += "x{}".format(args.inner_steps)
    if args.optimizer_mode == "stepwise":
        optimizer_label += "[steps=all]"

    print(
        "training {}/{} {} trajectories on {} with {}/{}, mode={}, optimizer={}; "
        "evaluating {} trajectories".format(
            len(train_records),
            len(records),
            loading_mode,
            device,
            args.displacement_mode,
            args.boundary_ansatz,
            "{}:{}".format(args.training_mode, args.data_rollout)
            if args.training_mode == "data"
            else args.training_mode,
            optimizer_label,
            len(test_records),
        ),
        flush=True,
    )
    print(
        "schedule={}, lr={:.3e}->{:.3e} through epoch {}, then {:.3e} through "
        "epoch {}, then {:.3e}; grad_clip={:.1f} through epoch {}, then {:.1f}".format(
            args.lr_schedule,
            args.lr,
            args.lr_stage2,
            args.lr_stage1_epochs,
            args.lr_stage2,
            args.lr_stage2_epochs,
            args.min_lr,
            args.grad_clip,
            args.lr_stage1_epochs,
            args.grad_clip_after_stage1,
        ),
        flush=True,
    )
    for epoch in range(start_epoch, args.epochs + 1):
        current_lr = training_learning_rate(args, epoch)
        current_grad_clip = training_grad_clip(args, epoch)
        for parameter_group in optimizer.param_groups:
            parameter_group["lr"] = current_lr
        model.train()
        train_objectives = []
        train_potentials = []
        excluded_this_epoch = set()
        global_values = None
        if args.optimizer_mode == "global_stepwise":
            global_values = global_stepwise_data_update(
                model,
                physics,
                store,
                train_records,
                optimizer,
                args.batch_size,
                rng,
                device,
                amp_enabled,
                args.displacement_mode,
                args.boundary_ansatz,
                loading_mode,
                args.data_loss_normalization,
                args.inner_steps,
                current_grad_clip,
                args.step_target_error,
            )
            train_objectives.append(global_values["objective"])
            train_potentials.append(global_values["potential"])
            grad_norm = global_values["grad_norm"]
        batch_source = (
            []
            if global_values is not None
            else shuffled_batches(train_records, args.batch_size, rng)
        )
        for batch_index, records_batch in enumerate(
            batch_source,
            start=1,
        ):
            if args.max_train_batches and batch_index > args.max_train_batches:
                break
            if args.training_mode == "data":
                batch = store.supervised_batch(records_batch, device)
                optimizer.zero_grad(set_to_none=True)
                values = rollout_data_driven(
                    model,
                    physics,
                    batch,
                    True,
                    amp_enabled,
                    args.displacement_mode,
                    args.boundary_ansatz,
                    loading_mode,
                    args.data_rollout,
                    args.data_loss_normalization,
                    args.focus_step,
                    args.focus_weight,
                    optimizer,
                    args.optimizer_mode,
                    current_grad_clip,
                    args.inner_steps,
                    args.focus_only,
                )
                if args.optimizer_mode == "stepwise":
                    grad_norm = values["grad_norm"]
                else:
                    grad_norm = float(
                        torch.nn.utils.clip_grad_norm_(
                            model.parameters(),
                            current_grad_clip,
                        )
                    )
                    ensure_finite_tensor(
                        "gradient norm",
                        torch.as_tensor(grad_norm),
                        "batch {}".format(batch_index),
                    )
                    optimizer.step()
            else:
                batch = store.physics_batch(records_batch, device)
            if args.training_mode == "pdes" and args.optimizer_mode == "replay":
                try:
                    values = replay_physics_update(
                        model,
                        physics,
                        batch,
                        optimizer,
                        amp_enabled,
                        args.displacement_mode,
                        args.boundary_ansatz,
                        args.objective,
                        loading_mode,
                        args.inner_steps,
                        current_grad_clip,
                        args.equilibrium_weight,
                    )
                except FloatingPointError as error:
                    optimizer.zero_grad(set_to_none=True)
                    if not args.skip_nonfinite_trajectories:
                        raise
                    failed_ids = [
                        record.trajectory_id for record in records_batch
                    ]
                    excluded_this_epoch.update(failed_ids)
                    for record in records_batch:
                        nonfinite_events.append(
                            {
                                "trajectory_id": record.trajectory_id,
                                "geometry_id": record.geometry_id,
                                "path_type": record.path_type,
                                "epoch": epoch,
                                "batch": batch_index,
                                "reason": str(error),
                            }
                        )
                    with open(
                        output_dir / "nonfinite_trajectories.json", "w"
                    ) as handle:
                        json.dump(nonfinite_events, handle, indent=2)
                    print(
                        "WARNING: excluding non-finite replay trajectory(s) {}: {}".format(
                            ", ".join(failed_ids), error
                        ),
                        flush=True,
                    )
                    continue
                grad_norm = values["grad_norm"]
            elif args.training_mode == "pdes" and args.optimizer_mode == "stepwise":
                values = stepwise_physics_update(
                    model,
                    physics,
                    batch,
                    optimizer,
                    amp_enabled,
                    args.displacement_mode,
                    args.boundary_ansatz,
                    args.objective,
                    loading_mode,
                    args.inner_steps,
                    current_grad_clip,
                    args.equilibrium_weight,
                )
                grad_norm = values["grad_norm"]
            elif args.training_mode == "pdes":
                optimizer.zero_grad(set_to_none=True)
                values = rollout_physics(
                    model,
                    physics,
                    batch,
                    True,
                    amp_enabled,
                    args.displacement_mode,
                    args.boundary_ansatz,
                    args.objective,
                    loading_mode,
                    args.equilibrium_weight,
                )
                grad_norm = float(
                    torch.nn.utils.clip_grad_norm_(
                        model.parameters(),
                        current_grad_clip,
                    )
                )
                ensure_finite_tensor(
                    "gradient norm",
                    torch.as_tensor(grad_norm),
                    "batch {}".format(batch_index),
                )
                optimizer.step()
            train_objectives.append(values["objective"])
            train_potentials.append(values["potential"])
        if excluded_this_epoch:
            train_records = [
                record
                for record in train_records
                if record.trajectory_id not in excluded_this_epoch
            ]
        if not train_objectives:
            raise FloatingPointError(
                "No finite training batches remain in epoch {}.".format(epoch)
            )
        train_objective = float(np.mean(train_objectives))
        train_potential = float(np.mean(train_potentials))
        field_errors = evaluate_step_errors(
            model,
            physics,
            store,
            test_records,
            args.batch_size,
            device,
            args.evaluation_step,
            amp_enabled,
            args.displacement_mode,
            args.boundary_ansatz,
            loading_mode,
        )
        if args.target_displacement_error > 0.0:
            selection_metric = field_errors["step_displacement_rel_l2_mean"]
        elif args.training_mode == "pdes":
            selection_metric = field_errors["step_equilibrium_residual_mean"]
        else:
            selection_metric = train_objective
        row = {
            "epoch": epoch,
            "training_mode": args.training_mode,
            "data_rollout": args.data_rollout if args.training_mode == "data" else None,
            "data_loss_normalization": (
                args.data_loss_normalization if args.training_mode == "data" else None
            ),
            "focus_step": args.focus_step if args.focus_weight > 0.0 else None,
            "focus_weight": args.focus_weight,
            "train_objective": train_objective,
            "train_data_loss": train_objective if args.training_mode == "data" else None,
            "train_physics_loss": train_objective,
            "train_incremental_potential": train_potential,
            "selection_physics_loss": selection_metric,
            **field_errors,
            "grad_norm": grad_norm,
            "grad_clip": current_grad_clip,
            "lr": current_lr,
            "train_trajectory_count": len(train_records),
            "excluded_nonfinite_trajectory_count": len(
                {event["trajectory_id"] for event in nonfinite_events}
            ),
            "test_trajectory_count": len(test_records),
            "test_fraction": args.test_fraction,
        }
        history.append(row)
        checkpoint = {
            "model_state": model.state_dict(),
            "model_config": {
                "architecture": args.model,
                "source": (
                    "model/Fno_Mesh.py"
                    if args.model == "fno"
                    else "model/Transolver_Irregular_Mesh.py"
                ),
                "feature_dim": (
                    28 if args.model == "fno" else 27
                ) + (6 if args.geometry_features else 0),
                "hidden_dim": args.hidden_dim,
                "layers": args.layers,
                "heads": args.heads,
                "slice_num": args.slice_num,
                "modes1": args.modes1,
                "modes2": args.modes2,
                "mlp_ratio": args.mlp_ratio,
                "dropout": args.dropout,
                "zero_output": args.zero_output,
                "fourier_features": args.fourier_features,
                "history_feature_dim": 11 if args.disable_history_features else 0,
                "normalize_strain_features": args.normalize_strain_features,
                "time_fourier_features": args.time_fourier_features,
                "time_one_hot_steps": args.time_one_hot_steps,
                "pointwise_decoder": args.pointwise_decoder,
                "pointwise_time_steps": args.pointwise_time_steps,
                "separate_time_decoders": args.separate_time_decoders,
                "geometry_feature_dim": 6 if args.geometry_features else 0,
            },
            "epoch": epoch,
            "validation_physics_loss": None,
            "selection_physics_loss": selection_metric,
            "field_errors": field_errors,
            "material": material.__dict__,
            "length": args.length,
            "height": args.height,
            "nodes_per_element": int(physics.connectivity.shape[1]),
            "gauss_points_per_element": int(physics.gauss_b.shape[1]),
            "optimizer_state": optimizer.state_dict(),
            "training_labels_used": args.training_mode == "data",
            "training_mode": args.training_mode,
            "data_rollout": args.data_rollout if args.training_mode == "data" else None,
            "data_loss_normalization": (
                args.data_loss_normalization if args.training_mode == "data" else None
            ),
            "focus_step": args.focus_step if args.focus_weight > 0.0 else None,
            "focus_weight": args.focus_weight,
            "focus_only": args.focus_only,
            "physics_objective": args.objective,
            "equilibrium_weight": args.equilibrium_weight,
            "loading_mode": loading_mode,
            "displacement_mode": args.displacement_mode,
            "boundary_ansatz": args.boundary_ansatz,
            "optimizer_mode": args.optimizer_mode,
            "inner_steps": args.inner_steps,
            "lr_schedule": args.lr_schedule,
            "grad_clip": current_grad_clip,
            "evaluation_step": args.evaluation_step,
            "test_fraction": args.test_fraction,
            "split_seed": split_seed,
            "train_trajectory_ids": [
                record.trajectory_id for record in train_records
            ],
            "excluded_nonfinite_trajectory_ids": sorted(
                {event["trajectory_id"] for event in nonfinite_events}
            ),
            "test_trajectory_ids": [
                record.trajectory_id for record in test_records
            ],
        }
        torch.save(checkpoint, output_dir / "checkpoint_latest.pt")
        if args.checkpoint_every and epoch % args.checkpoint_every == 0:
            torch.save(
                checkpoint,
                output_dir / "checkpoint_epoch_{:04d}.pt".format(epoch),
            )
        if selection_metric < best_physics_loss:
            best_physics_loss = selection_metric
            torch.save(checkpoint, output_dir / "checkpoint_best.pt")
        with open(output_dir / "history.json", "w") as handle:
            json.dump(history, handle, indent=2)
        message = (
            "epoch {:04d}: train_objective={:.6e}, "
            "train_potential={:.6e}, step={}, disp={:.3e}+/-{:.3e}, "
            "peeq={:.3e}+/-{:.3e}, mises={:.3e}+/-{:.3e}, "
            "back_mises={:.3e}+/-{:.3e}, "
            "grad={:.3e}, clip={:.1f}, lr={:.3e}"
        ).format(
            epoch,
            train_objective,
            train_potential,
            field_errors["evaluation_step"],
            field_errors["step_displacement_rel_l2_mean"],
            field_errors["step_displacement_rel_l2_std"],
            field_errors["step_peeq_rel_l2_mean"],
            field_errors["step_peeq_rel_l2_std"],
            field_errors["step_von_mises_rel_l2_mean"],
            field_errors["step_von_mises_rel_l2_std"],
            field_errors["step_back_stress_mises_rel_l2_mean"],
            field_errors["step_back_stress_mises_rel_l2_std"],
            grad_norm,
            current_grad_clip,
            current_lr,
        )
        print(message, flush=True)
        if (
            args.target_displacement_error > 0.0
            and field_errors["step_displacement_rel_l2_mean"]
            < args.target_displacement_error
        ):
            print(
                "target reached: step {} displacement relative L2 {:.6e} < {:.6e}".format(
                    field_errors["evaluation_step"],
                    field_errors["step_displacement_rel_l2_mean"],
                    args.target_displacement_error,
                ),
                flush=True,
            )
            break
    print("Best physics loss: {:.6e}".format(best_physics_loss))


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train Transolver/FNO with PDE-driven or FEM-label data-driven loss."
    )
    parser.add_argument("--resolutions", type=int, default=30)
    parser.add_argument(
        "--data",
        default=None,
        help="Defaults to data/<resolutions>/displacement_loading_unloading_plasticity.h5.",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help=(
            "Defaults to runs/<model>/<resolution>/<training-mode>/<dataset-stem>."
        ),
    )
    parser.add_argument(
        "--resume",
        default=None,
    )
    parser.add_argument("--reset-optimizer", action="store_true")
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--checkpoint-every", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument(
        "--max-trajectories",
        type=int,
        default=0,
        help=(
            "Use only the first N trajectories before train/test splitting; "
            "zero uses the complete dataset. Useful for deterministic overfit tests."
        ),
    )
    parser.add_argument(
        "--test-fraction",
        type=float,
        default=0,
        help=(
            "Fraction of trajectories held out for FEM-label evaluation only. "
            "Use 0.2 for an 80/20 train/test split. Default keeps train=test."
        ),
    )
    parser.add_argument(
        "--split-seed",
        type=int,
        default=None,
        help="Random seed for train/test split. Defaults to --seed.",
    )
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--min-lr", type=float, default=3e-5)
    parser.add_argument(
        "--lr-schedule",
        choices=("full_path_staged", "cosine"),
        default="full_path_staged",
        help=(
            "full_path_staged uses the verified all-40-step schedule; cosine "
            "uses a single decay from --lr to --min-lr."
        ),
    )
    parser.add_argument("--lr-stage1-epochs", type=int, default=160)
    parser.add_argument("--lr-stage2-epochs", type=int, default=500)
    parser.add_argument("--lr-stage2", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--grad-clip", type=float, default=10.0)
    parser.add_argument(
        "--grad-clip-after-stage1",
        type=float,
        default=1.0,
        help=(
            "Gradient clipping used after --lr-stage1-epochs by the verified "
            "full-path staged schedule."
        ),
    )
    parser.add_argument("--model", choices=("fno", "transolver"), default="transolver")
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--slice-num", type=int, default=64)
    parser.add_argument("--modes1", type=int, default=32)
    parser.add_argument("--modes2", type=int, default=32)
    parser.add_argument("--mlp-ratio", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument(
        "--fourier-features",
        type=int,
        default=6,
        help=(
            "Number of dyadic sine/cosine coordinate bands appended to "
            "Transolver node features; zero preserves the original model."
        ),
    )
    geometry_group = parser.add_mutually_exclusive_group()
    geometry_group.add_argument(
        "--geometry-features",
        dest="geometry_features",
        action="store_true",
        help="Append parameter-free local and global hole-geometry descriptors.",
    )
    geometry_group.add_argument(
        "--no-geometry-features",
        dest="geometry_features",
        action="store_false",
    )
    parser.add_argument(
        "--disable-history-features",
        action="store_true",
        help=(
            "Zero previous displacement/plastic-state node features. This is "
            "useful for diagnosing pure spatial/load fitting capacity."
        ),
    )
    parser.add_argument(
        "--normalize-strain-features",
        action="store_true",
        help=(
            "Scale displacement-, load-, and plastic-strain-like node features "
            "by the material yield strain."
        ),
    )
    parser.add_argument(
        "--time-fourier-features",
        type=int,
        default=4,
        help=(
            "Number of dyadic Fourier bands for normalized load-step position; "
            "zero disables explicit time features."
        ),
    )
    parser.add_argument(
        "--time-one-hot-steps",
        type=int,
        default=40,
        help=(
            "Append a one-hot normalized load-step identifier with this many "
            "steps; zero disables it."
        ),
    )
    pointwise_group = parser.add_mutually_exclusive_group()
    pointwise_group.add_argument(
        "--pointwise-decoder",
        dest="pointwise_decoder",
        action="store_true",
        help="Add a local pointwise MLP residual decoder to Transolver.",
    )
    pointwise_group.add_argument(
        "--no-pointwise-decoder",
        dest="pointwise_decoder",
        action="store_false",
    )
    parser.add_argument(
        "--pointwise-time-steps",
        type=int,
        default=40,
        help="Append a step one-hot only to the local pointwise decoder.",
    )
    time_decoder_group = parser.add_mutually_exclusive_group()
    time_decoder_group.add_argument(
        "--separate-time-decoders",
        dest="separate_time_decoders",
        action="store_true",
        help=(
            "Use one output head per load step after a shared pointwise spatial "
            "trunk. Heads are shared by every geometry and trajectory."
        ),
    )
    time_decoder_group.add_argument(
        "--shared-time-decoder",
        dest="separate_time_decoders",
        action="store_false",
    )
    parser.add_argument(
        "--freeze-transolver-backbone",
        action="store_true",
        help="Freeze the canonical Transolver and train only added modules.",
    )
    parser.add_argument(
        "--displacement-mode",
        choices=("total", "incremental"),
        default="total",
    )
    parser.add_argument(
        "--loading-mode",
        choices=("auto", "force", "displacement"),
        default="auto",
        help="Defaults to the loading mode stored in the dataset.",
    )
    parser.add_argument(
        "--boundary-ansatz",
        choices=("direct", "distance", "tapered"),
        default="distance",
    )
    parser.add_argument(
        "--objective",
        choices=("normalized_potential", "potential", "equilibrium", "hybrid"),
        default="normalized_potential",
    )
    parser.add_argument(
        "--equilibrium-weight",
        type=float,
        default=0.01,
        help="Weight of normalized free-DOF residual in the hybrid PDE objective.",
    )
    parser.add_argument(
        "--training-mode",
        choices=("pdes", "data"),
        default="pdes",
        help=(
            "pde uses the incremental plastic potential objective; data uses FEM "
            "displacement labels."
        ),
    )
    parser.add_argument(
        "--data-rollout",
        choices=("free", "teacher_forcing"),
        default="free",
        help=(
            "Only used with --training-mode data. free matches evaluation rollout; "
            "teacher_forcing uses FEM previous-step states for one-step supervision."
        ),
    )
    parser.add_argument(
        "--data-loss-normalization",
        choices=("trajectory", "step", "mse"),
        default="step",
        help=(
            "trajectory uses one scale for the full path; step reproduces the old "
            "per-step relative loss; mse uses unnormalized mean squared error."
        ),
    )
    parser.add_argument(
        "--focus-step",
        type=int,
        default=20,
        help="Time step receiving optional extra relative-displacement supervision.",
    )
    parser.add_argument(
        "--focus-weight",
        type=float,
        default=0.0,
        help="Extra relative-loss weight at --focus-step; zero disables it.",
    )
    parser.add_argument(
        "--focus-only",
        action="store_true",
        help=(
            "With teacher-forced stepwise data training, update only the "
            "selected --focus-step. Intended for single-field capacity tests."
        ),
    )
    parser.add_argument(
        "--optimizer-mode",
        choices=("trajectory", "stepwise", "replay", "global_stepwise"),
        default="replay",
        help=(
            "trajectory performs one full-path update per epoch; stepwise "
            "converges each load step in order; replay caches a rollout and "
            "then performs inner_steps updates for every cached step; "
            "global_stepwise converges one physical step over the complete "
            "training set before advancing to the next step."
        ),
    )
    parser.add_argument("--inner-steps", type=int, default=10)
    parser.add_argument(
        "--step-target-error",
        type=float,
        default=0.01,
        help=(
            "For global_stepwise data training, advance early when the current "
            "step mean displacement relative L2 falls below this value; zero "
            "always uses all inner steps."
        ),
    )
    nonfinite_group = parser.add_mutually_exclusive_group()
    nonfinite_group.add_argument(
        "--skip-nonfinite-trajectories",
        dest="skip_nonfinite_trajectories",
        action="store_true",
        help=(
            "In PDE replay mode, record and remove a batch whose loss or gradient "
            "becomes NaN/Inf instead of terminating training. With batch size 1, "
            "this removes exactly the failing trajectory."
        ),
    )
    nonfinite_group.add_argument(
        "--fail-on-nonfinite",
        dest="skip_nonfinite_trajectories",
        action="store_false",
        help="Terminate immediately on a non-finite replay loss or gradient.",
    )
    parser.add_argument(
        "--evaluation-step",
        type=int,
        default=20,
        help="FEM-label evaluation step used for relative-error mean/std logging.",
    )
    parser.add_argument(
        "--target-displacement-error",
        type=float,
        default=0.001,
        help=(
            "Stop once the evaluated model-prediction displacement relative L2 "
            "is below this value; zero disables early stopping."
        ),
    )
    zero_output_group = parser.add_mutually_exclusive_group()
    zero_output_group.add_argument(
        "--zero-output",
        dest="zero_output",
        action="store_true",
        help="Initialize the final model layer to zero.",
    )
    zero_output_group.add_argument(
        "--no-zero-output",
        dest="zero_output",
        action="store_false",
    )
    parser.set_defaults(
        zero_output=True,
        normalize_strain_features=True,
        freeze_transolver_backbone=False,
        pointwise_decoder=True,
        separate_time_decoders=True,
        geometry_features=True,
        skip_nonfinite_trajectories=True,
    )
    parser.add_argument("--max-train-batches", type=int, default=0)
    parser.add_argument("--length", type=float, default=4.0)
    parser.add_argument("--height", type=float, default=4.0)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--no-amp", default=True, action="store_true")
    args = parser.parse_args()
    if args.data is None:
        args.data = str(
            Path("data")
            / str(args.resolutions)
            / "displacement_cycling_plasticity.h5"
        )
    if args.output_dir is None:
        run_root = {
            "fno": Path("runs") / "fno_pino_material_nodes" / str(args.resolutions),
            "transolver": Path("runs")
            / "transolver_pino_material_nodes"
            / str(args.resolutions),
        }[args.model]
        data_stem = Path(args.data).stem
        args.output_dir = str(Path(run_root) / args.training_mode / data_stem)
    return args


if __name__ == "__main__":
    train(parse_args())
