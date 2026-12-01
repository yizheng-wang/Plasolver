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
        make_node_features,
    )
else:
    from data import TrajectoryStore, shuffled_batches
    from mechanics import Material, voigt_inner_np
    from model import FNO, Transolver
    from physics import (
        IncrementalPlasticity,
        PlasticState,
        make_node_features,
    )


def build_model(args):
    if args.model == "fno":
        raise ValueError("The 3D workflow currently supports the Plasolver/Transolver model only.")
    return Transolver(
        feature_dim=32,
        space_dim=3,
        output_dim=3,
        hidden_dim=args.hidden_dim,
        layers=args.layers,
        heads=args.heads,
        slice_num=args.slice_num,
        mlp_ratio=args.mlp_ratio,
        dropout=args.dropout,
        zero_output=args.zero_output,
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
                load = torch.stack((target_load, target_load, target_load), dim=-1)
            else:
                load = target_load
            load_scale = torch.linalg.norm(load, dim=-1) / (
                physics.material.young * physics.length * physics.height
            )
            scale = load_scale + physics.material.yield_stress / physics.material.young
        else:
            if target_load.ndim == 1:
                right = target_load / physics.length
                top = target_load / physics.height
                front = target_load / physics.depth
            else:
                right = target_load[..., 0] / physics.length
                top = target_load[..., 1] / physics.height
                front = target_load[..., 2] / physics.depth
            scale = torch.sqrt(right.square() + top.square() + front.square())
            scale = scale + physics.material.yield_stress / physics.material.young
        sample_loss = total_potential / scale.square().clamp_min(1e-12)
    else:
        raise ValueError("Unknown physics objective: " + str(objective))
    return sample_loss.mean()


def data_objective(displacement, fem_displacement, node_mask, scale):
    # Normalize by the trajectory-level displacement scale so steps with a
    # nearly zero target field (e.g. after unloading) do not dominate.
    mask = node_mask[..., None]
    difference = (
        ((displacement - fem_displacement) * mask).square().sum(dim=(1, 2)).sqrt()
    )
    return (difference / scale.clamp_min(1e-12)).mean()


def fem_label_batch(store, records, device, include_state=False):
    keys = ["displacement"]
    if include_state:
        keys += ["plastic_strain", "peeq", "back_stress"]
    stacked = {key: [] for key in keys}
    for record in records:
        fields = store.fem_fields(record)
        for key in keys:
            stacked[key].append(fields[key])
    labels = {
        key: torch.as_tensor(
            np.stack(values), dtype=torch.float64, device=device
        )
        for key, values in stacked.items()
    }
    displacement = labels["displacement"]
    labels["displacement_scale"] = (
        displacement.square()
        .sum(dim=(2, 3))
        .sqrt()
        .amax(dim=1)
    )
    return labels


def fem_teacher_inputs(fem_labels, step, noise=0.0):
    displacement = fem_labels["displacement"][:, step]
    if noise > 0.0:
        # Per-node RMS of the trajectory peak field; jitter makes the model
        # robust to its own rollout errors at evaluation time.
        node_rms = fem_labels["displacement_scale"] / float(
            np.sqrt(displacement.shape[1] * displacement.shape[2])
        )
        displacement = displacement + (
            noise * node_rms[:, None, None] * torch.randn_like(displacement)
        )
    state = PlasticState(
        fem_labels["plastic_strain"][:, step],
        fem_labels["peeq"][:, step],
        fem_labels["back_stress"][:, step],
    )
    return displacement, state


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
        / torch.tensor(
            [physics.length, physics.height, physics.depth],
            dtype=torch.float32,
            device=physics.coordinates.device,
        )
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
):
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
    ).to(torch.float32)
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
    training_mode="physics",
    fem_labels=None,
    teacher_forcing=False,
    teacher_noise=0.0,
):
    schedule = batch["schedule"]
    batch_size = schedule.shape[0]
    schedule_length = schedule.shape[1]
    displacement = torch.zeros(
        batch_size,
        len(physics.coordinates),
        3,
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
            if teacher_forcing:
                displacement, state = fem_teacher_inputs(
                    fem_labels,
                    step,
                    teacher_noise if training else 0.0,
                )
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
            sample_potential, state_new, _ = physics.step(
                displacement_new,
                state,
                batch["element_mask"],
            )
            if training_mode == "data":
                loss = data_objective(
                    displacement_new,
                    fem_labels["displacement"][:, step + 1],
                    batch["node_mask"],
                    fem_labels["displacement_scale"],
                )
            else:
                external_work = torch.zeros_like(sample_potential)
                if loading_mode == "force":
                    external_work = physics.external_work(
                        displacement_new,
                        schedule[:, step + 1],
                        batch["node_mask"],
                        batch["element_mask"],
                    )
                loss = physics_objective(
                    sample_potential,
                    external_work,
                    schedule[:, step + 1],
                    physics,
                    objective,
                    loading_mode,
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
    training_mode="physics",
    fem_labels=None,
    teacher_forcing=False,
    teacher_noise=0.0,
):
    schedule = batch["schedule"]
    batch_size = schedule.shape[0]
    schedule_length = schedule.shape[1]
    displacement = torch.zeros(
        batch_size,
        len(physics.coordinates),
        3,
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
        sample_potential, state_new, _ = physics.step(
            displacement_new,
            state,
            batch["element_mask"],
        )
        if training_mode == "data":
            loss = data_objective(
                displacement_new,
                fem_labels["displacement"][:, step + 1],
                batch["node_mask"],
                fem_labels["displacement_scale"],
            )
        else:
            external_work = torch.zeros_like(sample_potential)
            if loading_mode == "force":
                external_work = physics.external_work(
                    displacement_new,
                    schedule[:, step + 1],
                    batch["node_mask"],
                    batch["element_mask"],
                )
            loss = physics_objective(
                sample_potential,
                external_work,
                schedule[:, step + 1],
                physics,
                objective,
                loading_mode,
            )
        ensure_finite_tensor(
            "loss",
            loss,
            "stepwise step {}".format(step),
        )
        return displacement_new, state_new, sample_potential, loss

    model.train()
    for step in range(schedule_length - 1):
        if teacher_forcing:
            displacement, state = fem_teacher_inputs(
                fem_labels,
                step,
                teacher_noise,
            )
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
        potentials.append(
            float(
                sample_potential.mean()
            )
        )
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
        3,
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
    back_stress_errors = []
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
            back_stress_errors.append(
                relative_l2(
                    von_mises(prediction["back_stress"][row]),
                    von_mises(fem["back_stress"][evaluation_step]),
                    gp_mask,
                )
            )
    displacement_mean, displacement_std = summarize_errors(displacement_errors)
    peeq_mean, peeq_std = summarize_errors(peeq_errors)
    von_mises_mean, von_mises_std = summarize_errors(von_mises_errors)
    back_stress_mean, back_stress_std = summarize_errors(back_stress_errors)
    return {
        "evaluation_step": int(evaluation_step),
        "step_displacement_rel_l2_mean": displacement_mean,
        "step_displacement_rel_l2_std": displacement_std,
        "step_peeq_rel_l2_mean": peeq_mean,
        "step_peeq_rel_l2_std": peeq_std,
        "step_von_mises_rel_l2_mean": von_mises_mean,
        "step_von_mises_rel_l2_std": von_mises_std,
        "step_back_stress_mises_rel_l2_mean": back_stress_mean,
        "step_back_stress_mises_rel_l2_std": back_stress_std,
    }


def unavailable_field_errors(evaluation_step):
    """Metric placeholders for a deliberately label-free physics dataset."""
    return {
        "evaluation_step": int(evaluation_step),
        "step_displacement_rel_l2_mean": float("nan"),
        "step_displacement_rel_l2_std": float("nan"),
        "step_peeq_rel_l2_mean": float("nan"),
        "step_peeq_rel_l2_std": float("nan"),
        "step_von_mises_rel_l2_mean": float("nan"),
        "step_von_mises_rel_l2_std": float("nan"),
        "step_back_stress_mises_rel_l2_mean": float("nan"),
        "step_back_stress_mises_rel_l2_std": float("nan"),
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
    if args.teacher_forcing and args.training_mode != "data":
        raise ValueError("--teacher-forcing requires --training-mode data.")
    if args.evaluation_step < 1:
        raise ValueError("--evaluation-step must be at least 1.")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(
        "cpu" if args.cpu or not torch.cuda.is_available() else "cuda"
    )
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    store = TrajectoryStore(args.data)
    if args.training_mode == "data" and not store.has_fem_labels:
        raise ValueError(
            "This dataset contains no FEM labels. Use --training-mode physics."
        )
    loading_mode = args.loading_mode
    if loading_mode == "auto":
        loading_mode = getattr(store, "loading_mode", "displacement")
    records = store.records
    if not records:
        raise ValueError("Dataset must contain at least one trajectory.")
    split_seed = args.seed if args.split_seed is None else args.split_seed
    train_records, test_records = split_train_test_records(
        records,
        args.test_fraction,
        split_seed,
    )
    if not store.has_fem_labels:
        # There is no supervised validation target to hold out; use every
        # geometry/load path to minimize the physical objective.
        train_records = list(records)
        test_records = []
    material = Material(**{key: float(value) for key, value in store.material.items()})
    physics = IncrementalPlasticity(
        store.mesh, material, args.length, args.height, args.depth
    ).to(device)
    model = build_model(args).to(device)
    resume_checkpoint = None
    start_epoch = 1
    history = []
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
        checkpoint_loss = resume_checkpoint.get(
            "selection_physics_loss",
            resume_checkpoint.get("validation_physics_loss"),
        )
        if checkpoint_loss is not None:
            best_physics_loss = float(checkpoint_loss)
        history_path = output_dir / "history.json"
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
        print(
            "resuming {} from epoch {}".format(args.resume, start_epoch),
            flush=True,
        )
    if start_epoch > args.epochs:
        raise ValueError(
            "Resume checkpoint is already at or beyond the requested epochs."
        )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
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

    print(
        "training {}/{} {} trajectories on {} with {}/{}, mode={}, "
        "optimizer={}x{}; evaluating {} trajectories".format(
            len(train_records),
            len(records),
            loading_mode,
            device,
            args.displacement_mode,
            args.boundary_ansatz,
            args.training_mode
            + ("+teacher_forcing" if args.teacher_forcing else ""),
            args.optimizer_mode,
            args.inner_steps,
            len(test_records) if store.has_fem_labels else 0,
        ),
        flush=True,
    )
    for epoch in range(start_epoch, args.epochs + 1):
        current_lr = learning_rate_at_epoch(
            args.lr,
            args.min_lr,
            epoch,
            args.epochs,
        )
        for parameter_group in optimizer.param_groups:
            parameter_group["lr"] = current_lr
        model.train()
        train_objectives = []
        train_potentials = []
        for batch_index, records_batch in enumerate(
            shuffled_batches(train_records, args.batch_size, rng),
            start=1,
        ):
            if args.max_train_batches and batch_index > args.max_train_batches:
                break
            batch = store.physics_batch(records_batch, device)
            fem_labels = None
            if args.training_mode == "data":
                fem_labels = fem_label_batch(
                    store,
                    records_batch,
                    device,
                    include_state=args.teacher_forcing,
                )
            if args.optimizer_mode == "stepwise":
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
                    args.grad_clip,
                    args.training_mode,
                    fem_labels,
                    args.teacher_forcing,
                    args.teacher_noise,
                )
                grad_norm = values["grad_norm"]
            else:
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
                    args.training_mode,
                    fem_labels,
                    args.teacher_forcing,
                    args.teacher_noise,
                )
                grad_norm = float(
                    torch.nn.utils.clip_grad_norm_(
                        model.parameters(),
                        args.grad_clip,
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
        train_objective = float(np.mean(train_objectives))
        train_potential = float(np.mean(train_potentials))
        if store.has_fem_labels:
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
        else:
            field_errors = unavailable_field_errors(args.evaluation_step)
        if args.training_mode == "data":
            # Teacher-forced training loss does not reflect rollout quality,
            # so select checkpoints by the rollout displacement error instead.
            selection_metric = field_errors["step_displacement_rel_l2_mean"]
        else:
            selection_metric = train_objective
        row = {
            "epoch": epoch,
            "train_physics_loss": train_objective,
            "train_incremental_potential": train_potential,
            "selection_physics_loss": selection_metric,
            **field_errors,
            "grad_norm": grad_norm,
            "lr": current_lr,
            "train_trajectory_count": len(train_records),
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
                "feature_dim": 32,
                "space_dim": 3,
                "output_dim": 3,
                "hidden_dim": args.hidden_dim,
                "layers": args.layers,
                "heads": args.heads,
                "slice_num": args.slice_num,
                "modes1": args.modes1,
                "modes2": args.modes2,
                "mlp_ratio": args.mlp_ratio,
                "dropout": args.dropout,
                "zero_output": args.zero_output,
            },
            "epoch": epoch,
            "validation_physics_loss": None,
            "selection_physics_loss": selection_metric,
            "field_errors": field_errors,
            "material": material.__dict__,
            "length": args.length,
            "height": args.height,
            "depth": args.depth,
            "nodes_per_element": int(physics.connectivity.shape[1]),
            "gauss_points_per_element": int(physics.gauss_b.shape[1]),
            "optimizer_state": optimizer.state_dict(),
            "training_mode": args.training_mode,
            "teacher_forcing": args.teacher_forcing,
            "teacher_noise": args.teacher_noise,
            "training_labels_used": args.training_mode == "data",
            "physics_objective": args.objective,
            "loading_mode": loading_mode,
            "displacement_mode": args.displacement_mode,
            "boundary_ansatz": args.boundary_ansatz,
            "optimizer_mode": args.optimizer_mode,
            "inner_steps": args.inner_steps,
            "evaluation_step": args.evaluation_step,
            "test_fraction": args.test_fraction,
            "split_seed": split_seed,
            "train_trajectory_ids": [
                record.trajectory_id for record in train_records
            ],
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
        if store.has_fem_labels:
            message = (
                "epoch {:04d}: train_objective={:.6e}, "
                "train_potential={:.6e}, step={}, disp={:.3e}+/-{:.3e}, "
                "peeq={:.3e}+/-{:.3e}, mises={:.3e}+/-{:.3e}, "
                "back={:.3e}+/-{:.3e}, grad={:.3e}, lr={:.3e}"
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
                current_lr,
            )
        else:
            message = (
                "epoch {:04d}: physics_objective={:.6e}, "
                "incremental_potential={:.6e}, grad={:.3e}, lr={:.3e}"
            ).format(
                epoch,
                train_objective,
                train_potential,
                grad_norm,
                current_lr,
            )
        print(message, flush=True)
    print("Best physics loss: {:.6e}".format(best_physics_loss))


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train Transolver using only the incremental plastic potential."
    )
    parser.add_argument(
        "--resolutions",
        type=int,
        default=50,
        help="3D background-grid resolution used in the default dataset path.",
    )
    parser.add_argument(
        "--data",
        default=None,
        help="Defaults to data/50/physics_cycling_inputs.h5.",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Defaults to a model-specific directory under runs/.",
    )
    parser.add_argument("--resume", default="")
    parser.add_argument("--reset-optimizer", action="store_true")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--checkpoint-every", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument(
        "--test-fraction",
        type=float,
        default=0.10,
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
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--min-lr", type=float, default=1e-6)
    parser.add_argument("--weight-decay", type=float, default=1e-6)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument(
        "--model",
        choices=("transolver",),
        default="transolver",
        help="3D Plasolver uses the irregular-mesh Transolver backbone.",
    )
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--layers", type=int, default=6)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--slice-num", type=int, default=64)
    parser.add_argument("--modes1", type=int, default=16)
    parser.add_argument("--modes2", type=int, default=16)
    parser.add_argument("--mlp-ratio", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.0)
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
        choices=("normalized_potential", "potential"),
        default="normalized_potential",
    )
    parser.add_argument(
        "--training-mode",
        choices=("physics", "data"),
        default="physics",
        help=(
            "physics trains on the incremental plastic potential only; "
            "data supervises displacements with FEM labels."
        ),
    )
    parser.add_argument(
        "--teacher-forcing",
        type=lambda value: str(value).lower() in ("1", "true", "yes", "on"),
        nargs="?",
        const=True,
        default=False,
        help=(
            "Data mode only: feed the FEM displacement and plastic state of "
            "the previous step as model inputs instead of the model's own "
            "rollout, decoupling the load steps during training."
        ),
    )
    parser.add_argument(
        "--teacher-noise",
        type=float,
        default=0.02,
        help=(
            "Relative Gaussian jitter added to the teacher-forced input "
            "displacement so rollout errors stay in-distribution. "
            "0 disables the jitter."
        ),
    )
    parser.add_argument(
        "--optimizer-mode",
        choices=("trajectory", "stepwise"),
        default="trajectory",
    )
    parser.add_argument("--inner-steps", type=int, default=1)
    parser.add_argument(
        "--evaluation-step",
        type=int,
        default=20,
        help="FEM-label evaluation step used for relative-error mean/std logging.",
    )
    parser.set_defaults(zero_output=False)
    parser.add_argument(
        "--no-zero-output",
        dest="zero_output",
        action="store_false",
    )
    parser.add_argument("--max-train-batches", type=int, default=0)
    parser.add_argument("--length", type=float, default=4.0)
    parser.add_argument("--height", type=float, default=4.0)
    parser.add_argument("--depth", type=float, default=4.0)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--no-amp", default=True, action="store_true")
    args = parser.parse_args()
    if args.data is None:
        args.data = str(
            Path("data")
            / str(args.resolutions)
            / "physics_cycling_inputs.h5"
        )
    if args.output_dir is None:
        mode_tag = "pino" if args.training_mode == "physics" else "data"
        if args.teacher_forcing:
            mode_tag += "_tf"
        run_root = (
            Path("runs")
            / "{}_{}_material_nodes".format(args.model, mode_tag)
            / str(args.resolutions)
        )
        data_stem = Path(args.data).stem
        args.output_dir = str(Path(run_root) / data_stem)
    return args


if __name__ == "__main__":
    train(parse_args())
