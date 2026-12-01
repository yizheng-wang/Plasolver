import argparse
import os

import numpy as np
import torch

from DEM_Lib import DeepMixedMethod, S_Net, setup_domain


YM = 1000.0
PR = 0.3
sig_y0 = 50.0
HARDENING_MODULUS = 500.0
ISOTROPIC_HARDENING_MODULUS = 500.0
KINEMATIC_HARDENING_MODULUS = 500.0
HARDENING_MODEL = "linear"
SATURATION_STRESS = 500.0
SATURATION_RATE = 1.0


def flow_stress(eps_p_eff):
    if HARDENING_MODEL == "nonlinear":
        return sig_y0 + SATURATION_STRESS * (1.0 - torch.exp(-SATURATION_RATE * eps_p_eff))
    return sig_y0 + ISOTROPIC_HARDENING_MODULUS * eps_p_eff


def isotropic_hardening_modulus(eps_p_eff):
    if HARDENING_MODEL == "nonlinear":
        return SATURATION_STRESS * SATURATION_RATE * torch.exp(-SATURATION_RATE * eps_p_eff)
    return ISOTROPIC_HARDENING_MODULUS + 0.0 * eps_p_eff


def isotropic_hardening_energy(eps_p_eff):
    if HARDENING_MODEL == "nonlinear":
        if SATURATION_RATE <= 0.0:
            raise ValueError("--saturation-rate must be positive for nonlinear hardening.")
        return SATURATION_STRESS * (
            eps_p_eff - (1.0 - torch.exp(-SATURATION_RATE * eps_p_eff)) / SATURATION_RATE
        )
    return 0.5 * ISOTROPIC_HARDENING_MODULUS * eps_p_eff * eps_p_eff


def kinematic_hardening_modulus(eps_p_eff):
    return KINEMATIC_HARDENING_MODULUS + 0.0 * eps_p_eff


def default_plate_schedule():
    points = [0.0]
    segments = [(0.0, 1.0), (1.0, -1.0), (-1.0, 1.0), (1.0, 0.0)]
    for start, end in segments:
        points.extend(np.linspace(start, end, 11)[1:].tolist())
    return points


def load_disp_schedule(args):
    if args.disp_schedule_file is not None:
        schedule = np.load(args.disp_schedule_file)
        schedule = np.asarray(schedule, dtype=float)
        if schedule.ndim == 1:
            return schedule.tolist()
        if schedule.ndim == 2 and schedule.shape[1] == 2:
            return schedule
        raise ValueError(
            "--disp-schedule-file must contain shape (n,) or (n, 2); got {}".format(
                schedule.shape
            )
        )
    if args.disp_schedule is None:
        return default_plate_schedule()
    values = np.asarray(args.disp_schedule, dtype=float)
    if args.biaxial:
        if values.size % 2 != 0:
            raise ValueError("--disp-schedule with --biaxial expects an even number of values (ux uy pairs).")
        return values.reshape(-1, 2)
    return values.tolist()


def parse_args():
    parser = argparse.ArgumentParser(description="Pure 2D DEM solver for the J2 plate-with-hole example.")
    parser.add_argument("--base", default="./Example2", help="Input/output directory containing Hole.inp.")
    parser.add_argument("--disp-schedule", type=float, nargs="+", default=None)
    parser.add_argument(
        "--disp-schedule-file",
        default=None,
        help="Optional .npy schedule with shape (n,) or biaxial (n, 2).",
    )
    parser.add_argument(
        "--biaxial",
        action="store_true",
        help="Interpret --disp-schedule as flat ux,uy pairs and use biaxial DEM BCs.",
    )
    parser.add_argument("--hardening", choices=["isotropic", "kinematic", "mixed"], default="mixed")
    parser.add_argument("--young", type=float, default=1000.0)
    parser.add_argument("--poisson", type=float, default=0.3)
    parser.add_argument("--yield-stress", type=float, default=50.0)
    parser.add_argument("--hardening-modulus", type=float, default=500.0)
    parser.add_argument("--isotropic-hardening-modulus", type=float, default=None)
    parser.add_argument("--kinematic-hardening-modulus", type=float, default=None)
    parser.add_argument("--hardening-model", choices=["linear", "nonlinear"], default="linear")
    parser.add_argument("--saturation-stress", type=float, default=500.0)
    parser.add_argument("--saturation-rate", type=float, default=1.0)
    parser.add_argument("--lr", type=float, default=0.5)
    parser.add_argument("--neurons", type=int, default=40)
    parser.add_argument("--act-fn", choices=["tanh", "relu", "rrelu", "sigmoid"], default="tanh")
    parser.add_argument("--lbfgs-iterations", type=int, default=20)
    parser.add_argument(
        "--lbfgs-max-iter",
        type=int,
        default=200,
        help="Maximum internal iterations in each torch.optim.LBFGS.step call.",
    )
    parser.add_argument("--newton-iterations", type=int, default=1)
    parser.add_argument("--rel-tol", type=float, default=1e-6)
    parser.add_argument("--no-reference", action="store_true")
    parser.add_argument("--resume", action="store_true", help="Load the latest DEM checkpoint and continue unfinished steps.")
    parser.add_argument("--force-rerun", action="store_true", help="Ignore existing checkpoints and retrain from step 1.")
    parser.add_argument("--detect-anomaly", action="store_true", help="Enable slow autograd anomaly checks for debugging.")
    parser.add_argument(
        "--timing-only",
        action="store_true",
        help="Keep solver/timing calculations but skip per-step result and checkpoint files.",
    )
    return parser.parse_args()


def main():
    global YM, PR, sig_y0, HARDENING_MODULUS
    global ISOTROPIC_HARDENING_MODULUS, KINEMATIC_HARDENING_MODULUS
    global HARDENING_MODEL, SATURATION_STRESS, SATURATION_RATE
    args = parse_args()
    torch.autograd.set_detect_anomaly(args.detect_anomaly)
    args.disp_schedule = load_disp_schedule(args)
    YM = args.young
    PR = args.poisson
    sig_y0 = args.yield_stress
    HARDENING_MODULUS = args.hardening_modulus
    SATURATION_RATE = args.saturation_rate
    base_iso = HARDENING_MODULUS if args.isotropic_hardening_modulus is None else args.isotropic_hardening_modulus
    base_kin = HARDENING_MODULUS if args.kinematic_hardening_modulus is None else args.kinematic_hardening_modulus
    ISOTROPIC_HARDENING_MODULUS = base_iso if args.hardening in ("isotropic", "mixed") else 0.0
    KINEMATIC_HARDENING_MODULUS = base_kin if args.hardening in ("kinematic", "mixed") else 0.0
    HARDENING_MODEL = args.hardening_model
    SATURATION_STRESS = args.saturation_stress if args.hardening in ("isotropic", "mixed") else 0.0

    base = args.base
    if not base.endswith(os.sep):
        base += os.sep
    os.makedirs(base, exist_ok=True)

    isotropic = args.hardening in ("isotropic", "mixed")
    kinematic = args.hardening in ("kinematic", "mixed")
    n_steps = len(args.disp_schedule) - 1
    rel_tol = np.ones(n_steps) * args.rel_tol

    settings = [
        isotropic,
        kinematic,
        flow_stress,
        isotropic_hardening_modulus,
        isotropic_hardening_energy,
        kinematic_hardening_modulus,
        args.disp_schedule,
        rel_tol,
        n_steps,
        args.lbfgs_iterations,
        args.lbfgs_max_iter,
        args.newton_iterations,
        2,
        YM,
        PR,
        sig_y0,
        base,
        True,
        HARDENING_MODEL,
    ]

    domain = setup_domain(os.path.join(base, "Hole"), [4.0, 4.0])
    print("Number of nodes is ", domain["nN"])
    print("Number of elements is ", domain["nE"])
    print("LR: " + str(args.lr) + ", H: " + str(args.neurons) + ", act fn: " + args.act_fn)
    if args.force_rerun or not args.resume:
        with open(os.path.join(base, "DiffLog"), "w"):
            pass

    snet = S_Net(2, args.neurons, 2, args.act_fn)
    dem = DeepMixedMethod([snet, args.lr, domain, settings])
    ref_file = None if args.no_reference else "Hole"
    all_diff = dem.train_model(
        args.disp_schedule,
        ref_file,
        resume=args.resume,
        force_rerun=args.force_rerun,
        timing_only=args.timing_only,
    )
    if not args.timing_only:
        np.save(os.path.join(base, "AllDiff.npy"), all_diff)


if __name__ == "__main__":
    main()
