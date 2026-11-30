import os
import argparse

from synthetic_data_2d import (
    generate_experimental_signals,
    make_true_templates,
    noise_std_for_target_snr,
    project_image,
)

from optimization_2d import fit_templates
from utils import save_run


def parse_args():
    p = argparse.ArgumentParser(
        description="2D template prototype learning from 1D projections"
    )

    # ============================================================
    # Dataset arguments
    # ============================================================
    p.add_argument("--num_samples", type=int, default=200)

    p.add_argument(
        "--true_probs",
        type=float,
        nargs="+",
        default=[0.7, 0.3],
        help="Mixture probabilities for the true templates.",
    )

    p.add_argument("--D", type=int, default=64)

    p.add_argument(
        "--target_snr",
        type=float,
        default=1.0,
        help="Target linear SNR. Use negative value for no added noise.",
    )

    p.add_argument(
        "--fixed_angles",
        action="store_true",
        help="Use deterministic evenly-spaced angles in [0, pi].",
    )

    # ============================================================
    # Optimization arguments
    # ============================================================
    p.add_argument("--K", type=int, default=1)
    p.add_argument("--steps", type=int, default=600)
    p.add_argument("--lr", type=float, default=1e-2)

    p.add_argument(
        "--init_true_templates",
        action="store_true",
        help="Initialize learned 2D templates from true templates.",
    )

    p.add_argument(
        "--sigma",
        type=float,
        default=1.0,
        help="CE kernel width.",
    )

    p.add_argument(
        "--sim_noise_std",
        type=float,
        default=None,
        help=(
            "If provided, use this simulated render noise for all methods. "
            "If omitted, ED defaults to data noise_std and others default to 0.0."
        ),
    )

    p.add_argument("--reg_l2", type=float, default=0.0)

    p.add_argument(
        "--methods",
        type=str,
        nargs="+",
        default=["mse"],
        choices=["mse", "ce", "ed", "mmd"],
    )

    p.add_argument("--mmd_gamma", type=float, default=None)

    # ============================================================
    # Misc arguments
    # ============================================================
    p.add_argument("--outdir", type=str, default="results2d/exp_001")
    p.add_argument("--device", type=str, default="cpu")

    return p.parse_args()


def default_sim_noise_for_method(method, data_noise_std, override):
    """
    Recommended defaults:

    ed:
        noisy experimental signals vs noisy simulated signals

    ce:
        noisy experimental signals vs clean simulated signals

    mse:
        noisy experimental signals vs clean simulated signals

    mmd:
        clean simulated signals unless overridden
    """
    if override is not None:
        return override

    if method == "ed":
        return data_noise_std

    return 0.0


def main():
    args = parse_args()
    device = args.device

    # ============================================================
    # Create true 2D templates
    # ============================================================
    true_templates = make_true_templates(D=args.D, device=device)

    true_signals_1d = []
    for template in true_templates:
        true_signals_1d.append(project_image(template))

    import torch
    true_signals_1d = torch.stack(true_signals_1d, dim=0)

    # Check probability length
    if len(args.true_probs) != true_templates.shape[0]:
        raise ValueError(
            f"--true_probs has length {len(args.true_probs)} but "
            f"make_true_templates made {true_templates.shape[0]} templates."
        )

    # ============================================================
    # Compute noise level
    # ============================================================
    if args.target_snr < 0:
        noise_std = 0.0
    else:
        noise_std = noise_std_for_target_snr(
            true_signals=true_signals_1d,
            target_snr=args.target_snr,
        )

    print(f"Target SNR linear: {args.target_snr}")
    print(f"Computed data noise_std: {noise_std:.4e}")

    # ============================================================
    # Generate clean experimental signals
    # ============================================================
    exp_signals, true_ids, true_signals_1d, true_templates, angles = (
        generate_experimental_signals(
            num_samples=args.num_samples,
            probs=tuple(args.true_probs),
            noise_std=0.0,
            D=args.D,
            device=device,
            use_fixed_angles=args.fixed_angles,
        )
    )

    # ============================================================
    # Generate noisy experimental signals using same choices and angles
    # ============================================================
    exp_signals_noisy, _, _, _, _ = generate_experimental_signals(
        num_samples=args.num_samples,
        probs=tuple(args.true_probs),
        noise_std=noise_std,
        D=args.D,
        device=device,
        use_fixed_angles=args.fixed_angles,
        choices=true_ids,
        angles=angles,
    )

    # ============================================================
    # Fit learned 2D templates
    # ============================================================
    results_by_method = {}

    for method in args.methods:
        method_sim_noise_std = default_sim_noise_for_method(
            method=method,
            data_noise_std=noise_std,
            override=args.sim_noise_std,
        )

        exp_used = exp_signals_noisy

        fit_out = fit_templates(
            exp_signals=exp_used,
            angles=angles,
            loss_type=method,
            K=args.K,
            steps=args.steps,
            lr=args.lr,
            sigma=args.sigma,
            mmd_gamma=args.mmd_gamma,
            sim_noise_std=method_sim_noise_std,
            reg_l2=args.reg_l2,
            device=device,
            init_templates=true_templates if args.init_true_templates else None,
        )

        results_by_method[method] = {
            "protos": fit_out["protos"],
            "losses": fit_out["losses"],
            "final_assignments": fit_out["final_assignments"],
            "sim_noise_std_used": float(method_sim_noise_std),
        }

        print(
            f"[{method}] final loss = {fit_out['losses'][-1]:.6f} | "
            f"sim_noise_std_used = {method_sim_noise_std:.4e}"
        )

    # ============================================================
    # Save run
    # ============================================================
    os.makedirs(args.outdir, exist_ok=True)

    save_run(
        args.outdir,

        # These names are inherited from your old utils.py.
        # Here they mean 1D signals, not 2D images.
        exp_images=exp_signals,
        exp_images_noisy=exp_signals_noisy,

        true_ids=true_ids,

        # These are true 1D zero-angle projections.
        true_templates=true_signals_1d,

        results_by_method=results_by_method,
        config=vars(args),

        # This stores the real true 2D templates.
        true_volumes=true_templates,

        angles=angles,
    )

    print("Saved results to:", args.outdir)


if __name__ == "__main__":
    main()
