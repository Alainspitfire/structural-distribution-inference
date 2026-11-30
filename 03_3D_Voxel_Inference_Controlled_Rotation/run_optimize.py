import os
import argparse

from synthetic_data_3d import (
    generate_experimental_images,
    make_true_templates,
    noise_std_for_target_snr,
)
from optimization import fit_templates
from utils import save_run

def parse_args():
    p = argparse.ArgumentParser(
        description="3D volume prototype learning with controlled rotations"
    )
    p.add_argument(
        "--train_batch_size",
        type=int,
        default=None,
        help="Batch size over experimental images/angles during training. Best for mse and ce.",
    )

    # dataset
    p.add_argument("--num_samples", type=int, default=200)
    p.add_argument("--true_probs", type=float, nargs="+", default=[0.7, 0.3])
    p.add_argument("--D", type=int, default=64)
    p.add_argument(
        "--target_snr",
        type=float,
        default=1.0,
        help="Target linear SNR (e.g. 1.0, 5.0). Use negative value for no added noise.",
    )
    p.add_argument(
        "--fixed_angles",
        action="store_true",
        help="Use deterministic evenly-spaced angles in [0, pi].",
    )

    # optimization
    p.add_argument("--K", type=int, default=1)
    p.add_argument("--steps", type=int, default=600)
    p.add_argument("--lr", type=float, default=1e-2)

    p.add_argument(
        "--init_true_volumes",
        action="store_true",
        help="Initialize learned volumes from true volumes instead of random initialization.",
    )

    p.add_argument(
        "--sigma",
        type=float,
        default=1.0,
        help="CE kernel width. Increase further if CE remains too sharp in pixel space.",
    )
    p.add_argument(
        "--sim_noise_std",
        type=float,
        default=None,
        help=(
            "If provided, use this simulated render noise for all methods. "
            "If omitted, ED defaults to data noise_std and the others default to 0.0."
        ),
    )
    p.add_argument("--reg_l2", type=float, default=0.0)

    # loss methods
    p.add_argument(
        "--methods",
        type=str,
        nargs="+",
        default=["mse"],
        choices=["mse", "ce", "ed", "mmd"],
    )
    p.add_argument("--mmd_gamma", type=float, default=None)

    # misc
    p.add_argument("--outdir", type=str, default="results3d/exp_001")
    p.add_argument("--device", type=str, default="cpu")

    return p.parse_args()


def default_sim_noise_for_method(method, data_noise_std, override):
    """
    Recommended defaults:
      - ed : noisy vs noisy
      - ce : noisy exp vs clean sim, with sigma handling smoothing
      - mse: noisy exp vs clean sim
      - mmd: keep clean sim unless user overrides
    """
    if override is not None:
        return override
    if method == "ed":
        return data_noise_std
    return 0.0


def main():
    args = parse_args()
    device = args.device

    true_vols = make_true_templates(D=args.D, device=device)
    true_templates_2d = true_vols.mean(dim=1)

    if len(args.true_probs) != true_vols.shape[0]:
        raise ValueError(
            f"--true_probs has length {len(args.true_probs)} but "
            f"make_true_templates made {true_vols.shape[0]} volumes."
        )

    if args.target_snr < 0:
        noise_std = 0.0
    else:
        noise_std = noise_std_for_target_snr(
            true_templates=true_templates_2d,
            target_snr=args.target_snr,
        )

    # use less images and smaller; smaller steps with less images, cut number of imnages down first

    print(f"Target SNR (linear): {args.target_snr}")
    print(f"Computed data noise_std: {noise_std:.4e}")

    # first generate clean (defines choices + angles)
    exp_images, true_ids, true_templates_2d, angles = generate_experimental_images(
        num_samples=args.num_samples,
        probs=tuple(args.true_probs),
        noise_std=0.0,
        D=args.D,
        device=device,
        use_fixed_angles=args.fixed_angles,
    )

    # reuse SAME choices + angles for noisy version
    exp_images_noisy, _, _, _ = generate_experimental_images(
        num_samples=args.num_samples,
        probs=tuple(args.true_probs),
        noise_std=noise_std,
        D=args.D,
        device=device,
        use_fixed_angles=args.fixed_angles,
        choices=true_ids,
        angles=angles,
    )
    results_by_method = {}
    for method in args.methods:
        method_sim_noise_std = default_sim_noise_for_method(
            method=method,
            data_noise_std=noise_std,
            override=args.sim_noise_std,
        )
        exp_used = exp_images_noisy

        fit_out = fit_templates(
            exp_images=exp_used,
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
            init_volumes=true_vols if args.init_true_volumes else None,
            train_batch_size=args.train_batch_size,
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

    os.makedirs(args.outdir, exist_ok=True)
    save_run(
        args.outdir,
        exp_images=exp_images,  # keep this = clean
        exp_images_noisy=exp_images_noisy,
        true_ids=true_ids,
        true_templates=true_templates_2d,
        results_by_method=results_by_method,
        config=vars(args),
        true_volumes=true_vols,
        angles=angles,
    )

    print("Saved results to:", args.outdir)


if __name__ == "__main__":
    main()
