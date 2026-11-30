import os
import argparse
import torch

from synthetic_data_2d import (
    generate_experimental_images,
    make_true_templates,
    noise_std_for_target_snr,
)
from optimization import fit_templates
from utils import save_run


def parse_args():
    p = argparse.ArgumentParser(
        description="2D template prototype learning (no rotations)"
    )


    # ----------------------------
    # dataset
    # ----------------------------
    p.add_argument("--num_samples", type=int, default=200)
    p.add_argument("--true_probs", type=float, nargs="+", default=[0.7, 0.3])
    p.add_argument("--D", type=int, default=64)

    # Target SNR (linear)
    p.add_argument(
        "--target_snr",
        type=float,
        default=0.01,
        help="Target linear SNR (e.g. 0.01 ≈ -20 dB)",
    )

    # ----------------------------
    # optimization
    # ----------------------------
    p.add_argument("--K", type=int, default=10)
    p.add_argument("--steps", type=int, default=600)
    p.add_argument("--lr", type=float, default=1e-2)
    p.add_argument("--sigma", type=float, default=0.3)
    p.add_argument("--M_per_proto", type=int, default=1)
    p.add_argument("--sim_noise_std", type=float, default=0.0)
    p.add_argument("--reg_l2", type=float, default=0.0)

    # ----------------------------
    # loss methods
    # ----------------------------
    p.add_argument(
        "--methods",
        type=str,
        nargs="+",
        default=["ed", "ce", "mmd"],
        choices=["ce", "ed", "mmd"],
    )

    # ----------------------------
    # misc
    # ----------------------------
    p.add_argument("--outdir", type=str, default="results2d/exp_001")
    p.add_argument("--device", type=str, default="cpu")

    return p.parse_args()


def main():
    args = parse_args()
    device = args.device

    # -----------------------------------
    # Build true templates
    # -----------------------------------
    true_templates = make_true_templates(D=args.D, device=device)

    # -----------------------------------
    # Choose noise to match target SNR
    # -----------------------------------
    noise_std = noise_std_for_target_snr(
        true_templates=true_templates,
        target_snr=args.target_snr,
    )

    print(f"Target SNR (linear): {args.target_snr}")
    print(f"Computed noise_std:  {noise_std:.4e}")

    # -----------------------------------
    # Generate experimental images
    # -----------------------------------
    exp_images, true_ids, true_templates = generate_experimental_images(
        num_samples=args.num_samples,
        probs=tuple(args.true_probs),
        noise_std=noise_std,
        D=args.D,
        device=device,
    )

    # -----------------------------------
    # Run optimization
    # -----------------------------------
    results_by_method = {}
    for method in args.methods:
        protos, losses = fit_templates(
            exp_images=exp_images,
            loss_type=method,
            K=args.K,
            steps=args.steps,
            lr=args.lr,
            sigma=args.sigma,
            sim_noise_std=args.sim_noise_std,
            M_per_proto=args.M_per_proto,
            reg_l2=args.reg_l2,
            device=device,
        )

        results_by_method[method] = {
            "protos": protos,
            "losses": losses,
        }

        print(f"[{method}] final loss = {losses[-1]:.6f}")

    # -----------------------------------
    # Save everything
    # -----------------------------------
    os.makedirs(args.outdir, exist_ok=True)
    save_run(
        args.outdir,
        exp_images=exp_images,
        true_ids=true_ids,
        true_templates=true_templates,
        results_by_method=results_by_method,
        config=vars(args),
    )

    print("Saved results to:", args.outdir)


if __name__ == "__main__":
    main()
