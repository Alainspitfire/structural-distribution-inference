

import os
import argparse
import torch

from synthetic_data import generate_experimental_images
from optimization_fit_heights import fit_heights
from utils import save_run


def parse_args():
    p = argparse.ArgumentParser(description="Optimize cylinder height prototypes")

    # ----------------------------
    # dataset
    # ----------------------------
    p.add_argument("--num_samples", type=int, default=200)
    p.add_argument("--true_heights", type=float, nargs="+", default=[2.0, 4.0])
    p.add_argument("--true_probs", type=float, nargs="+", default=[0.7, 0.3])
    p.add_argument("--noise_std", type=float, default=0.3)

    # ----------------------------
    # model / volume
    # ----------------------------
    p.add_argument("--D", type=int, default=64)
    p.add_argument("--S", type=float, default=4.0)
    p.add_argument("--radius", type=float, default=1.0)
    p.add_argument("--beta", type=float, default=200.0)

    # ----------------------------
    # optimization
    # ----------------------------
    p.add_argument("--K", type=int, default=10)
    p.add_argument("--steps", type=int, default=600)
    p.add_argument("--lr", type=float, default=1e-2)
    p.add_argument("--sigma", type=float, default=0.3)
    p.add_argument("--M_orient_train", type=int, default=6)
    p.add_argument("--sim_noise_std", type=float, default=0.0)

    # ----------------------------
    # loss
    # ----------------------------
    p.add_argument(
        "--methods",
        type=str,
        nargs="+",
        default=["ce", "ed", "mmd"],
        choices=["ce", "ed", "mmd"],
        help="Losses to run"
    )

    # ----------------------------
    # misc
    # ----------------------------
    p.add_argument("--outdir", type=str, default="results/exp_001")
    p.add_argument("--device", type=str, default="cpu")

    return p.parse_args()


def main():
    args = parse_args()

    device = args.device

    # ----------------------------
    # generate experimental data
    # ----------------------------
    exp_images, true_heights = generate_experimental_images(
        num_samples=args.num_samples,
        heights=tuple(args.true_heights),
        probs=tuple(args.true_probs),
        noise_std=args.noise_std,
        D=args.D,
        S=args.S,
        radius=args.radius,
        beta=args.beta,
        device=device,
    )

    # ----------------------------
    # run optimization
    # ----------------------------
    results_by_method = {}

    for method in args.methods:
        heights, losses = fit_heights(
            exp_images=exp_images,
            loss_type=method,
            K=args.K,
            steps=args.steps,
            lr=args.lr,
            sigma=args.sigma,
            D=args.D,
            S=args.S,
            radius=args.radius,
            beta=args.beta,
            M_orient=args.M_orient_train,
            sim_noise_std=args.sim_noise_std,
            device=device,
        )

        results_by_method[method] = {
            "heights": heights,
            "losses": losses,
        }

        print(f"[{method}] final loss = {losses[-1]:.6f}")

    # ----------------------------
    # save
    # ----------------------------
    config = vars(args)
    os.makedirs(args.outdir, exist_ok=True)

    save_run(
        args.outdir,
        exp_images,
        true_heights,
        results_by_method,
        config,
    )

    print("Saved results to:", args.outdir)


if __name__ == "__main__":
    main()

