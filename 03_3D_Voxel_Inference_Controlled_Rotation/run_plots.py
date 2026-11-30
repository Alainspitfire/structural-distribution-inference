import argparse
import os
import torch
import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

from utils import load_run
from plotting import (
    plot_loss_curve,
    plot_assignment_histogram,
    compute_method_diagnostic,
    plot_true_and_learned_separately,
    volumes_to_images,
    plot_true_vs_learned_by_ncc,
    plot_yz_slices,
    plot_xyz_slices,
    plot_true_and_learned_3d,
    plot_experimental_vs_simulated,
    render_sim_images_conditioned,
    match_best_volume_per_image,
)

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--outdir", type=str, required=True)
    p.add_argument("--device", type=str, default="cpu")
    return p.parse_args()

def main():
    args = parse_args()

    exp_images, exp_images_noisy, true_ids, true_templates, results_by_method, config, true_volumes, angles = load_run(
        args.outdir, map_location=args.device
    )

    if true_volumes is None:
        raise ValueError("true_volumes was not found in saved run.")

    if angles is None:
        raise ValueError("angles were not found in saved run.")

    true_volumes = true_volumes.to(args.device)
    true_templates = true_templates.to(args.device)
    exp_images = exp_images.to(args.device)
    if exp_images_noisy is not None:
        exp_images_noisy = exp_images_noisy.to(args.device)
    angles = angles.to(args.device)

    pdf_path = os.path.join(args.outdir, "all_plots_3d.pdf")

    sigma = float(config.get("sigma", 1.0))
    mmd_gamma = config.get("mmd_gamma", None)

    K_true = true_templates.shape[0]
    true_counts = torch.bincount(true_ids.cpu(), minlength=K_true)

    print("\n=== TRUE STRUCTURE COUNTS ===")
    for i in range(K_true):
        print(f"true {i}: {true_counts[i].item()}")

    with PdfPages(pdf_path) as pdf:
        for method, pack in results_by_method.items():

            vols = pack["protos"].to(args.device)
            losses = pack["losses"]
            exp_eval = exp_images_noisy if exp_images_noisy is not None else exp_images

            sim_kn = render_sim_images_conditioned(vols, angles)
            _, assign = match_best_volume_per_image(exp_eval, sim_kn)

            K = vols.shape[0]
            confusion = torch.zeros(K_true, K, dtype=torch.int32)

            for i in range(len(true_ids)):
                t = int(true_ids[i])
                l = int(assign[i])
                confusion[t, l] += 1

            print(f"\n[{method.upper()}] Confusion Matrix (post-hoc):")

            header = "          " + "  ".join([f"learned {j}" for j in range(K)])
            print(header)

            for i in range(K_true):
                row = f"true {i}   " + "  ".join([f"{confusion[i, j].item():5d}" for j in range(K)])
                print(row)

            # ===== PLOTTING =====
            protos_img = volumes_to_images(vols)

            fig = plot_loss_curve(losses, f"{method}")
            pdf.savefig(fig)
            plt.close(fig)

            fig1, fig2 = plot_true_and_learned_separately(
                true_templates, protos_img, method
            )
            pdf.savefig(fig1)
            pdf.savefig(fig2)
            plt.close(fig1)
            plt.close(fig2)

            fig = plot_true_vs_learned_by_ncc(
                true_templates, protos_img, method
            )
            pdf.savefig(fig)
            plt.close(fig)

            fig = plot_assignment_histogram(
                exp_images=exp_eval,
                learned_vols=vols,
                angles=angles,
                method=method,
                title=f"{method.upper()} Assignment Histogram",
            )
            pdf.savefig(fig)
            plt.close(fig)

            fig = plot_yz_slices(vols, title=f"{method}")
            pdf.savefig(fig)
            plt.close(fig)

            fig = plot_xyz_slices(true_volumes, vols, method=method)
            pdf.savefig(fig)
            plt.close(fig)

            fig = plot_true_and_learned_3d(
                true_volumes=true_volumes,
                learned_vols=vols,
                method=method,
                threshold_true=0.5,
                threshold_learned=0.5,
                downsample=2,
            )
            pdf.savefig(fig)
            plt.close(fig)

            fig = plot_experimental_vs_simulated(
                exp_images=exp_eval,
                learned_vols=vols,
                angles=angles,
                method=method,
                title=f"{method.upper()} Experimental vs Simulated",
            )
            pdf.savefig(fig)
            plt.close(fig)

            diag = compute_method_diagnostic(
                exp_images=exp_eval,
                learned_vols=vols,
                angles=angles,
                method=method,
                sigma=sigma,
                mmd_gamma=mmd_gamma,
            )

            fig = plt.figure(figsize=(6, 3))
            plt.axis("off")
            plt.text(
                0.1, 0.6,
                f"{method.upper()}\n{diag['title']}\n{diag['line1']}\n{diag['line2']}",
                fontsize=14
            )
            pdf.savefig(fig)
            plt.close(fig)

    print("Saved:", pdf_path)


if __name__ == "__main__":
    main()