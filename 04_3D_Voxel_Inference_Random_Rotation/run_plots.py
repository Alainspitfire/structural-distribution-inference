import argparse
import os

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

import torch

from utils import load_run
from plotting import (
    plot_loss_curve,
    plot_convergence_with_assignments_by_K,
    compute_snr,
    plot_true_and_learned_separately,
    volumes_to_images,
    plot_true_vs_learned_by_ncc,
)

# ======================================================
# CLI
# ======================================================

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--outdir", type=str, required=True)
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument(
        "--normalize_proj",
        action="store_true",
        help="If set, divide projections by D (must match training).",
    )
    return p.parse_args()

def save_snr_text_page(pdf, snr_linear, snr_db, method):
    fig = plt.figure(figsize=(6, 3))
    plt.axis("off")

    text = (
        f"Method: {method}\n\n"
        f"Measured SNR (linear): {snr_linear:.4e}\n"
        f"Measured SNR (dB): {snr_db:.2f} dB"
    )

    plt.text(
        0.05, 0.6, text,
        fontsize=14,
        family="monospace",
        verticalalignment="top",
    )

    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)

# ======================================================
# Main
# ======================================================

def main():
    args = parse_args()

    exp_images, true_ids, true_templates, results_by_method, config = load_run(
        args.outdir, map_location=args.device
    )

    pdf_path = os.path.join(args.outdir, "all_plots_3d.pdf")
    print("Saving plots to:", pdf_path)

    with PdfPages(pdf_path) as pdf:
        for method, pack in results_by_method.items():
            vols = pack["protos"].to(args.device)   # (K, D, D, D)
            losses = pack["losses"]

            # Project volumes -> 2D images
            protos_img = volumes_to_images(vols, normalize_proj=args.normalize_proj)

            # 1) Loss curve
            fig = plot_loss_curve(losses, f"{method}: loss curve")
            pdf.savefig(fig, bbox_inches="tight")
            plt.close(fig)

            # 2) True and learned separately
            fig1, fig2 = plot_true_and_learned_separately(
                true_templates=true_templates,
                learned_protos=protos_img,
                title_prefix=method,
            )
            pdf.savefig(fig1, bbox_inches="tight")
            pdf.savefig(fig2, bbox_inches="tight")
            plt.close(fig1)
            plt.close(fig2)

            # 3) True vs learned (sorted by MSE, NCC shown)
            fig = plot_true_vs_learned_by_ncc(
                true_templates=true_templates,
                learned_protos=protos_img,
                title=f"{method}: True vs Learned (sorted by MSE, NCC shown)",
            )
            pdf.savefig(fig, bbox_inches="tight")
            plt.close(fig)

            # 4) Convergence vs K
            fig = plot_convergence_with_assignments_by_K(
                exp_images=exp_images,
                true_templates=true_templates,
                learned_protos=protos_img,
                K_max_show=min(20, protos_img.shape[0]),
                title_prefix=method,
            )
            pdf.savefig(fig, bbox_inches="tight")
            plt.close(fig)

            # 5) SNR summary page
            snr_lin, snr_db = compute_snr(exp_images, protos_img)
            save_snr_text_page(pdf, snr_lin, snr_db, method)

    print("Done. Saved:", pdf_path)

if __name__ == "__main__":
    main()
