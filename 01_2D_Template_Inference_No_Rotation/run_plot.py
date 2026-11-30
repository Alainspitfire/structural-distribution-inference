import argparse
import os

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

from utils import load_run
from plotting import (
    plot_loss_curve,
    plot_true_vs_learned_overlay,
    plot_convergence_with_assignments_by_K,
    compute_snr,
    plot_true_and_learned_separately,
)



def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--outdir", type=str, required=True)
    p.add_argument("--device", type=str, default="cpu")
    return p.parse_args()


def save_snr_text_page(pdf, snr_linear, snr_db, method):
    plt.figure(figsize=(6, 3))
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

    pdf.savefig(plt.gcf(), bbox_inches="tight")
    plt.close()


def main():
    args = parse_args()

    exp_images, true_ids, true_templates, results_by_method, config = load_run(
        args.outdir, map_location=args.device
    )

    pdf_path = os.path.join(args.outdir, "all_plots_2d.pdf")
    print("Saving plots to:", pdf_path)

    with PdfPages(pdf_path) as pdf:
        for method, pack in results_by_method.items():
            protos = pack["protos"].to(args.device)
            losses = pack["losses"]

            # --------------------------------------------------
            # 1) Loss curve
            # --------------------------------------------------
            plot_loss_curve(losses, f"{method}: loss curve")
            pdf.savefig(plt.gcf(), bbox_inches="tight")
            plt.close()

            # --------------------------------------------------
            # 1.5) True and learned (separate, no overlay)
            # --------------------------------------------------
            plot_true_and_learned_separately(
                true_templates=true_templates,
                learned_protos=protos,
                title_prefix=method,
            )
            pdf.savefig(plt.figure(1), bbox_inches="tight")
            pdf.savefig(plt.figure(2), bbox_inches="tight")
            plt.close("all")

            # --------------------------------------------------
            # 2) True vs learned (truth-aligned overlay)
            # --------------------------------------------------
            plot_true_vs_learned_overlay(
                true_templates=true_templates,
                learned_protos=protos,
                title=f"{method} (true vs learned)",
            )
            pdf.savefig(plt.gcf(), bbox_inches="tight")
            plt.close()

            # --------------------------------------------------
            # 3) Convergence vs K
            # --------------------------------------------------
            plot_convergence_with_assignments_by_K(
                exp_images=exp_images,
                true_templates=true_templates,
                learned_protos=protos,
                K_max_show=min(20, protos.shape[0]),
                title_prefix=method,
            )
            pdf.savefig(plt.gcf(), bbox_inches="tight")
            plt.close()

            # --------------------------------------------------
            # 4) SNR summary (text-only page)
            # --------------------------------------------------
            snr_lin, snr_db = compute_snr(exp_images, protos)
            save_snr_text_page(
                pdf,
                snr_linear=snr_lin,
                snr_db=snr_db,
                method=method,
            )

    print("Done.")


if __name__ == "__main__":
    main()
