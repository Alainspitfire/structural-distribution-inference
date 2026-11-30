import argparse
import os

import torch
import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

from utils import load_run

from plotting_2d import (
    plot_loss_curve,
    plot_true_and_learned_templates,
    plot_true_vs_learned_by_ncc,
    plot_assignment_histogram,
    plot_experimental_vs_simulated_signals,
    compute_method_diagnostic,
    render_sim_signals_conditioned,
    match_best_template_per_signal,
)


def parse_args():
    p = argparse.ArgumentParser()

    p.add_argument("--outdir", type=str, required=True)
    p.add_argument("--device", type=str, default="cpu")

    return p.parse_args()


def main():
    args = parse_args()

    (
        exp_signals,
        exp_signals_noisy,
        true_ids,
        true_signals_1d,
        results_by_method,
        config,
        true_templates_2d,
        angles,
    ) = load_run(args.outdir, map_location=args.device)

    if true_templates_2d is None:
        raise ValueError("true_templates_2d was not found in saved run.")

    if angles is None:
        raise ValueError("angles were not found in saved run.")

    exp_signals = exp_signals.to(args.device)

    if exp_signals_noisy is not None:
        exp_signals_noisy = exp_signals_noisy.to(args.device)

    true_ids = true_ids.to(args.device)
    true_signals_1d = true_signals_1d.to(args.device)
    true_templates_2d = true_templates_2d.to(args.device)
    angles = angles.to(args.device)

    pdf_path = os.path.join(args.outdir, "all_plots_2d.pdf")

    sigma = float(config.get("sigma", 1.0))
    mmd_gamma = config.get("mmd_gamma", None)

    K_true = true_templates_2d.shape[0]
    true_counts = torch.bincount(true_ids.cpu(), minlength=K_true)

    print("\n=== TRUE STRUCTURE COUNTS ===")
    for i in range(K_true):
        print(f"true {i}: {true_counts[i].item()}")

    with PdfPages(pdf_path) as pdf:
        for method, pack in results_by_method.items():
            learned_templates = pack["protos"].to(args.device)
            losses = pack["losses"]

            exp_eval = (
                exp_signals_noisy
                if exp_signals_noisy is not None
                else exp_signals
            )

            # ====================================================
            # Post-hoc confusion matrix
            # ====================================================
            sim_kn = render_sim_signals_conditioned(
                learned_templates,
                angles,
            )

            _, assign = match_best_template_per_signal(
                exp_eval,
                sim_kn,
            )

            K = learned_templates.shape[0]

            confusion = torch.zeros(K_true, K, dtype=torch.int32)

            for i in range(len(true_ids)):
                t = int(true_ids[i])
                l = int(assign[i])
                confusion[t, l] += 1

            print(f"\n[{method.upper()}] Confusion Matrix (post-hoc):")

            header = "          " + "  ".join(
                [f"learned {j}" for j in range(K)]
            )
            print(header)

            for i in range(K_true):
                row = f"true {i}   " + "  ".join(
                    [f"{confusion[i, j].item():5d}" for j in range(K)]
                )
                print(row)

            # ====================================================
            # Page 1: loss curve
            # ====================================================
            fig = plot_loss_curve(losses, title=method)
            pdf.savefig(fig)
            plt.close(fig)

            # ====================================================
            # Page 2: true vs learned 2D templates
            # ====================================================
            fig = plot_true_and_learned_templates(
                true_templates_2d=true_templates_2d,
                learned_templates=learned_templates,
                method=method,
            )
            pdf.savefig(fig)
            plt.close(fig)

            # ====================================================
            # Page 3: NCC matrix
            # ====================================================
            fig = plot_true_vs_learned_by_ncc(
                true_templates_2d=true_templates_2d,
                learned_templates=learned_templates,
                method=method,
            )
            pdf.savefig(fig)
            plt.close(fig)

            # ====================================================
            # Page 4: assignment histogram
            # ====================================================
            fig = plot_assignment_histogram(
                exp_signals=exp_eval,
                learned_templates=learned_templates,
                angles=angles,
                method=method,
            )
            pdf.savefig(fig)
            plt.close(fig)

            # ====================================================
            # Page 5: experimental vs simulated 1D signals
            # ====================================================
            fig = plot_experimental_vs_simulated_signals(
                exp_signals=exp_eval,
                learned_templates=learned_templates,
                angles=angles,
                method=method,
                num_show=5,
            )
            pdf.savefig(fig)
            plt.close(fig)

            # ====================================================
            # Page 6: scalar diagnostic
            # ====================================================
            diag = compute_method_diagnostic(
                exp_signals=exp_eval,
                learned_templates=learned_templates,
                angles=angles,
                method=method,
                sigma=sigma,
                mmd_gamma=mmd_gamma,
            )

            fig = plt.figure(figsize=(6, 3))
            plt.axis("off")

            plt.text(
                0.1,
                0.6,
                f"{method.upper()}\n"
                f"{diag['title']}\n"
                f"{diag['line1']}\n"
                f"{diag['line2']}",
                fontsize=14,
            )

            pdf.savefig(fig)
            plt.close(fig)

    print("Saved:", pdf_path)


if __name__ == "__main__":
    main()
