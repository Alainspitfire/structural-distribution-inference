import argparse
import os
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

from utils import load_run
from cylinder_volume import CylinderVolumeModel
from plotting import make_all_plots_for_method


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--outdir", type=str, required=True)
    p.add_argument("--device", type=str, default="cpu")
    return p.parse_args()


def main():
    args = parse_args()

    exp_images, true_heights, results_by_method, config = load_run(
        args.outdir, map_location=args.device
    )

    model = CylinderVolumeModel(
        D=config["D"],
        S=config["S"],
        radius=config["radius"],
        beta=config["beta"],
        device=args.device,
    )

    for method, pack in results_by_method.items():
        make_all_plots_for_method(
            method_name=method,
            exp_images=exp_images,
            true_heights=true_heights,
            learned_heights=pack["heights"].to(args.device),
            losses=pack["losses"],
            model=model,
        )

    pdf_path = os.path.join(args.outdir, "all_plots.pdf")
    print(f"Saving all figures to {pdf_path}")

    with PdfPages(pdf_path) as pdf:
        for fig_num in plt.get_fignums():
            pdf.savefig(plt.figure(fig_num))

    plt.close("all")
    print("Done.")


if __name__ == "__main__":
    main()
