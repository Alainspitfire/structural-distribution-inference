import os
import json
import torch
import numpy as np


def save_run(outdir, exp_images, true_heights, results_by_method, config):
    """
    Saves:
      - exp_images.pt
      - true_heights.pt
      - results.pt  (dict of method -> {"heights": tensor, "losses": list})
      - config.json
    """
    os.makedirs(outdir, exist_ok=True)

    torch.save(exp_images, os.path.join(outdir, "exp_images.pt"))
    torch.save(true_heights, os.path.join(outdir, "true_heights.pt"))

    # Keep losses as python lists (portable); convert to numpy on load if needed.
    torch.save(results_by_method, os.path.join(outdir, "results.pt"))

    with open(os.path.join(outdir, "config.json"), "w") as f:
        json.dump(config, f, indent=2)


def load_run(outdir, map_location="cpu"):
    exp_images = torch.load(os.path.join(outdir, "exp_images.pt"), map_location=map_location)
    true_heights = torch.load(os.path.join(outdir, "true_heights.pt"), map_location=map_location)
    results_by_method = torch.load(os.path.join(outdir, "results.pt"), map_location=map_location)

    with open(os.path.join(outdir, "config.json")) as f:
        config = json.load(f)

    return exp_images, true_heights, results_by_method, config


