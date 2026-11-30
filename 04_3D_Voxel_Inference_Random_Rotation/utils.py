import os
import json
import torch

def save_run(outdir, exp_images, true_ids, true_templates_2d, results_by_method, config):
    os.makedirs(outdir, exist_ok=True)

    torch.save(exp_images,         os.path.join(outdir, "exp_images.pt"))
    torch.save(true_ids,           os.path.join(outdir, "true_ids.pt"))
    torch.save(true_templates_2d,  os.path.join(outdir, "true_templates_2d.pt"))
    torch.save(results_by_method,  os.path.join(outdir, "results.pt"))

    with open(os.path.join(outdir, "config.json"), "w") as f:
        json.dump(config, f, indent=2)


def load_run(outdir, map_location="cpu"):
    exp_images        = torch.load(os.path.join(outdir, "exp_images.pt"), map_location=map_location)
    true_ids          = torch.load(os.path.join(outdir, "true_ids.pt"), map_location=map_location)
    true_templates_2d = torch.load(os.path.join(outdir, "true_templates_2d.pt"), map_location=map_location)
    results_by_method = torch.load(os.path.join(outdir, "results.pt"), map_location=map_location)

    with open(os.path.join(outdir, "config.json")) as f:
        config = json.load(f)

    return exp_images, true_ids, true_templates_2d, results_by_method, config
