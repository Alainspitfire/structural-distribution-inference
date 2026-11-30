import os
import json
import torch
def save_run(
    outdir,
    exp_images,
    exp_images_noisy,
    true_ids,
    true_templates,
    results_by_method,
    config,
    true_volumes=None,
    angles=None,
):
    os.makedirs(outdir, exist_ok=True)
    if exp_images_noisy is not None:
        torch.save(exp_images_noisy, os.path.join(outdir, "exp_images_noisy.pt"))

    torch.save(exp_images,   os.path.join(outdir, "exp_images.pt"))
    torch.save(true_ids, os.path.join(outdir, "true_ids.pt"))
    torch.save(true_templates,    os.path.join(outdir, "true_templates.pt"))
    torch.save(results_by_method, os.path.join(outdir, "results.pt"))

    if true_volumes is not None:
        torch.save(true_volumes, os.path.join(outdir, "true_volumes.pt"))
    if angles is not None:
        torch.save(angles, os.path.join(outdir, "angles.pt"))
    with open(os.path.join(outdir, "config.json"), "w") as f:
        json.dump(config, f, indent=2)

def load_run(outdir, map_location="cpu"):
    exp_images = torch.load(os.path.join(outdir, "exp_images.pt"), map_location=map_location)
    exp_images_noisy_path = os.path.join(outdir, "exp_images_noisy.pt")
    exp_images_noisy = None
    if os.path.exists(exp_images_noisy_path):
        exp_images_noisy = torch.load(exp_images_noisy_path, map_location=map_location)
    true_ids = torch.load(os.path.join(outdir, "true_ids.pt"), map_location=map_location)
    true_templates = torch.load(os.path.join(outdir, "true_templates.pt"), map_location=map_location)
    results_by_method = torch.load(os.path.join(outdir, "results.pt"), map_location=map_location)

    true_volumes_path = os.path.join(outdir, "true_volumes.pt")
    true_volumes = None
    if os.path.exists(true_volumes_path):
        true_volumes = torch.load(true_volumes_path, map_location=map_location)

    angles_path = os.path.join(outdir, "angles.pt")
    angles = None
    if os.path.exists(angles_path):
        angles = torch.load(angles_path, map_location=map_location)

    with open(os.path.join(outdir, "config.json")) as f:
        config = json.load(f)

    return exp_images, exp_images_noisy, true_ids, true_templates, results_by_method, config, true_volumes, angles
