import torch
from cylinder_volume import CylinderVolumeModel, random_rotation


def generate_experimental_images(
    num_samples=200,
    heights=(2.0, 4.0),
    probs=(0.7, 0.3),
    noise_std=0.3,
    D=64,
    S=4.0,
    radius=1.0,
    beta=200.0,
    device="cpu",
):
    """
    Synthetic 'experimental' dataset from a mixture of cylinders.

    Returns
    -------
    exp_images : (N,D,D)
    true_heights: (N,)
    """
    model = CylinderVolumeModel(D=D, S=S, radius=radius, beta=beta, device=device)

    probs_t = torch.tensor(probs, device=device, dtype=torch.float32)
    choices = torch.multinomial(probs_t, num_samples, replacement=True)

    exp_images = []
    true_h = []

    for idx in choices:
        h = float(heights[int(idx.item())])
        h_t = torch.tensor(h, device=device)

        vol = model.volume_from_height(h_t)
        R = random_rotation(device)
        img = model.rotate_and_project(vol, R)

        if noise_std > 0:
            img = img + torch.randn_like(img) * noise_std

        exp_images.append(img)
        true_h.append(h)

    return torch.stack(exp_images, dim=0), torch.tensor(true_h, device=device)

