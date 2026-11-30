import torch

from cylinder_volume import CylinderVolumeModel, random_rotation
from loss import mixture_cross_entropy, energy_distance, mmd_rbf


def render_sim_images_from_heights(heights, model, M_orient=6, noise_std=0.0):
    """
    heights: (K,)
    returns sim_images: (K*M_orient, D, D)
            proto_ids:  (K*M_orient,)
    """
    sims = []
    proto_ids = []
    device = heights.device

    for k, h in enumerate(heights):
        vol = model.volume_from_height(h)
        for _ in range(M_orient):
            R = random_rotation(device)
            img = model.rotate_and_project(vol, R)
            if noise_std > 0:
                img = img + torch.randn_like(img) * noise_std
            sims.append(img)
            proto_ids.append(k)

    return torch.stack(sims, dim=0), torch.tensor(proto_ids, device=device)


def fit_heights(
    exp_images,
    loss_type="ce",   # "ce", "ed", "mmd"
    K=10,
    steps=800,
    lr=1e-2,
    sigma=0.3,
    mmd_gamma=None,
    D=64,
    S=4.0,
    radius=1.0,
    beta=200.0,
    M_orient=6,
    sim_noise_std=0.0,  # you can set this to sigma if you want noise in sims for ED/MMD
    device="cpu",
):
    """
    Optimize K cylinder heights to match the experimental image distribution.
    """
    model = CylinderVolumeModel(D=D, S=S, radius=radius, beta=beta, device=device)

    heights = torch.nn.Parameter(torch.rand(K, device=device) * 2.0 + 2.0)
    opt = torch.optim.Adam([heights], lr=lr)

    losses = []

    for _ in range(steps):
        opt.zero_grad()

        sim_images, _ = render_sim_images_from_heights(
            heights, model, M_orient=M_orient, noise_std=sim_noise_std
        )

        if loss_type == "ce":
            loss = mixture_cross_entropy(exp_images, sim_images, sigma=sigma)
        elif loss_type == "ed":
            loss = energy_distance(exp_images, sim_images)
        elif loss_type == "mmd":
            loss = mmd_rbf(exp_images, sim_images, gamma=mmd_gamma)
        else:
            raise ValueError(f"Unknown loss_type: {loss_type}")

        loss.backward()
        opt.step()

        with torch.no_grad():
            heights.clamp_(0.5, 6.0)

        losses.append(float(loss.item()))

    return heights.detach(), losses

