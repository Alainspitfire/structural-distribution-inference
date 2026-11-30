import torch

from loss import mixture_cross_entropy, energy_distance, mmd_rbf

def render_sim_images_from_prototypes(protos, M_per_proto=1, noise_std=0.0):
    """
    protos: (K,D,D)
    returns sim_images: (K*M,D,D)
            proto_ids:  (K*M,)
    """
    K, D, _ = protos.shape
    sims = []
    proto_ids = []

    for k in range(K):
        for _ in range(M_per_proto):
            img = protos[k]
            if noise_std > 0:
                img = img + torch.randn_like(img) * noise_std
            sims.append(img)
            proto_ids.append(k)

    return torch.stack(sims, dim=0), torch.tensor(proto_ids, device=protos.device)

def fit_templates(
    exp_images,
    loss_type="ed",     # "ce", "ed", "mmd"
    K=10,
    steps=800,
    lr=1e-2,
    sigma=0.3,          # for CE
    mmd_gamma=None,
    sim_noise_std=0.0,  # optionally add noise to simulated images
    M_per_proto=1,
    device="cpu",
    reg_l2=0.0,         # optional regularization weight
):
    """
    Learn K prototype templates (images) to match the experimental image distribution.
    """
    exp_images = exp_images.to(device)
    N, D, _ = exp_images.shape

    # Learnable raw params -> map to [0,1] with sigmoid
    Theta = torch.nn.Parameter(torch.randn(K, D, D, device=device) * 0.01)
    opt = torch.optim.Adam([Theta], lr=lr)

    losses = []

    for _ in range(steps):
        opt.zero_grad()

        protos = torch.sigmoid(Theta)  # (K,D,D) in (0,1)

        sim_images, _ = render_sim_images_from_prototypes(
            protos, M_per_proto=M_per_proto, noise_std=sim_noise_std
        )

        if loss_type == "ce":
            loss = mixture_cross_entropy(exp_images, sim_images, sigma=sigma)
        elif loss_type == "ed":
            loss = energy_distance(exp_images, sim_images)
        elif loss_type == "mmd":
            loss = mmd_rbf(exp_images, sim_images, gamma=mmd_gamma)
        else:
            raise ValueError(f"Unknown loss_type: {loss_type}")

        if reg_l2 > 0:
            loss = loss + reg_l2 * (protos**2).mean()

        loss.backward()
        opt.step()

        losses.append(float(loss.item()))

    return torch.sigmoid(Theta).detach(), losses
