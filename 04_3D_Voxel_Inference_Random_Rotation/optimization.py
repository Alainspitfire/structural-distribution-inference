import torch
from loss import mixture_cross_entropy, energy_distance, mmd_rbf
from rendering import render_one_image_from_volume

def render_sim_images_from_volumes(vols, M_per_proto=1, noise_std=0.0, normalize_proj=False):
    """
    vols: (K,D,D,D)
    returns:
      sims: (K*M_per_proto, D, D)
      proto_ids: (K*M_per_proto,)
    """
    K = vols.shape[0]
    sims = []
    proto_ids = []

    for k in range(K):
        for _ in range(M_per_proto):
            img = render_one_image_from_volume(vols[k], noise_std=noise_std, normalize_proj=normalize_proj)
            sims.append(img)
            proto_ids.append(k)

    return torch.stack(sims, dim=0), torch.tensor(proto_ids, device=vols.device)


def fit_templates(
    exp_images,
    loss_type="ed",
    K=10,
    steps=800,
    lr=1e-2,
    sigma=0.3,
    mmd_gamma=None,
    sim_noise_std=0.0,
    M_per_proto=1,
    device="cpu",
    reg_l2=0.0,
    normalize_proj=False,
):
    """
    Learns K prototype VOLUMES in (0,1) via sigmoid(Theta).
    exp_images: (N,D,D)
    returns:
      protos_vols: (K,D,D,D) in [0,1]
      losses: list of floats
    """
    exp_images = exp_images.to(device)
    N, D, _ = exp_images.shape

    Theta = torch.nn.Parameter(torch.randn(K, D, D, D, device=device) * 0.01)
    opt = torch.optim.Adam([Theta], lr=lr)

    losses = []

    for _ in range(steps):
        opt.zero_grad()

        vols = torch.sigmoid(Theta)  # (K,D,D,D)
        sim_images, _ = render_sim_images_from_volumes(
            vols, M_per_proto=M_per_proto, noise_std=sim_noise_std, normalize_proj=normalize_proj
        )

        if loss_type == "ce":
            loss = mixture_cross_entropy(exp_images, sim_images, sigma)
        elif loss_type == "ed":
            loss = energy_distance(exp_images, sim_images)
        elif loss_type == "mmd":
            loss = mmd_rbf(exp_images, sim_images, gamma=mmd_gamma)
        else:
            raise ValueError(loss_type)

        if reg_l2 > 0:
            loss = loss + reg_l2 * (vols ** 2).mean()

        loss.backward()
        opt.step()

        losses.append(float(loss.item()))

    return torch.sigmoid(Theta).detach(), losses
