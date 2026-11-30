import torch
from loss import mixture_cross_entropy, energy_distance, mmd_rbf
from synthetic_data_3d import rotate_x


# 64 by 64
def project_volume(vol):
    """
    Project a 3D volume to 2D by averaging along z-axis.
    vol: (D, D, D)
    returns: (D, D)
    """
    return vol.mean(dim=0)
def render_sim_images_conditioned(vols, angles, sim_noise_std=0.0):
    """
    Render each learned volume at the same angle list used by experimental images.
    vols:   (K, D, D, D)
    angles: (N,)
    returns:
        sim_images_kn: (K, N, D, D)
    """
    K = vols.shape[0]
    N = angles.shape[0]

    sims = []
    for k in range(K):
        sims_k = []
        for i in range(N):
            theta = angles[i]
            v_rot = rotate_x(vols[k], theta)
            img = project_volume(v_rot)

            if sim_noise_std > 0:
                img = img + torch.randn_like(img) * sim_noise_std

            sims_k.append(img)

        sims.append(torch.stack(sims_k, dim=0))

    return torch.stack(sims, dim=0)
def match_best_volume_per_image(exp_images, sim_images_kn):
    """
    Hard same-angle nearest match by squared pixel error.

    exp_images:    (N, D, D)
    sim_images_kn: (K, N, D, D)

    returns:
        matched_images: (N, D, D)
        best_k:         (N,)
    """
    K, N, D, _ = sim_images_kn.shape

    X = exp_images.reshape(N, -1)       # (N, P)
    Y = sim_images_kn.reshape(K, N, -1) # (K, N, P)

    d2 = ((Y - X.unsqueeze(0)) ** 2).sum(dim=2)   # (K, N)

    best_k = d2.argmin(dim=0)                     # (N,)
    idx = torch.arange(N, device=exp_images.device)
    matched_images = sim_images_kn[best_k, idx]   # (N, D, D)

    return matched_images, best_k

def flatten_sim_pool(sim_images_kn):
    """
    Convert (K, N, D, D) -> (K*N, D, D)
    for distribution-matching losses.
    """
    K, N, D, W = sim_images_kn.shape
    return sim_images_kn.reshape(K * N, D, W)


def compute_loss(exp_images, sim_images_kn, loss_type, sigma=0.3, mmd_gamma=None):
    """
    Loss routing:

    - mse: hard matched reconstruction loss
    - ce : known-angle mixture cross entropy
    - ed : full simulated pool
    - mmd: full simulated pool
    """
    if loss_type == "mse":
        matched_images, best_k = match_best_volume_per_image(exp_images, sim_images_kn)
        loss = ((exp_images - matched_images) ** 2).mean()
        return loss, matched_images, best_k

    if loss_type == "ce":
        ce_terms = []
        for i in range(exp_images.shape[0]):
            exp_i = exp_images[i:i+1]      # (1, D, D)
            sim_i = sim_images_kn[:, i]    # (K, D, D), same angle i

            ce_i = mixture_cross_entropy(
                exp_images=exp_i,
                sim_images=sim_i,
                sigma=sigma,
            )
            ce_terms.append(ce_i)

        loss = torch.stack(ce_terms).mean()
        return loss, None, None

    sim_pool = flatten_sim_pool(sim_images_kn)

    if loss_type == "ed":
        loss = energy_distance(exp_images, sim_pool)
        return loss, None, None

    if loss_type == "mmd":
        loss = mmd_rbf(exp_images, sim_pool, gamma=mmd_gamma)
        return loss, None, None

    raise ValueError(f"Unknown loss_type: {loss_type}")


def fit_templates(
    exp_images,
    loss_type="mse",
    K=1,
    steps=800,
    lr=1e-2,
    sigma=0.3,
    mmd_gamma=None,
    sim_noise_std=0.0,
    device="cpu",
    reg_l2=0.0,
    angles=None,
    init_volumes=None,
    train_batch_size=None,
):
    """
    Learn K 3D prototype volumes from experimental 2D images with known angles.

    mse uses hard same-angle matching.
    ce uses known-angle cross entropy.
    ed/mmd use the full simulated render pool.

    train_batch_size:
        - None means use the old full-batch behavior.
        - For mse/ce, this can reduce memory by rendering only part of the
          angle list at a time.
        - For ed/mmd, batching is not allowed here because it would change
          the full pairwise objective.
    """
    exp_images = exp_images.to(device)

    if angles is None:
        raise ValueError("angles must be provided")
    angles = angles.to(device)

    N, D, _ = exp_images.shape

    if init_volumes is None:
        Theta = torch.nn.Parameter(
            -4.0 + torch.randn(K, D, D, D, device=device) * 0.5
        )
    else:
        init_volumes = init_volumes.to(device)

        if init_volumes.shape[0] < K:
            raise ValueError(
                f"init_volumes has {init_volumes.shape[0]} volumes, but K={K}. "
                "Need at least K initial volumes."
            )

        init_volumes = init_volumes[:K]

        eps = 1e-4
        init_volumes = init_volumes.clamp(eps, 1.0 - eps)

        init_theta = torch.log(init_volumes / (1.0 - init_volumes))
        Theta = torch.nn.Parameter(init_theta.clone())

    opt = torch.optim.Adam([Theta], lr=lr)

    losses = []
    assignment_history = []

    for step in range(steps):
        opt.zero_grad()

        # ============================================================
        # Case 1: old full-batch behavior
        # ============================================================
        if train_batch_size is None or train_batch_size >= N:
            vols = torch.sigmoid(Theta)   # (K, D, D, D)

            sim_images_kn = render_sim_images_conditioned(
                vols,
                angles,
                sim_noise_std=sim_noise_std,
            )

            loss, matched_images, best_k = compute_loss(
                exp_images=exp_images,
                sim_images_kn=sim_images_kn,
                loss_type=loss_type,
                sigma=sigma,
                mmd_gamma=mmd_gamma,
            )

            if reg_l2 > 0:
                loss = loss + reg_l2 * (vols ** 2).mean()

            loss.backward()

        else:
            if loss_type in ["ed", "mmd"]:
                raise ValueError(
                    "train_batch_size is only exact for mse and ce. "
                    "For ed/mmd, batching changes the full pairwise loss."
                )

            total_loss_value = 0.0
            all_best_k = []

            for start in range(0, N, train_batch_size):
                end = min(start + train_batch_size, N)

                exp_b = exp_images[start:end]
                angles_b = angles[start:end]
                batch_n = end - start

                vols_b = torch.sigmoid(Theta)

                sim_b = render_sim_images_conditioned(
                    vols_b,
                    angles_b,
                    sim_noise_std=sim_noise_std,
                )

                loss_b, matched_b, best_k_b = compute_loss(
                    exp_images=exp_b,
                    sim_images_kn=sim_b,
                    loss_type=loss_type,
                    sigma=sigma,
                    mmd_gamma=mmd_gamma,
                )

                if reg_l2 > 0:
                    loss_b = loss_b + reg_l2 * (vols_b ** 2).mean()

                # Scale by batch_n / N so the accumulated gradient equals
                # the full average loss gradient.
                loss_b_scaled = loss_b * (batch_n / N)

                loss_b_scaled.backward()

                total_loss_value += float(loss_b_scaled.item())

                if best_k_b is not None:
                    all_best_k.append(best_k_b.detach().cpu())

                del vols_b, sim_b, loss_b, loss_b_scaled

            loss = torch.tensor(total_loss_value, device=device)

            if len(all_best_k) > 0:
                best_k = torch.cat(all_best_k, dim=0)
            else:
                best_k = None

        opt.step()

        losses.append(float(loss.item()))

        if best_k is not None:
            assignment_history.append(best_k.detach().cpu())

        if (step + 1) % 100 == 0 or step == 0:
            if best_k is not None:
                counts = torch.bincount(best_k, minlength=K).detach().cpu().tolist()
                print(
                    f"{loss_type} | step {step+1:4d}/{steps} | "
                    f"loss = {loss.item():.6f} | assignments = {counts}"
                )
            else:
                print(
                    f"{loss_type} | step {step+1:4d}/{steps} | "
                    f"loss = {loss.item():.6f}"
                )

    final_assignments = assignment_history[-1] if len(assignment_history) > 0 else None

    return {
        "protos": torch.sigmoid(Theta).detach(),
        "losses": losses,
        "final_assignments": final_assignments,
    }