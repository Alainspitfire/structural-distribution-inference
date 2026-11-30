import torch
import matplotlib.pyplot as plt
import numpy as np

from synthetic_data_3d import rotate_x
from loss import energy_distance, mmd_rbf, mixture_cross_entropy


def project_volume(vol):
    """
    Project 3D volume to 2D by averaging along z-axis.
    vol: (D, D, D)
    returns: (D, D)
    """
    return vol.mean(dim=0)


def volumes_to_images(vols):
    """
    Convert a batch of 3D volumes into 2D projected images at zero rotation.

    vols: (K, D, D, D)
    returns: (K, D, D)
    """
    return torch.stack([project_volume(v) for v in vols], dim=0)


def render_sim_images_conditioned(vols, angles):
    """
    Render each learned volume at all provided angles.

    vols:   (K, D, D, D)
    angles: (N,)

    returns: (K, N, D, D)
    """
    sims = []
    for k in range(vols.shape[0]):
        sims_k = []
        for theta in angles:
            v_rot = rotate_x(vols[k], theta)
            img = project_volume(v_rot)
            sims_k.append(img)
        sims.append(torch.stack(sims_k, dim=0))
    return torch.stack(sims, dim=0)


def flatten_sim_pool(sim_kn):
    K, N, D, W = sim_kn.shape
    return sim_kn.reshape(K * N, D, W)


def match_best_volume_per_image(exp_images, sim_kn):
    """
    Hard same-angle nearest match by squared error.
    """
    K, N, D, _ = sim_kn.shape
    X = exp_images.reshape(N, -1)
    Y = sim_kn.reshape(K, N, -1)

    d2 = ((Y - X.unsqueeze(0)) ** 2).sum(dim=2)
    best_k = d2.argmin(dim=0)
    idx = torch.arange(N, device=exp_images.device)
    matched = sim_kn[best_k, idx]
    return matched, best_k


def nearest_pool_images(exp_images, sim_pool):
    """
    Nearest neighbor from full simulated pool, for distribution-loss visualization only.
    """
    X = exp_images.reshape(exp_images.shape[0], -1)
    Y = sim_pool.reshape(sim_pool.shape[0], -1)

    d2 = torch.cdist(X, Y) ** 2
    nn_idx = d2.argmin(dim=1)
    matched = sim_pool[nn_idx]
    return matched, nn_idx


def plot_loss_curve(losses, title="Loss"):
    fig = plt.figure(figsize=(6, 4))
    plt.plot(losses)
    plt.title(f"{title.upper()} Loss")
    plt.xlabel("Step")
    plt.ylabel("Loss")
    plt.grid(True)
    plt.tight_layout()
    return fig


def _ncc(img1, img2):
    x = img1.reshape(-1).float()
    y = img2.reshape(-1).float()

    x = x - x.mean()
    y = y - y.mean()

    denom = x.norm() * y.norm() + 1e-12
    return torch.dot(x, y) / denom


def plot_true_and_learned_separately(true_templates, learned_templates, method="method"):
    K_true = true_templates.shape[0]
    fig1, axes1 = plt.subplots(1, K_true, figsize=(3 * K_true, 3))
    if K_true == 1:
        axes1 = [axes1]

    for i in range(K_true):
        axes1[i].imshow(true_templates[i].detach().cpu(), cmap="viridis")
        axes1[i].set_title(f"True template {i}")
        axes1[i].axis("off")

    fig1.suptitle("True 2D Template(s)")
    fig1.tight_layout()

    K = learned_templates.shape[0]
    fig2, axes2 = plt.subplots(1, K, figsize=(3 * K, 3))
    if K == 1:
        axes2 = [axes2]

    for k in range(K):
        axes2[k].imshow(learned_templates[k].detach().cpu(), cmap="viridis")
        axes2[k].set_title(f"{method} learned proj {k}")
        axes2[k].axis("off")

    fig2.suptitle(f"{method.upper()} Learned 2D Projection(s)")
    fig2.tight_layout()

    return fig1, fig2


def plot_true_vs_learned_by_ncc(true_templates, learned_templates, method="method"):
    K_true = true_templates.shape[0]
    K = learned_templates.shape[0]

    mat = torch.zeros(K_true, K)
    for i in range(K_true):
        for k in range(K):
            mat[i, k] = _ncc(true_templates[i], learned_templates[k])

    fig = plt.figure(figsize=(max(4, K), max(3, K_true)))
    plt.imshow(mat.detach().cpu(), cmap="viridis", aspect="auto")
    plt.colorbar(label="NCC")
    plt.xlabel("Learned prototype index")
    plt.ylabel("True template index")
    plt.title(f"{method.upper()} NCC: True vs Learned Projections")

    for i in range(K_true):
        for k in range(K):
            plt.text(
                k, i, f"{mat[i, k].item():.2f}",
                ha="center", va="center", color="white", fontsize=10
            )

    plt.tight_layout()
    return fig


def plot_assignment_histogram(exp_images, learned_vols, angles, method="mse", title="Assignment Histogram"):
    """
    Method-aware diagnostic.

    - mse: true same-angle hard assignments over prototypes
    - ce/ed/mmd: nearest same-angle prototype only as a rough visualization,
                 and title makes clear this is not the training objective
    """
    sim_kn = render_sim_images_conditioned(learned_vols, angles)
    matched, assign = match_best_volume_per_image(exp_images, sim_kn)
    K = learned_vols.shape[0]
    counts = torch.bincount(assign, minlength=K).detach().cpu().numpy()

    fig = plt.figure(figsize=(6, 4))
    plt.bar(np.arange(K), counts)
    plt.xlabel("Learned prototype index")
    plt.ylabel("Count")
    if method == "mse":
        plt.title(title)
    else:
        plt.title(f"{title}\n(nearest same-angle prototype; diagnostic only)")
    plt.xticks(np.arange(K))
    plt.tight_layout()
    return fig


def plot_yz_slices(vols, title=""):
    K, D, _, _ = vols.shape
    mid_x = D // 2

    fig, axes = plt.subplots(1, K, figsize=(3 * K, 3))
    if K == 1:
        axes = [axes]

    for k in range(K):
        yz_slice = vols[k, :, :, mid_x]
        axes[k].imshow(yz_slice.detach().cpu(), cmap="viridis")
        axes[k].set_title(f"YZ slice {k}")
        axes[k].axis("off")

    fig.suptitle(f"{title.upper()} Central YZ Slice(s)")
    fig.tight_layout()
    return fig


def plot_xyz_slices(true_volumes, learned_vols, method="method"):
    K_true, D, _, _ = true_volumes.shape
    K, _, _, _ = learned_vols.shape
    mid = D // 2

    nrows = K_true + K
    ncols = 3
    fig, axes = plt.subplots(nrows, ncols, figsize=(10, 3 * nrows))

    if nrows == 1:
        axes = np.array([axes])

    # true rows
    for i in range(K_true):
        vol = true_volumes[i]
        xy = vol[mid, :, :]
        xz = vol[:, mid, :]
        yz = vol[:, :, mid]

        for j, (img, title) in enumerate(zip(
            [xy, xz, yz],
            [f"True {i} XY", f"True {i} XZ", f"True {i} YZ"]
        )):
            axes[i, j].imshow(img.detach().cpu(), cmap="viridis")
            axes[i, j].set_title(title)
            axes[i, j].axis("off")

    # learned rows
    for k in range(K):
        vol = learned_vols[k]
        xy = vol[mid, :, :]
        xz = vol[:, mid, :]
        yz = vol[:, :, mid]

        row = K_true + k
        for j, (img, title) in enumerate(zip(
            [xy, xz, yz],
            [f"{method} {k} XY", f"{method} {k} XZ", f"{method} {k} YZ"]
        )):
            axes[row, j].imshow(img.detach().cpu(), cmap="viridis")
            axes[row, j].set_title(title)
            axes[row, j].axis("off")

    fig.suptitle(f"{method.upper()} 3D Central Slices")
    fig.tight_layout()
    return fig


def plot_true_and_learned_3d(
    true_volumes,
    learned_vols,
    method="method",
    threshold_true=0.5,
    threshold_learned=0.5,
    downsample=2,
):
    K_true = true_volumes.shape[0]
    K = learned_vols.shape[0]

    fig = plt.figure(figsize=(6 * (K_true + K), 6))

    # plot true volumes
    for i in range(K_true):
        true_np = true_volumes[i].detach().cpu().numpy()
        if downsample > 1:
            true_np = true_np[::downsample, ::downsample, ::downsample]
        true_mask = true_np > threshold_true

        ax = fig.add_subplot(1, K_true + K, i + 1, projection="3d")
        ax.voxels(true_mask, edgecolor="k")
        ax.set_title(f"True 3D {i}")
        ax.set_xlabel("X")
        ax.set_ylabel("Y")
        ax.set_zlabel("Z")

    # plot learned volumes
    for k in range(K):
        vol_np = learned_vols[k].detach().cpu().numpy()
        if downsample > 1:
            vol_np = vol_np[::downsample, ::downsample, ::downsample]
        learned_mask = vol_np > threshold_learned

        ax = fig.add_subplot(1, K_true + K, K_true + k + 1, projection="3d")
        ax.voxels(learned_mask, edgecolor="k")
        ax.set_title(f"{method} learned 3D {k}")
        ax.set_xlabel("X")
        ax.set_ylabel("Y")
        ax.set_zlabel("Z")

    plt.tight_layout()
    return fig

def plot_experimental_vs_simulated(exp_images, learned_vols, angles, method="mse", title="Experimental vs Simulated"):
    """
    Method-aware comparison.

    - mse: show same-angle hard matches
    - ce/ed/mmd: show nearest samples from the full simulated pool,
                 labeled as diagnostic-only nearest neighbors
    """
    sim_kn = render_sim_images_conditioned(learned_vols, angles)

    if method in ["mse", "ce"]:
        matched, labels = match_best_volume_per_image(exp_images, sim_kn)
        label_texts = [f"k={int(labels[i])}" for i in range(len(labels))]
        subtitle = "same-angle nearest prototype"
    else:
        sim_pool = flatten_sim_pool(sim_kn)
        matched, nn_idx = nearest_pool_images(exp_images, sim_pool)
        label_texts = [f"pool nn={int(nn_idx[i])}" for i in range(len(nn_idx))]
        subtitle = "nearest samples from full simulated pool"

    num_show = min(5, exp_images.shape[0])

    fig, axes = plt.subplots(2, num_show, figsize=(3 * num_show, 6))
    if num_show == 1:
        axes = np.array([[axes[0]], [axes[1]]])

    for i in range(num_show):
        axes[0, i].imshow(exp_images[i].detach().cpu(), cmap="viridis")
        axes[0, i].set_title(f"Exp {i}")
        axes[0, i].axis("off")

        axes[1, i].imshow(matched[i].detach().cpu(), cmap="viridis")
        axes[1, i].set_title(f"Sim {i}\n({label_texts[i]})")
        axes[1, i].axis("off")

    axes[0, 0].set_ylabel("Experimental", fontsize=12)
    axes[1, 0].set_ylabel("Simulated", fontsize=12)

    fig.suptitle(f"{title}\n{subtitle}")
    fig.tight_layout()
    return fig


def compute_method_diagnostic(exp_images, learned_vols, angles, method="mse", sigma=1.0, mmd_gamma=None):
    """
    Return a method-aligned scalar diagnostic for the final PDF page.

    mse -> reconstruction SNR using same-angle hard matches
    ce  -> final CE on full simulated pool
    ed  -> final ED on full simulated pool
    mmd -> final MMD on full simulated pool
    """
    sim_kn = render_sim_images_conditioned(learned_vols, angles)

    if method == "mse":
        matched, _ = match_best_volume_per_image(exp_images, sim_kn)
        signal_power = (matched ** 2).mean()
        noise_power = ((exp_images - matched) ** 2).mean()
        snr_linear = (signal_power / (noise_power + 1e-12)).item()
        snr_db = 10.0 * np.log10(snr_linear + 1e-12)
        return {
            "title": "Reconstruction SNR",
            "line1": f"SNR = {snr_db:.2f} dB",
            "line2": f"Linear = {snr_linear:.4f}",
        }

    if method == "ce":
        ce_terms = []
        for i in range(exp_images.shape[0]):
            exp_i = exp_images[i:i + 1]
            sim_i = sim_kn[:, i]

            ce_i = mixture_cross_entropy(
                exp_images=exp_i,
                sim_images=sim_i,
                sigma=sigma,
            )
            ce_terms.append(ce_i)

        val = torch.stack(ce_terms).mean().item()

        return {
            "title": "Final known-angle CE",
            "line1": f"Cross-entropy = {val:.6f}",
            "line2": "computed using same-angle simulated renders",
        }

    sim_pool = flatten_sim_pool(sim_kn)

    if method == "ed":
        val = energy_distance(exp_images, sim_pool).item()
        return {
            "title": "Final ED",
            "line1": f"Energy distance = {val:.6f}",
            "line2": "computed on full simulated pool",
        }

    if method == "mmd":
        val = mmd_rbf(exp_images, sim_pool, gamma=mmd_gamma).item()
        return {
            "title": "Final MMD",
            "line1": f"MMD^2 = {val:.6f}",
            "line2": "computed on full simulated pool",
        }

    raise ValueError(f"Unknown method: {method}")