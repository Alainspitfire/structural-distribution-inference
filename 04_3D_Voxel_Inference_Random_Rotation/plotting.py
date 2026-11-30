import numpy as np
import torch
import matplotlib.pyplot as plt

# ======================================================
# Core utilities
# ======================================================

def mse(a, b):
    """Mean squared error between two images (D,D)."""
    return ((a - b) ** 2).mean()

def normalized_cross_correlation(a, b, eps=1e-12):
    """
    NCC(a, b) = <(a-mean(a)), (b-mean(b))> / (||a-mean(a)|| * ||b-mean(b)||)
    Returns scalar in [-1, 1].
    """
    a0 = a - a.mean()
    b0 = b - b.mean()
    num = (a0 * b0).sum()
    den = torch.sqrt((a0**2).sum() * (b0**2).sum()) + eps
    return (num / den)

def volumes_to_images(vols, normalize_proj=False):
    """
    vols : (K, D, D, D) -> images : (K, D, D)
    Projection by summing over z. Optionally normalize by D.
    """
    imgs = vols.sum(dim=1)
    if normalize_proj:
        imgs = imgs / vols.shape[1]
    return imgs

def sort_protos_by_mse_to_truth(true_templates, learned_protos):
    """
    true_templates : (J, D, D)
    learned_protos : (K, D, D)

    Returns:
      order        : (K,) indices sorting protos by increasing MSE to closest true
      closest_true : (K,) which true template each proto matches best
      best_mse     : (K,) the corresponding MSE values
    """
    J = true_templates.shape[0]
    K = learned_protos.shape[0]

    T = true_templates.view(J, -1)
    P = learned_protos.view(K, -1)

    d2 = (P[:, None, :] - T[None, :, :]) ** 2
    mse_kj = d2.mean(dim=2)  # (K, J)

    best_mse, closest = torch.min(mse_kj, dim=1)
    order = torch.argsort(best_mse)

    return order, closest, best_mse

def compute_assignments_to_prototypes(exp_images, proto_images):
    """
    Hard nearest-neighbor assignments.

    exp_images  : (N,D,D)
    proto_images: (K,D,D)
    returns: (N,) argmin_k ||x - proto_k||
    """
    X = exp_images.view(exp_images.shape[0], -1)
    P = proto_images.view(proto_images.shape[0], -1)
    d = torch.cdist(X, P)  # (N,K)
    return torch.argmin(d, dim=1)

def make_overlay_montage(true_templates, learned_protos, alpha=0.5):
    """
    Build a single image that overlays learned prototypes
    on their closest true templates.

    returns montage : (D, K*D)
    """
    J = true_templates.shape[0]
    K, D, _ = learned_protos.shape

    T = true_templates.view(J, -1)
    P = learned_protos.view(K, -1)

    dists = torch.cdist(P, T)        # (K,J)
    closest = torch.argmin(dists, 1) # (K,)

    overlays = []
    for k in range(K):
        j = closest[k]
        bg = true_templates[j]
        fg = learned_protos[k]
        overlay = (1 - alpha) * bg + alpha * fg
        overlays.append(overlay)

    return torch.cat(overlays, dim=1)

# ======================================================
# Basic plots
# ======================================================

def plot_loss_curve(losses, title):
    fig = plt.figure(figsize=(6, 4))
    plt.plot(losses, linewidth=2)
    plt.xlabel("Step")
    plt.ylabel("Loss")
    plt.title(title)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    return fig

def plot_assignment_histogram(assignments, K, title):
    counts = torch.bincount(assignments, minlength=K).detach().cpu().numpy()
    x = np.arange(K)

    fig = plt.figure(figsize=(7, 4))
    plt.bar(x, counts, alpha=0.85)
    plt.xlabel("Learned prototype")
    plt.ylabel("# assigned experimental images")
    plt.title(title)
    plt.tight_layout()
    return fig

# ======================================================
# Truth-aligned visualizations
# ======================================================

def plot_true_vs_learned_overlay(true_templates, learned_protos, title, alpha=0.5):
    montage = make_overlay_montage(true_templates, learned_protos, alpha=alpha)

    fig = plt.figure(figsize=(2.2 * learned_protos.shape[0], 3))
    plt.imshow(montage.detach().cpu(), cmap="viridis")
    plt.axis("off")
    plt.title(title)
    plt.tight_layout()
    return fig

def plot_convergence_with_assignments_by_K(
    exp_images,
    true_templates,
    learned_protos,
    K_max_show=20,
    title_prefix="Convergence vs K",
):
    K_trained = learned_protos.shape[0]
    K_max = min(K_trained, K_max_show)

    K_list = [k for k in range(2, K_max + 1) if k % 2 == 0 or k == K_max]

    fig, axes = plt.subplots(
        2, len(K_list),
        figsize=(4 * len(K_list), 7),
        gridspec_kw={"height_ratios": [1.2, 1.0]},
        sharey="row",
    )

    if len(K_list) == 1:
        axes = np.array([[axes[0]], [axes[1]]])

    for j, K in enumerate(K_list):
        subset = learned_protos[:K]

        assignments = compute_assignments_to_prototypes(exp_images, subset)
        counts = torch.bincount(assignments, minlength=K).detach().cpu().numpy()

        montage = make_overlay_montage(true_templates, subset, alpha=0.5)

        axes[0, j].imshow(montage.detach().cpu(), cmap="viridis")
        axes[0, j].axis("off")
        axes[0, j].set_title(f"{title_prefix}\nK={K}")

        x = np.arange(K)
        axes[1, j].bar(x, counts, alpha=0.85)
        axes[1, j].set_xticks(x)
        axes[1, j].set_xlabel("Learned prototype")
        if j == 0:
            axes[1, j].set_ylabel("# assigned")

    plt.tight_layout()
    return fig

# ======================================================
# SNR (model quality)
# ======================================================

def compute_snr(exp_images, proto_images):
    """
    Empirical SNR using nearest-prototype reconstruction.
    """
    X = exp_images.view(exp_images.shape[0], -1)
    P = proto_images.view(proto_images.shape[0], -1)
    assignments = torch.argmin(torch.cdist(X, P), dim=1)

    signal = proto_images[assignments]
    noise = exp_images - signal

    signal_power = (signal ** 2).mean()
    noise_power = (noise ** 2).mean()

    snr_linear = (signal_power / (noise_power + 1e-12)).item()
    snr_db = 10.0 * np.log10(snr_linear + 1e-12)

    return snr_linear, snr_db

def plot_true_and_learned_separately(true_templates, learned_protos, title_prefix=""):
    J, D, _ = true_templates.shape
    K = learned_protos.shape[0]

    fig1 = plt.figure(figsize=(2.5 * J, 3))
    for j in range(J):
        plt.subplot(1, J, j + 1)
        plt.imshow(true_templates[j].detach().cpu(), cmap="viridis")
        plt.title(f"True {j}")
        plt.axis("off")
    plt.suptitle(f"{title_prefix} – True templates", y=1.05)
    plt.tight_layout()

    fig2 = plt.figure(figsize=(2.5 * K, 3))
    for k in range(K):
        plt.subplot(1, K, k + 1)
        plt.imshow(learned_protos[k].detach().cpu(), cmap="viridis")
        plt.title(f"Learned {k}")
        plt.axis("off")
    plt.suptitle(f"{title_prefix} – Learned prototypes", y=1.05)
    plt.tight_layout()

    return fig1, fig2

def plot_true_vs_learned_by_ncc(true_templates, learned_protos, title):
    order, closest, best_mse = sort_protos_by_mse_to_truth(true_templates, learned_protos)

    K, D, _ = learned_protos.shape

    fig = plt.figure(figsize=(3.0 * K, 6))
    for i, k in enumerate(order.tolist()):
        j = int(closest[k].item())
        proto = learned_protos[k]
        true  = true_templates[j]

        ncc = normalized_cross_correlation(proto, true).item()
        m   = best_mse[k].item()

        ax1 = plt.subplot(2, K, i + 1)
        ax1.imshow(true.detach().cpu(), cmap="viridis")
        ax1.set_title(f"True {j}")
        ax1.axis("off")

        ax2 = plt.subplot(2, K, K + i + 1)
        ax2.imshow(proto.detach().cpu(), cmap="viridis")
        ax2.set_title(f"Proto {k}\nNCC={ncc:.3f}\nMSE={m:.3e}")
        ax2.axis("off")

    plt.suptitle(title, y=1.02)
    plt.tight_layout()
    return fig
