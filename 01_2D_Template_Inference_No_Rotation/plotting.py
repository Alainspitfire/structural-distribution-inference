import numpy as np
import torch
import matplotlib.pyplot as plt

# ======================================================
# Core utilities
# ======================================================

def compute_assignments_to_prototypes(exp_images, proto_images):
    """
    Hard nearest-neighbor assignments.

    exp_images  : (N,D,D)
    proto_images: (K,D,D)

    returns
    -------
    assignments : (N,)  argmin_k ||x - proto_k||_2
    """
    X = exp_images.view(exp_images.shape[0], -1)
    P = proto_images.view(proto_images.shape[0], -1)
    d = torch.cdist(X, P)  # (N,K)
    return torch.argmin(d, dim=1)


def make_overlay_montage(true_templates, learned_protos, alpha=0.5):
    """
    Build a single image that overlays learned prototypes
    on their closest true templates.

    true_templates : (J,D,D)
    learned_protos : (K,D,D)

    returns
    -------
    montage : (D, K*D)
    """
    J = true_templates.shape[0]
    K, D, _ = learned_protos.shape

    # flatten for distance computation
    T = true_templates.view(J, -1)
    P = learned_protos.view(K, -1)

    dists = torch.cdist(P, T)          # (K,J)
    closest = torch.argmin(dists, 1)   # (K,)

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
    plt.figure(figsize=(6, 4))
    plt.plot(losses, linewidth=2)
    plt.xlabel("Step")
    plt.ylabel("Loss")
    plt.title(title)
    plt.grid(alpha=0.3)
    plt.tight_layout()


def plot_assignment_histogram(assignments, K, title):
    counts = torch.bincount(assignments, minlength=K).detach().cpu().numpy()
    x = np.arange(K)

    plt.figure(figsize=(7, 4))
    plt.bar(x, counts, alpha=0.85)
    plt.xlabel("Learned prototype")
    plt.ylabel("# assigned experimental images")
    plt.title(title)
    plt.tight_layout()


# ======================================================
# Truth-aligned visualizations
# ======================================================

def plot_true_vs_learned_overlay(
    true_templates,
    learned_protos,
    title,
):
    """
    Instead of overlay:
    - Sort learned prototypes by MSE to closest true template
    - For each, show: [true | learned] and report cross-correlation
    """
    order, best_j, best_mse = mse_to_closest(true_templates, learned_protos)

    K, D, _ = learned_protos.shape

    plt.figure(figsize=(3 * K, 6))

    for i, k in enumerate(order):
        proto = learned_protos[k]
        j = best_j[k]
        true = true_templates[j]

        cc = cross_correlation_map(proto, true).item()
        mse_val = best_mse[k].item()

        # ---- True ----
        plt.subplot(2, K, i + 1)
        plt.imshow(true.detach().cpu(), cmap="viridis")
        plt.title(f"True {j.item()}")
        plt.axis("off")

        # ---- Learned ----
        plt.subplot(2, K, K + i + 1)
        plt.imshow(proto.detach().cpu(), cmap="viridis")
        plt.title(f"Learned {k.item()}\nMSE={mse_val:.3e}\nCC={cc:.3f}")
        plt.axis("off")

    plt.suptitle(title + "\n(sorted by increasing MSE)", y=1.05)
    plt.tight_layout()



def plot_convergence_with_assignments_by_K(
    exp_images,
    true_templates,
    learned_protos,
    K_max_show=20,
    title_prefix="Convergence vs K",
):
    """
    For increasing K, show:

      Row 1: learned prototypes overlaid on true templates
      Row 2: assignment counts
    """
    K_trained = learned_protos.shape[0]
    K_max = min(K_trained, K_max_show)

    K_list = [
        k for k in range(2, K_max + 1)
        if k % 2 == 0 or k == K_max
    ]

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

        # assignments
        assignments = compute_assignments_to_prototypes(exp_images, subset)
        counts = torch.bincount(assignments, minlength=K).detach().cpu().numpy()

        # ----- top: overlay montage -----
        montage = make_overlay_montage(
            true_templates=true_templates,
            learned_protos=subset,
            alpha=0.5,
        )

        axes[0, j].imshow(montage.detach().cpu(), cmap="viridis")
        axes[0, j].axis("off")
        axes[0, j].set_title(f"{title_prefix}\nK={K}")

        # ----- bottom: assignments -----
        x = np.arange(K)
        axes[1, j].bar(x, counts, alpha=0.85)
        axes[1, j].set_xticks(x)
        axes[1, j].set_xlabel("Learned prototype")
        if j == 0:
            axes[1, j].set_ylabel("# assigned")

    plt.tight_layout()


# ======================================================
# SNR (model quality, not data SNR)
# ======================================================

def compute_snr(exp_images, proto_images):
    """
    Empirical SNR using nearest-prototype reconstruction.

    returns
    -------
    snr_linear : float
    snr_db     : float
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

def plot_true_and_learned_separately(
    true_templates,
    learned_protos,
    title_prefix="",
):
    """
    Plot true templates and learned prototypes separately.

    true_templates : (J,D,D)
    learned_protos : (K,D,D)
    """

    J, D, _ = true_templates.shape
    K = learned_protos.shape[0]

    # ----------------------------
    # True templates
    # ----------------------------
    plt.figure(figsize=(2.5 * J, 3))
    for j in range(J):
        plt.subplot(1, J, j + 1)
        plt.imshow(true_templates[j].detach().cpu(), cmap="viridis")
        plt.title(f"True {j}")
        plt.axis("off")

    plt.suptitle(f"{title_prefix} – True templates", y=1.05)
    plt.tight_layout()

    # ----------------------------
    # Learned prototypes
    # ----------------------------
    plt.figure(figsize=(2.5 * K, 3))
    for k in range(K):
        plt.subplot(1, K, k + 1)
        plt.imshow(learned_protos[k].detach().cpu(), cmap="viridis")
        plt.title(f"Learned {k}")
        plt.axis("off")

    plt.suptitle(f"{title_prefix} – Learned prototypes", y=1.05)
    plt.tight_layout()


##############################

def mse_to_closest(true_templates, learned_protos):
    """
    For each learned proto, compute MSE to the closest true template.
    Returns:
        order : (K,) indices sorting prototypes by increasing MSE
        best_j: (K,) index of closest true template for each proto
        best_mse: (K,) best MSE values
    """
    J = true_templates.shape[0]
    K = learned_protos.shape[0]

    T = true_templates.view(J, -1)
    P = learned_protos.view(K, -1)

    # (K, J) MSE matrix
    mse = ((P[:, None, :] - T[None, :, :]) ** 2).mean(dim=2)

    best_mse, best_j = torch.min(mse, dim=1)  # (K,)
    order = torch.argsort(best_mse)            # best → worst

    return order, best_j, best_mse


def cross_correlation_map(a, b):
    """
    Normalized cross-correlation between two images a, b of shape (D,D).
    Returns a single scalar correlation coefficient in [-1, 1].
    """
    a = a - a.mean()
    b = b - b.mean()

    num = (a * b).sum()
    den = torch.sqrt((a**2).sum() * (b**2).sum() + 1e-12)
    return num / den


