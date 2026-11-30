import torch
import numpy as np
import matplotlib.pyplot as plt

from cylinder_volume import CylinderVolumeModel, random_rotation

# ======================================================
# Rendering (plot-time only)
# ======================================================

def render_simulated_images(heights, model, M_orient=8, noise_std=0.0):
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

    return torch.stack(sims), torch.tensor(proto_ids, device=device)

# ======================================================
# Hard assignments to prototypes
# ======================================================

def compute_assignments_to_prototypes(exp_images, sim_images, proto_ids, K):
    X = exp_images.view(exp_images.shape[0], -1)
    Y = sim_images.view(sim_images.shape[0], -1)
    d = torch.cdist(X, Y)

    min_per_k = []
    for k in range(K):
        dk = d[:, proto_ids == k]
        min_per_k.append(dk.min(dim=1).values)

    min_per_k = torch.stack(min_per_k, dim=1)
    return torch.argmin(min_per_k, dim=1)

# ======================================================
# Helpers
# ======================================================

def _sorted_by_height(heights):
    return np.argsort(heights.detach().cpu().numpy())

def plot_loss_curve(losses, title):
    plt.figure(figsize=(6, 4))
    plt.plot(losses, linewidth=2)
    plt.xlabel("Step")
    plt.ylabel("Loss")
    plt.title(title)
    plt.grid(alpha=0.3)
    plt.tight_layout()

# ======================================================
# Assignment plots (fixed)
# ======================================================

def plot_assignment_histogram_proto(proto_assign, learned_heights, title):
    order = _sorted_by_height(learned_heights)
    h_sorted = learned_heights.detach().cpu().numpy()[order]
    counts = torch.bincount(proto_assign, minlength=len(h_sorted)).detach().cpu().numpy()[order]

    x = np.arange(len(h_sorted))

    plt.figure(figsize=(7, 4))
    plt.bar(x, counts, alpha=0.8)
    plt.xticks(x, [f"{h:.2f}" for h in h_sorted], rotation=45)
    plt.xlabel("Prototype height (sorted)")
    plt.ylabel("# assigned experimental images")
    plt.title(title)
    plt.tight_layout()

def plot_overlay_hist_and_assignment(true_heights, learned_heights, proto_assign, title):
    order = _sorted_by_height(learned_heights)
    h_sorted = learned_heights.detach().cpu().numpy()[order]
    counts = torch.bincount(proto_assign, minlength=len(h_sorted)).detach().cpu().numpy()[order]

    fig, axes = plt.subplots(2, 1, figsize=(7, 7))

    axes[0].hist(true_heights.detach().cpu().numpy(), bins=30, alpha=0.4, color="gray")
    for h in h_sorted:
        axes[0].axvline(h, linestyle="--", linewidth=2)
    axes[0].set_title(title)
    axes[0].set_xlabel("Height")
    axes[0].set_ylabel("Count")

    x = np.arange(len(h_sorted))
    axes[1].bar(x, counts, alpha=0.8)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([f"{h:.2f}" for h in h_sorted], rotation=45)
    axes[1].set_xlabel("Prototype height (sorted)")
    axes[1].set_ylabel("# assigned")

    plt.tight_layout()

# ======================================================
# TRUE convergence: K = 2 → K_max
# ======================================================

def plot_convergence_with_assignments_by_K(
    true_heights,
    learned_heights,
    exp_images,
    model,
    M_orient=8,
    K_max_show=20,
    title_prefix="Convergence vs K",
):
    K_trained = len(learned_heights)
    K_max = min(K_trained, K_max_show)

    K_list = [k for k in range(2, K_max + 1) if k % 2 == 0 or k == K_max]

    order_full = _sorted_by_height(learned_heights)
    heights_sorted = learned_heights[order_full]

    fig, axes = plt.subplots(
        2, len(K_list),
        figsize=(4 * len(K_list), 7),
        gridspec_kw={"height_ratios": [1, 1]},
        sharey="row"
    )

    if len(K_list) == 1:
        axes = np.array([[axes[0]], [axes[1]]])

    for j, K in enumerate(K_list):
        subset = heights_sorted[:K].to(model.device)

        sim_images, proto_ids = render_simulated_images(
            subset, model, M_orient=M_orient
        )

        proto_assign = compute_assignments_to_prototypes(
            exp_images, sim_images, proto_ids, K
        )

        # Top: true distribution + K prototypes
        ax0 = axes[0, j]
        ax0.hist(true_heights.detach().cpu().numpy(), bins=30, alpha=0.4, color="gray")
        for h in subset:
            ax0.axvline(h.item(), linestyle="--", linewidth=2)
        ax0.set_title(f"{title_prefix}\nK = {K}")
        if j == 0:
            ax0.set_ylabel("Count")

        # Bottom: assignments
        counts = torch.bincount(proto_assign, minlength=K).detach().cpu().numpy()
        x = np.arange(K)

        ax1 = axes[1, j]
        ax1.bar(x, counts, alpha=0.8)
        ax1.set_xticks(x)
        ax1.set_xticklabels([f"{h.item():.2f}" for h in subset], rotation=45)
        if j == 0:
            ax1.set_ylabel("# assigned")

    plt.tight_layout()

# ======================================================
# 3D prototype visualization
# ======================================================

def plot_volume_slices(vol, title):
    v = vol.detach().cpu()
    mid = v.shape[0] // 2

    plt.figure(figsize=(9, 3))
    for i, sl in enumerate([v[mid], v[:, mid], v[:, :, mid]]):
        plt.subplot(1, 3, i + 1)
        plt.imshow(sl, cmap="viridis")
        plt.axis("off")

    plt.suptitle(title)
    plt.tight_layout(rect=[0, 0, 1, 0.9])

def plot_prototype_volumes(learned_heights, model, max_show=8, title="Prototype volumes"):
    order = _sorted_by_height(learned_heights)
    for h in learned_heights[order][:max_show]:
        vol = model.volume_from_height(h.to(model.device))
        plot_volume_slices(vol, f"{title} | h={h.item():.2f}")

# ======================================================
# Orchestrator (clean)
# ======================================================
def plot_example_exp_vs_sim(
    exp_images,
    learned_heights,
    model,
    n_examples=6,
    M_orient=1,
    noise_std=0.0,
    title="Example experimental vs simulated images",
):
    """
    Show example experimental images next to simulated images
    generated from learned prototypes.

    Row i:
      Left  = experimental image i
      Right = simulated image from prototype (i mod K)
    """

    K = len(learned_heights)
    n = min(n_examples, exp_images.shape[0])

    fig, axes = plt.subplots(n, 2, figsize=(4, 2 * n))

    if n == 1:
        axes = axes[None, :]  # make it 2D

    for i in range(n):
        # ------------------
        # Experimental image
        # ------------------
        axes[i, 0].imshow(exp_images[i].detach().cpu(), cmap="viridis")
        axes[i, 0].set_title("Experimental")
        axes[i, 0].axis("off")

        # ------------------
        # Simulated image
        # ------------------
        k = i % K
        h = learned_heights[k].to(model.device)

        vol = model.volume_from_height(h)
        R = random_rotation(model.device)
        sim_img = model.rotate_and_project(vol, R)

        if noise_std > 0:
            sim_img = sim_img + torch.randn_like(sim_img) * noise_std

        axes[i, 1].imshow(sim_img.detach().cpu(), cmap="viridis")
        axes[i, 1].set_title(f"Simulated (h={h.item():.2f})")
        axes[i, 1].axis("off")

    plt.suptitle(title)
    plt.tight_layout(rect=[0, 0, 1, 0.96])


def make_all_plots_for_method(
    *,
    method_name,
    exp_images,
    true_heights,
    learned_heights,
    losses,
    model,
):
    plot_loss_curve(losses, f"{method_name}: loss curve")

    sim_images, proto_ids = render_simulated_images(
        learned_heights, model
    )

    proto_assign = compute_assignments_to_prototypes(
        exp_images, sim_images, proto_ids, len(learned_heights)
    )

    plot_assignment_histogram_proto(
        proto_assign, learned_heights,
        f"{method_name}: assignment histogram"
    )

    plot_overlay_hist_and_assignment(
        true_heights, learned_heights, proto_assign,
        f"{method_name}: overlay + assignments"
    )

    plot_convergence_with_assignments_by_K(
        true_heights,
        learned_heights,
        exp_images,
        model,
        title_prefix=method_name
    )

    plot_prototype_volumes(
        learned_heights, model,
        title=f"{method_name}: prototype volumes"
    )

    plot_example_exp_vs_sim(
        exp_images=exp_images,
        learned_heights=learned_heights,
        model=model,
        n_examples=6,
        noise_std=0.0,
        title=f"{method_name}: example experimental vs simulated images",
    )

