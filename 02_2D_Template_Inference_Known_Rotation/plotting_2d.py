import torch
import matplotlib.pyplot as plt
import numpy as np

from synthetic_data_2d import rotate_2d, project_image
from loss import energy_distance, mmd_rbf, mixture_cross_entropy


def templates_to_signals(templates):
    """
    Convert 2D templates into zero-angle 1D projections.

    templates: (K, D, D)

    returns:
        (K, D)
    """
    return torch.stack([project_image(t) for t in templates], dim=0)


def render_sim_signals_conditioned(templates, angles):
    """
    Render each learned 2D template at all provided angles.

    templates: (K, D, D)
    angles:    (N,)

    returns:
        (K, N, D)
    """
    sims = []

    for k in range(templates.shape[0]):
        sims_k = []

        for theta in angles:
            rotated = rotate_2d(templates[k], theta)
            signal = project_image(rotated)
            sims_k.append(signal)

        sims.append(torch.stack(sims_k, dim=0))

    return torch.stack(sims, dim=0)


def flatten_sim_pool(sim_kn):
    """
    Convert (K, N, D) to (K*N, D).
    """
    K, N, D = sim_kn.shape
    return sim_kn.reshape(K * N, D)


def match_best_template_per_signal(exp_signals, sim_kn):
    """
    Same-angle nearest prototype assignment.

    exp_signals: (N, D)
    sim_kn:      (K, N, D)
    """
    K, N, D = sim_kn.shape

    X = exp_signals.reshape(N, -1)
    Y = sim_kn.reshape(K, N, -1)

    d2 = ((Y - X.unsqueeze(0)) ** 2).sum(dim=2)

    best_k = d2.argmin(dim=0)
    idx = torch.arange(N, device=exp_signals.device)

    matched = sim_kn[best_k, idx]

    return matched, best_k


def nearest_pool_signals(exp_signals, sim_pool):
    """
    Nearest neighbor from full simulated pool.

    This is only for visualization.
    """
    X = exp_signals.reshape(exp_signals.shape[0], -1)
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


def plot_true_and_learned_templates(true_templates_2d, learned_templates, method="method"):
    """
    Plot true 2D templates and learned 2D templates.
    """
    K_true = true_templates_2d.shape[0]
    K = learned_templates.shape[0]

    ncols = max(K_true, K)

    fig, axes = plt.subplots(2, ncols, figsize=(3 * ncols, 6))

    if ncols == 1:
        axes = np.array([[axes[0]], [axes[1]]])

    for j in range(ncols):
        axes[0, j].axis("off")
        axes[1, j].axis("off")

    for i in range(K_true):
        axes[0, i].imshow(true_templates_2d[i].detach().cpu(), cmap="viridis")
        axes[0, i].set_title(f"True template {i}")
        axes[0, i].axis("off")

    for k in range(K):
        axes[1, k].imshow(learned_templates[k].detach().cpu(), cmap="viridis")
        axes[1, k].set_title(f"{method} learned {k}")
        axes[1, k].axis("off")

    fig.suptitle(f"{method.upper()} True vs Learned 2D Templates")
    fig.tight_layout()

    return fig


def _ncc(x, y):
    """
    Normalized cross-correlation between two tensors.
    """
    x = x.reshape(-1).float()
    y = y.reshape(-1).float()

    x = x - x.mean()
    y = y - y.mean()

    denom = x.norm() * y.norm() + 1e-12

    return torch.dot(x, y) / denom


def plot_true_vs_learned_by_ncc(true_templates_2d, learned_templates, method="method"):
    """
    Plot NCC matrix between true 2D templates and learned 2D templates.
    """
    K_true = true_templates_2d.shape[0]
    K = learned_templates.shape[0]

    mat = torch.zeros(K_true, K)

    for i in range(K_true):
        for k in range(K):
            mat[i, k] = _ncc(true_templates_2d[i], learned_templates[k])

    fig = plt.figure(figsize=(max(4, K), max(3, K_true)))

    plt.imshow(mat.detach().cpu(), cmap="viridis", aspect="auto")
    plt.colorbar(label="NCC")
    plt.xlabel("Learned prototype index")
    plt.ylabel("True template index")
    plt.title(f"{method.upper()} NCC: True vs Learned 2D Templates")

    for i in range(K_true):
        for k in range(K):
            plt.text(
                k,
                i,
                f"{mat[i, k].item():.2f}",
                ha="center",
                va="center",
                color="white",
                fontsize=10,
            )

    plt.tight_layout()

    return fig


def plot_assignment_histogram(exp_signals, learned_templates, angles, method="mse"):
    """
    Plot post-hoc same-angle assignment histogram.
    """
    sim_kn = render_sim_signals_conditioned(learned_templates, angles)
    matched, assign = match_best_template_per_signal(exp_signals, sim_kn)

    K = learned_templates.shape[0]

    counts = torch.bincount(assign, minlength=K).detach().cpu().numpy()

    fig = plt.figure(figsize=(6, 4))

    plt.bar(np.arange(K), counts)
    plt.xlabel("Learned prototype index")
    plt.ylabel("Count")

    if method == "mse":
        plt.title(f"{method.upper()} Assignment Histogram")
    else:
        plt.title(
            f"{method.upper()} Assignment Histogram\n"
            "(nearest same-angle prototype; diagnostic only)"
        )

    plt.xticks(np.arange(K))
    plt.tight_layout()

    return fig


def plot_experimental_vs_simulated_signals(
    exp_signals,
    learned_templates,
    angles,
    method="mse",
    num_show=5,
):
    """
    Plot experimental 1D signals against simulated 1D signals.
    """
    sim_kn = render_sim_signals_conditioned(learned_templates, angles)

    if method in ["mse", "ce"]:
        matched, labels = match_best_template_per_signal(exp_signals, sim_kn)
        label_texts = [f"k={int(labels[i])}" for i in range(len(labels))]
        subtitle = "same-angle nearest prototype"
    else:
        sim_pool = flatten_sim_pool(sim_kn)
        matched, nn_idx = nearest_pool_signals(exp_signals, sim_pool)
        label_texts = [f"pool nn={int(nn_idx[i])}" for i in range(len(nn_idx))]
        subtitle = "nearest samples from full simulated pool"

    num_show = min(num_show, exp_signals.shape[0])

    fig, axes = plt.subplots(num_show, 1, figsize=(7, 2.5 * num_show))

    if num_show == 1:
        axes = [axes]

    for i in range(num_show):
        axes[i].plot(exp_signals[i].detach().cpu(), label="experimental")
        axes[i].plot(matched[i].detach().cpu(), label=f"simulated {label_texts[i]}")
        axes[i].set_title(f"Example {i}")
        axes[i].legend()

    fig.suptitle(f"{method.upper()} Experimental vs Simulated Signals\n{subtitle}")
    fig.tight_layout()

    return fig


def compute_method_diagnostic(
    exp_signals,
    learned_templates,
    angles,
    method="mse",
    sigma=1.0,
    mmd_gamma=None,
):
    """
    Compute final scalar diagnostic.
    """
    sim_kn = render_sim_signals_conditioned(learned_templates, angles)

    if method == "mse":
        matched, _ = match_best_template_per_signal(exp_signals, sim_kn)

        signal_power = (matched ** 2).mean()
        noise_power = ((exp_signals - matched) ** 2).mean()

        snr_linear = (signal_power / (noise_power + 1e-12)).item()
        snr_db = 10.0 * np.log10(snr_linear + 1e-12)

        return {
            "title": "Reconstruction SNR",
            "line1": f"SNR = {snr_db:.2f} dB",
            "line2": f"Linear = {snr_linear:.4f}",
        }

    if method == "ce":
        ce_terms = []

        for i in range(exp_signals.shape[0]):
            exp_i = exp_signals[i:i + 1]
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
            "line2": "computed using same-angle simulated signals",
        }

    sim_pool = flatten_sim_pool(sim_kn)

    if method == "ed":
        val = energy_distance(exp_signals, sim_pool).item()

        return {
            "title": "Final ED",
            "line1": f"Energy distance = {val:.6f}",
            "line2": "computed on full simulated pool",
        }

    if method == "mmd":
        val = mmd_rbf(exp_signals, sim_pool, gamma=mmd_gamma).item()

        return {
            "title": "Final MMD",
            "line1": f"MMD^2 = {val:.6f}",
            "line2": "computed on full simulated pool",
        }

    raise ValueError(f"Unknown method: {method}")
