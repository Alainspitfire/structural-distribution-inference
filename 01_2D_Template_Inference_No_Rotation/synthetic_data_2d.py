import torch

def gaussian_blob(D, center_x, center_y, sigma, device="cpu"):
    t = torch.linspace(-1, 1, D, device=device)
    Y, X = torch.meshgrid(t, t, indexing="ij")
    return torch.exp(-((X-center_x)**2 + (Y-center_y)**2) / (2*sigma**2))

def make_true_templates(D=64, device="cpu"):
    """
    Define a small set of true prototype templates (images).
    You can change these however you want (circles, rectangles, etc.).
    """
    T1 = gaussian_blob(D, center_x=-0.25, center_y=0.0,  sigma=0.18, device=device)
    T2 = gaussian_blob(D, center_x=+0.25, center_y=0.0,  sigma=0.12, device=device)

    # normalize peak to 1
    T1 = T1 / (T1.max() + 1e-12)
    T2 = T2 / (T2.max() + 1e-12)
    return torch.stack([T1, T2], dim=0)  # (J,D,D)

def generate_experimental_images(
    num_samples=200,
    probs=(0.7, 0.3),
    noise_std=0.3,
    D=64,
    device="cpu",
):
    """
    Draw N images from a mixture of true templates + iid Gaussian noise.
    Returns exp_images (N,D,D), true_ids (N,), true_templates (J,D,D)
    """
    true_templates = make_true_templates(D=D, device=device)

    probs_t = torch.tensor(probs, device=device, dtype=torch.float32)
    choices = torch.multinomial(probs_t, num_samples, replacement=True)  # (N,)

    imgs = true_templates[choices]  # (N,D,D)
    if noise_std > 0:
        imgs = imgs + torch.randn_like(imgs) * noise_std

    return imgs, choices, true_templates


def noise_std_for_target_snr(true_templates, target_snr):
    """
    Compute noise_std such that SNR ≈ target_snr.

    true_templates : (J,D,D)
    target_snr     : scalar (linear, NOT dB)

    Returns
    -------
    noise_std : float
    """
    signal_power = (true_templates ** 2).mean().item()
    noise_std = (signal_power / target_snr) ** 0.5
    return noise_std
