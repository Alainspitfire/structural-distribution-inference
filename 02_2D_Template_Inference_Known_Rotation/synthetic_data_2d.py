import torch
import math
from torch.nn import functional as F


def make_true_templates(D=64, device="cpu"):
    coords = torch.linspace(-1, 1, D, device=device)
    y, x = torch.meshgrid(coords, coords, indexing="ij")

    # Rectangle
    rectangle = (
        (torch.abs(x) < 0.65) &
        (torch.abs(y) < 0.25)
    ).float()

    # Obtuse triangle
    # Vertices:
    # A = (-0.75, -0.45)
    # B = ( 0.75, -0.45)
    # C = (-0.25,  0.35)
    triangle = (
        (y >= -0.45) &              # above bottom edge AB
        (y <= -0.8 * x + 0.15) &    # below edge BC
        (y <=  1.6 * x + 0.75)      # below edge AC
    ).float()

    return torch.stack([rectangle, triangle], dim=0)


def rotate_2d(img, theta):
    """
    Rotate a 2D image by angle theta.

    img:   (D, D)
    theta: scalar angle in radians
    """
    D = img.shape[0]
    device = img.device
    dtype = img.dtype

    cos_t = torch.cos(theta)
    sin_t = torch.sin(theta)

    affine = torch.zeros(1, 2, 3, device=device, dtype=dtype)

    # Rotation matrix:
    # [ cos(theta)  -sin(theta)   0 ]
    # [ sin(theta)   cos(theta)   0 ]
    affine[0, 0, 0] = cos_t
    affine[0, 0, 1] = -sin_t
    affine[0, 1, 0] = sin_t
    affine[0, 1, 1] = cos_t

    grid = F.affine_grid(
        affine,
        size=(1, 1, D, D),
        align_corners=True,
    )

    img_batched = img.unsqueeze(0).unsqueeze(0)

    rotated = F.grid_sample(
        img_batched,
        grid,
        mode="bilinear",
        padding_mode="zeros",
        align_corners=True,
    )

    return rotated[0, 0]


def project_image(img):
    """
    Project a 2D image to a 1D signal.

    img:    (D, D)
    output: (D,)
    """
    return img.mean(dim=0)


def generate_experimental_signals(
    num_samples=200,
    probs=(1.0,),
    noise_std=0.3,
    D=64,
    device="cpu",
    use_fixed_angles=True,
    choices=None,
    angles=None,
):
    """
    Generate experimental 1D signals by:
      1. selecting a true 2D template
      2. rotating it
      3. projecting it to 1D
      4. adding Gaussian noise
    """
    true_templates = make_true_templates(D=D, device=device)

    probs_t = torch.tensor(probs, device=device, dtype=torch.float32)

    if choices is None:
        choices = torch.multinomial(
            probs_t,
            num_samples,
            replacement=True,
        )
    else:
        choices = choices.to(device)

    if angles is None:
        if use_fixed_angles:
            angles = torch.linspace(0.0, math.pi, num_samples, device=device)
        else:
            angles = torch.rand(num_samples, device=device) * math.pi
    else:
        angles = angles.to(device)

    signals = []

    for i in range(num_samples):
        template = true_templates[choices[i]]
        theta = angles[i]

        rotated = rotate_2d(template, theta)
        signal = project_image(rotated)

        if noise_std > 0:
            signal = signal + torch.randn_like(signal) * noise_std

        signals.append(signal)

    true_signals_1d = torch.stack(
        [project_image(t) for t in true_templates],
        dim=0,
    )

    return (
        torch.stack(signals, dim=0),  # (N, D)
        choices,                      # (N,)
        true_signals_1d,              # (2, D)
        true_templates,               # (2, D, D)
        angles,                       # (N,)
    )


def noise_std_for_target_snr(true_signals, target_snr):
    """
    Compute Gaussian noise std from target linear SNR.
    """
    signal_power = (true_signals ** 2).mean().item()
    noise_std = (signal_power / target_snr) ** 0.5
    return noise_std
