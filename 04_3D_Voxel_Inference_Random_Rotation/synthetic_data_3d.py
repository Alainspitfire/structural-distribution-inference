import torch
from rendering import render_one_image_from_volume, project_volume

def make_true_templates(D=64, device="cpu"):
    """
    Returns true volumes of shape (1, D, D, D).

    Lollipop:
      - tilted cylindrical bar
      - elliptical sphere head
    """

    coords = torch.linspace(-1, 1, D, device=device)
    z, y, x = torch.meshgrid(coords, coords, coords, indexing="ij")

    # --------------------------------------------------
    # 1) Tilted cylinder (bar)
    # --------------------------------------------------

    # Cylinder direction vector (tilted)
    direction = torch.tensor([0.3, 0.0, 1.0], device=device)
    direction = direction / torch.norm(direction)

    # Project each voxel onto direction
    # signed distance along bar axis
    t = x * direction[0] + y * direction[1] + z * direction[2]

    # Closest point on axis
    x_axis = t * direction[0]
    y_axis = t * direction[1]
    z_axis = t * direction[2]

    # Distance from axis
    radial_dist = torch.sqrt((x - x_axis)**2 +
                             (y - y_axis)**2 +
                             (z - z_axis)**2)

    r_cyl = 0.18
    h_cyl = 1.0

    cyl = ((radial_dist < r_cyl) &
           (torch.abs(t) < h_cyl / 2)).float()

    # --------------------------------------------------
    # 2) Elliptical sphere (head)
    # --------------------------------------------------

    # Place head at top of bar
    head_center = direction * (h_cyl / 2 + 0.15)

    # Elliptical radii (break symmetry!)
    rx = 0.35
    ry = 0.25
    rz = 0.45

    sph = (
        ((x - head_center[0]) / rx)**2 +
        ((y - head_center[1]) / ry)**2 +
        ((z - head_center[2]) / rz)**2
    ) < 1.0

    sph = sph.float()

    # --------------------------------------------------
    # Union
    # --------------------------------------------------

    v_lollipop = torch.clamp(cyl + sph, 0.0, 1.0)

    return torch.stack([v_lollipop], dim=0)


def generate_experimental_images(
    num_samples=200,
    probs=(0.7, 0.2, 0.1),
    noise_std=0.3,
    D=64,
    device="cpu",
    normalize_proj=False,
):
    """
    Generates experimental images by sampling a true volume index according to probs,
    then applying random rotation -> projection -> noise.
    Returns:
      exp_images: (N,D,D)
      choices:    (N,) long, true template id per sample
      true_templates_2d: (J,D,D) projections of the true volumes (for plotting)
    """
    true_vols = make_true_templates(D=D, device=device)   # (J,D,D,D)
    J = true_vols.shape[0]

    probs_t = torch.tensor(probs, device=device, dtype=torch.float)
    if probs_t.numel() != J:
        raise ValueError(f"probs has length {probs_t.numel()} but J={J} templates exist.")
    probs_t = probs_t / probs_t.sum()

    choices = torch.multinomial(probs_t, num_samples=num_samples, replacement=True)  # (N,)

    imgs = []
    for i in range(num_samples):
        v = true_vols[choices[i]]
        img = render_one_image_from_volume(v, noise_std=noise_std, normalize_proj=normalize_proj)
        imgs.append(img)

    exp_images = torch.stack(imgs, dim=0)

    # projections of each true volume for plotting / SNR computations
    true_templates_2d = torch.stack(
        [project_volume(true_vols[j], normalize=normalize_proj) for j in range(J)],
        dim=0
    )  # (J,D,D)

    return exp_images, choices, true_templates_2d


def noise_std_for_target_snr(true_templates_2d, target_snr):
    """
    target_snr is linear SNR = signal_power / noise_power
    We use mean power over all pixels in true_templates_2d.
    """
    signal_power = (true_templates_2d ** 2).mean().item()
    noise_std = (signal_power / target_snr) ** 0.5
    return noise_std
