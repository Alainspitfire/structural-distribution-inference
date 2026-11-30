import math
import torch
import torch.nn.functional as F
def make_true_templates(D=64, device="cpu"):
    """
    Return two 3D templates.
    Shape: (2, D, D, D)
    """
    coords = torch.linspace(-1, 1, D, device=device)
    z, y, x = torch.meshgrid(coords, coords, coords, indexing="ij")

    # Template 1: wider in x, narrower in y
    a1 = 0.60
    b1 = 0.20
    h1 = 0.60
    v1 = ((((x / a1) ** 2 + (y / b1) ** 2) < 1.0) &
          (torch.abs(z) < h1 / 2)).float()

    # Template 2: pyramid
    h2 = 0.80
    base = 0.60

    z_min = -h2 / 2
    z_max = h2 / 2
    # normalized height
    t = (z - z_min) / (z_max - z_min)

    # pyramid radius shrinks as z increases
    half_width = base * (1.0 - t)

    v2 = (
            (z >= z_min) &
            (z <= z_max) &
            (torch.abs(x) <= half_width) &
            (torch.abs(y) <= half_width)
    ).float()

    return torch.stack([v1, v2], dim=0)

def project_volume(vol):
    """
    Project 3D volume to 2D by averaging along z-axis.
    Input:  (D, D, D)
    Output: (D, D)
    """
    return vol.mean(dim=0)
def rotate_x(vol, theta):
    """
    Rotate a 3D volume around x-axis by angle theta (radians).
    vol: (D, D, D)
    """
    D = vol.shape[0]
    device = vol.device
    dtype = vol.dtype

    # cache base coordinate grids so do not rebuild them every call
    if not hasattr(rotate_x, "_grid_cache"):
        rotate_x._grid_cache = {}

    key = (D, str(device), str(dtype))
    if key not in rotate_x._grid_cache:
        coords = torch.linspace(-1, 1, D, device=device, dtype=dtype)
        z, y, x = torch.meshgrid(coords, coords, coords, indexing="ij")
        rotate_x._grid_cache[key] = (x, y, z)

    x, y, z = rotate_x._grid_cache[key]

    cos_t = torch.cos(theta)
    sin_t = torch.sin(theta)
    y_rot = y * cos_t + z * sin_t
    z_rot = -y * sin_t + z * cos_t

    grid = torch.stack((x, y_rot, z_rot), dim=-1)   # (D, D, D, 3)
    grid = grid.unsqueeze(0)                         # (1, D, D, D, 3)

    vol = vol.unsqueeze(0).unsqueeze(0)              # (1, 1, D, D, D)
    rotated = F.grid_sample(
        vol,
        grid,
        mode="bilinear",
        padding_mode="zeros",
        align_corners=True,
    )
    return rotated[0, 0]
def generate_experimental_images(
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
    Generate experimental 2D images by:
      1) selecting a true 3D template
      2) rotating it
      3) projecting to 2D
      4) adding Gaussian noise
    """
    true_vols = make_true_templates(D=D, device=device)
    probs_t = torch.tensor(probs, device=device, dtype=torch.float32)
    if choices is None:
        probs_t = torch.tensor(probs, device=device, dtype=torch.float32)
        choices = torch.multinomial(probs_t, num_samples, replacement=True)
    if angles is None:
        if use_fixed_angles:
            angles = torch.linspace(0.0, math.pi, num_samples, device=device)
        else:
            angles = torch.rand(num_samples, device=device) * math.pi
    else:
        angles = angles.to(device)
    imgs = []
    for i in range(num_samples):
        v = true_vols[choices[i]]
        theta = angles[i]
        v_rot = rotate_x(v, theta)
        img = project_volume(v_rot)
        if noise_std > 0:
            img = img + torch.randn_like(img) * noise_std
        imgs.append(img)
    true_templates_2d = torch.stack([project_volume(v) for v in true_vols], dim=0)
    return (
        torch.stack(imgs, dim=0),   # (N, D, D)
        choices,                    # (N,)
        true_templates_2d,          # (K_true, D, D)
        angles,                     # (N,)
    )
def noise_std_for_target_snr(true_templates, target_snr):
    signal_power = (true_templates ** 2).mean().item()
    noise_std = (signal_power / target_snr) ** 0.5
    return noise_std
