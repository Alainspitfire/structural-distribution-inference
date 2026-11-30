import math
import torch
import torch.nn.functional as F

def random_rotation_matrix(device):
    rx, ry, rz = torch.rand(3, device=device) * 2 * math.pi

    cx, sx = torch.cos(rx), torch.sin(rx)
    cy, sy = torch.cos(ry), torch.sin(ry)
    cz, sz = torch.cos(rz), torch.sin(rz)

    Rx = torch.tensor([[1, 0, 0],
                       [0, cx, -sx],
                       [0, sx, cx]], device=device)
    Ry = torch.tensor([[cy, 0, sy],
                       [0, 1, 0],
                       [-sy, 0, cy]], device=device)
    Rz = torch.tensor([[cz, -sz, 0],
                       [sz,  cz, 0],
                       [0,   0,  1]], device=device)

    return Rz @ Ry @ Rx


def rotate_volume(vol, R):
    """
    vol: (D,D,D)
    returns rotated volume (D,D,D) via grid_sample
    """
    D = vol.shape[0]
    device = vol.device

    coords = torch.linspace(-1, 1, D, device=device)
    zz, yy, xx = torch.meshgrid(coords, coords, coords, indexing="ij")
    grid = torch.stack([xx, yy, zz], dim=-1)          # (D,D,D,3)

    grid_rot = (grid @ R.T).unsqueeze(0)              # (1,D,D,D,3)
    vol_in = vol.unsqueeze(0).unsqueeze(0)            # (1,1,D,D,D)

    out = F.grid_sample(vol_in, grid_rot, align_corners=True)
    return out[0, 0]


def project_volume(vol, normalize=False):
    """
    Simple projection by summing over z (dim=0).
    If normalize=True, divide by D to keep scale ~ O(1).
    """
    img = vol.sum(dim=0)
    if normalize:
        img = img / vol.shape[0]
    return img


def render_one_image_from_volume(vol, noise_std=0.0, normalize_proj=False):
    """
    vol: (D,D,D)
    returns one random-rotation projection image (D,D)
    """
    R = random_rotation_matrix(vol.device)
    v_rot = rotate_volume(vol, R)
    img = project_volume(v_rot, normalize=normalize_proj)
    if noise_std > 0:
        img = img + torch.randn_like(img) * noise_std
    return img
