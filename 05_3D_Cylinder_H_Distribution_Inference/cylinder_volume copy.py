import math
import torch
import torch.nn.functional as F


def random_rotation(device):
    """
    Sample a random rotation matrix from Euler angles.
    Note: not perfectly uniform over SO(3), but fine for toy experiments.
    """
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
                       [sz, cz, 0],
                       [0, 0, 1]], device=device)

    return Rz @ Ry @ Rx


class CylinderVolumeModel:
    """
    3D cylinder volume on a voxel grid. Height varies, radius fixed.

    use a sharp sigmoid boundary controlled by beta:
    inside ~1, outside ~0, but still differentiable.
    """

    def __init__(self, D=64, S=4.0, radius=1.0, beta=200.0, device="cpu"):
        self.D = int(D)
        self.S = float(S)
        self.radius = float(radius)
        self.beta = float(beta)
        self.device = device

        ticks = torch.linspace(-self.S, self.S, self.D, device=device)
        Z, Y, X = torch.meshgrid(ticks, ticks, ticks, indexing="ij")
        self.X = X
        self.Y = Y
        self.Z = Z

    def volume_from_height(self, h):
        """
        Construct a soft (sharp) cylinder occupancy volume.

        h : scalar tensor
        returns vol : (D,D,D) with values in (0,1)
        """
        half = h / 2.0
        rho = torch.sqrt(self.X**2 + self.Y**2)

        radial_logits = self.beta * (self.radius - rho)
        axial_logits = self.beta * (half - torch.abs(self.Z))

        radial = torch.sigmoid(radial_logits)
        axial = torch.sigmoid(axial_logits)

        return radial * axial

    def rotate_volume(self, vol, R):
        """
        Rotate a 3D volume using grid_sample (differentiable).
        vol: (D,D,D)
        R: (3,3)
        returns: (D,D,D)
        """
        vol5 = vol[None, None]  # (1,1,D,D,D)

        A = torch.zeros((1, 3, 4), device=vol.device)
        A[0, :, :3] = R

        grid = F.affine_grid(A, vol5.shape, align_corners=True)
        vol_rot = F.grid_sample(vol5, grid, mode="bilinear", padding_mode="zeros", align_corners=True)
        return vol_rot[0, 0]

    def project(self, vol_rot):
        """
        Project a rotated volume to 2D by integrating along z (dim=0).
        vol_rot: (D,D,D)
        returns img: (D,D)
        """
        return vol_rot.sum(dim=0)

    def rotate_and_project(self, vol, R):
        """
        Convenience: rotate then project.
        """
        return self.project(self.rotate_volume(vol, R))

