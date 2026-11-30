import torch

from loss import mixture_cross_entropy
from synthetic_data_3d import rotate_x


def project_volume(vol):
    return vol.mean(dim=0)


def main():
    torch.manual_seed(0)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    D = 16
    sigma = 0.7

    # one learnable volume parameter
    Theta = torch.randn(1, D, D, D, device=device, requires_grad=True)

    # learned volume
    vol = torch.sigmoid(Theta[0])

    # one fixed angle only
    angle = torch.tensor(0.4, device=device)

    # one simulated image from the learned volume
    sim_img = project_volume(rotate_x(vol, angle)).unsqueeze(0)   # (1, D, D)

    # one fixed target image, also clean
    with torch.no_grad():
        true_theta = torch.randn(D, D, D, device=device)
        true_vol = torch.sigmoid(true_theta)
        exp_img = project_volume(rotate_x(true_vol, angle)).unsqueeze(0)  # (1, D, D)

    # losses
    ce = mixture_cross_entropy(exp_img, sim_img, sigma)
    mse = ((exp_img - sim_img) ** 2).mean()

    print("CE =", ce.item())
    print("MSE =", mse.item())
    print("2*sigma^2*CE =", (2 * sigma**2 * ce/(D*D)).item())
    print("difference =", abs((2 * sigma**2 * ce/(D*D) - mse).item()))

    # gradients wrt Theta
    g_ce = torch.autograd.grad(ce, Theta, retain_graph=True)[0]
    g_mse = torch.autograd.grad(mse, Theta)[0]

    lhs = 2 * sigma**2 * g_ce/(D*D)
    rhs = g_mse

    max_abs_diff = (lhs - rhs).abs().max().item()
    mean_abs_diff = (lhs - rhs).abs().mean().item()

    cos = torch.dot(lhs.reshape(-1), rhs.reshape(-1)) / (
        lhs.norm() * rhs.norm() + 1e-12
    )

    print("grad max abs diff =", max_abs_diff)
    print("grad mean abs diff =", mean_abs_diff)
    print("grad cosine similarity =", cos.item())

    assert torch.allclose(2 * sigma**2 * ce/(D*D), mse, atol=1e-5, rtol=1e-5)
    assert torch.allclose(lhs, rhs, atol=1e-5, rtol=1e-5)

    print("Sanity check passed.")


if __name__ == "__main__":
    main()
