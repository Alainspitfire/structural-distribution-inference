import torch

def mixture_cross_entropy(exp_images, sim_images, sigma):
    """
    Negative log-likelihood under a Gaussian mixture centered at simulated samples.
    q(x) = (1/M) sum_j exp(-||x-y_j||^2 / (2 sigma^2))
    loss = -E[log q(x)]
    """
    X = exp_images.view(exp_images.shape[0], -1)
    Y = sim_images.view(sim_images.shape[0], -1)

    d2 = torch.cdist(X, Y) ** 2
    log_q = torch.logsumexp(-d2 / (2 * sigma**2), dim=1) - torch.log(
        torch.tensor(Y.shape[0], device=Y.device, dtype=X.dtype)
    )
    return -log_q.mean()


def _offdiag_mean(M):
    n = M.shape[0]
    return (M.sum() - torch.diagonal(M).sum()) / (n * (n - 1) + 1e-12)


def energy_distance(X, Y):
    """
    ED = 2 E||X-Y|| - E||X-X'|| - E||Y-Y'||
    """
    Xf = X.view(X.shape[0], -1)
    Yf = Y.view(Y.shape[0], -1)

    d_xx = torch.cdist(Xf, Xf)
    d_yy = torch.cdist(Yf, Yf)
    d_xy = torch.cdist(Xf, Yf)

    return -_offdiag_mean(d_xx) - _offdiag_mean(d_yy) + 2.0 * d_xy.mean()


def mmd_rbf(X, Y, gamma=None):
    """
    Unbiased-ish MMD^2 with RBF kernel k(x,y)=exp(-gamma||x-y||^2).
    gamma defaults to median heuristic on combined set.
    """
    Xf = X.view(X.shape[0], -1)
    Yf = Y.view(Y.shape[0], -1)

    d2_xx = torch.cdist(Xf, Xf) ** 2
    d2_yy = torch.cdist(Yf, Yf) ** 2
    d2_xy = torch.cdist(Xf, Yf) ** 2

    if gamma is None:
        with torch.no_grad():
            Z = torch.cat([Xf, Yf], dim=0)
            d2 = torch.cdist(Z, Z) ** 2
            med = torch.median(d2[d2 > 0])
            gamma = 1.0 / (2.0 * med + 1e-12)

    K_xx = torch.exp(-gamma * d2_xx)
    K_yy = torch.exp(-gamma * d2_yy)
    K_xy = torch.exp(-gamma * d2_xy)

    # remove diagonals for unbiased within terms
    K_xx = K_xx - torch.diag(torch.diagonal(K_xx))
    K_yy = K_yy - torch.diag(torch.diagonal(K_yy))

    m = Xf.shape[0]
    n = Yf.shape[0]

    term_xx = K_xx.sum() / (m * (m - 1) + 1e-12)
    term_yy = K_yy.sum() / (n * (n - 1) + 1e-12)
    term_xy = K_xy.mean()

    return term_xx + term_yy - 2.0 * term_xy
