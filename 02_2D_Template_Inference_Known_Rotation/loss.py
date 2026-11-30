import torch


def mixture_cross_entropy(exp_images, sim_images, sigma):
    """
    Cross-entropy / negative log-likelihood matching the board idea exactly:

        q(x_i) ~= (1/M) * sum_j exp( -||x_i - y_j||^2 / (2*sigma^2) )

        loss = -(1/N) * sum_i log q(x_i)

    Parameters
    ----------
    exp_images : torch.Tensor
        Experimental images, shape (N, D, D)
    sim_images : torch.Tensor
        Simulated images, shape (M, D, D)
    sigma : float
        Kernel width

    Returns
    -------
    torch.Tensor
        Scalar loss
    """
    if sigma <= 0:
        raise ValueError(f"sigma must be positive, got {sigma}")

    # Flatten images into vectors
    X = exp_images.reshape(exp_images.shape[0], -1)   # (N, P)
    Y = sim_images.reshape(sim_images.shape[0], -1)   # (M, P)

    if Y.shape[0] == 0:
        raise ValueError("sim_images must contain at least one sample")
    # Pairwise squared distances: d2[i, j] = ||x_i - y_j||^2
    d2 = (torch.cdist(X, Y) ** 2)                    # (N, M)
    sigma_t = torch.tensor(sigma, device=X.device, dtype=X.dtype)
    # log of the unnormalized Gaussian kernel
    log_kernel = -d2 / (2.0 * sigma_t**2)            # (N, M)
    # log q(x_i) = logsumexp_j(log_kernel_ij) - log(M)
    log_q = torch.logsumexp(log_kernel, dim=1) - torch.log(
        torch.tensor(Y.shape[0], device=X.device, dtype=X.dtype))
    # cross-entropy / negative average log-likelihood
    return -log_q.mean()


def _offdiag_mean(M):
    n = M.shape[0]
    return (M.sum() - torch.diagonal(M).sum()) / (n * (n - 1) + 1e-12)


def energy_distance(X, Y):
    Xf = X.view(X.shape[0], -1)
    Yf = Y.view(Y.shape[0], -1)

    d_xx = torch.cdist(Xf, Xf)
    d_yy = torch.cdist(Yf, Yf)
    d_xy = torch.cdist(Xf, Yf)

    return -_offdiag_mean(d_xx) - _offdiag_mean(d_yy) + 2.0 * d_xy.mean()


def mmd_rbf(X, Y, gamma=None):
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

    K_xx = K_xx - torch.diag(torch.diagonal(K_xx))
    K_yy = K_yy - torch.diag(torch.diagonal(K_yy))

    m = Xf.shape[0]
    n = Yf.shape[0]

    term_xx = K_xx.sum() / (m * (m - 1) + 1e-12)
    term_yy = K_yy.sum() / (n * (n - 1) + 1e-12)
    term_xy = K_xy.mean()

    return term_xx + term_yy - 2.0 * term_xy
