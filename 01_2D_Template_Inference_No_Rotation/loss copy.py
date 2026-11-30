import torch
import numpy as np

def mixture_cross_entropy(exp_images, sim_images, sigma):
    """
    Kernel-mixture negative log-likelihood surrogate.

    exp_images : (N,D,D)
    sim_images : (S,D,D)
    sigma      : kernel width
    """
    X = exp_images.view(exp_images.shape[0], -1)  # (N,P)
    Y = sim_images.view(sim_images.shape[0], -1)  # (S,P)

    d2 = torch.cdist(X, Y) ** 2  # (N,S)
    log_q = torch.logsumexp(-d2 / (2 * sigma**2), dim=1) - np.log(Y.shape[0])
    return -log_q.mean()

def _offdiag_mean(M):
    n = M.shape[0]
    return (M.sum() - torch.diagonal(M).sum()) / (n * (n - 1) + 1e-12)

def energy_distance(X, Y):
    """
    Monte Carlo energy distance between two sets of images.
    X : (N,D,D)
    Y : (M,D,D)
    """
    Xf = X.view(X.shape[0], -1)
    Yf = Y.view(Y.shape[0], -1)

    d_xx = torch.cdist(Xf, Xf)
    d_yy = torch.cdist(Yf, Yf)
    d_xy = torch.cdist(Xf, Yf)

    return -_offdiag_mean(d_xx) - _offdiag_mean(d_yy) + 2.0 * d_xy.mean()

def mmd_rbf(X, Y, gamma=None):
    """
    MMD with RBF kernel: k(x,y)=exp(-gamma ||x-y||^2)
    X : (N,D,D)
    Y : (M,D,D)
    """
    Xf = X.view(X.shape[0], -1)
    Yf = Y.view(Y.shape[0], -1)

    d2_xx = torch.cdist(Xf, Xf) ** 2
    d2_yy = torch.cdist(Yf, Yf) ** 2
    d2_xy = torch.cdist(Xf, Yf) ** 2

    if gamma is None:
        with torch.no_grad():
            nx = min(Xf.shape[0], 256)
            ny = min(Yf.shape[0], 256)
            ix = torch.randperm(Xf.shape[0], device=Xf.device)[:nx]
            iy = torch.randperm(Yf.shape[0], device=Yf.device)[:ny]
            Z = torch.cat([Xf[ix], Yf[iy]], dim=0)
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
