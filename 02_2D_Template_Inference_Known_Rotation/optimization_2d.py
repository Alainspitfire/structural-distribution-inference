import torch

from loss import mixture_cross_entropy, energy_distance, mmd_rbf
from synthetic_data_2d import rotate_2d, project_image


def render_sim_signals_conditioned(templates, angles, sim_noise_std=0.0):
    """
    Render each learned 2D template at the same angles used by experimental signals.

    Parameters
    ----------
    templates : torch.Tensor
        Learned 2D templates, shape (K, D, D)

    angles : torch.Tensor
        Angles, shape (N,)

    sim_noise_std : float
        Optional noise added to simulated signals.

    Returns
    -------
    sim_signals_kn : torch.Tensor
        Shape (K, N, D)
    """
    K = templates.shape[0]
    N = angles.shape[0]

    sims = []

    for k in range(K):
        sims_k = []

        for i in range(N):
            theta = angles[i]

            rotated = rotate_2d(templates[k], theta)
            signal = project_image(rotated)

            if sim_noise_std > 0:
                signal = signal + torch.randn_like(signal) * sim_noise_std

            sims_k.append(signal)

        sims.append(torch.stack(sims_k, dim=0))

    return torch.stack(sims, dim=0)


def match_best_template_per_signal(exp_signals, sim_signals_kn):
    """
    Hard same-angle nearest match by squared error.

    Parameters
    ----------
    exp_signals : torch.Tensor
        Experimental 1D signals, shape (N, D)

    sim_signals_kn : torch.Tensor
        Simulated 1D signals, shape (K, N, D)

    Returns
    -------
    matched_signals : torch.Tensor
        Best matched simulated signal for each experimental signal, shape (N, D)

    best_k : torch.Tensor
        Best learned prototype index for each experimental signal, shape (N,)
    """
    K, N, D = sim_signals_kn.shape

    X = exp_signals.reshape(N, -1)          # (N, D)
    Y = sim_signals_kn.reshape(K, N, -1)    # (K, N, D)

    d2 = ((Y - X.unsqueeze(0)) ** 2).sum(dim=2)  # (K, N)

    best_k = d2.argmin(dim=0)                    # (N,)
    idx = torch.arange(N, device=exp_signals.device)

    matched_signals = sim_signals_kn[best_k, idx]  # (N, D)

    return matched_signals, best_k


def flatten_sim_pool(sim_signals_kn):
    """
    Convert simulated signals from shape:

        (K, N, D)

    to:

        (K*N, D)

    This is used for ED and MMD.
    """
    K, N, D = sim_signals_kn.shape
    return sim_signals_kn.reshape(K * N, D)


def compute_loss(
    exp_signals,
    sim_signals_kn,
    loss_type,
    sigma=0.3,
    mmd_gamma=None,
):
    """
    Route to the selected loss.

    mse:
        Uses hard same-angle nearest prototype matching.

    ce:
        Uses known-angle mixture cross entropy.
        For each experimental signal i, compare it to K simulated signals
        generated at the same angle i.

    ed:
        Uses full simulated pool.

    mmd:
        Uses full simulated pool.
    """
    if loss_type == "mse":
        matched_signals, best_k = match_best_template_per_signal(
            exp_signals,
            sim_signals_kn,
        )

        loss = ((exp_signals - matched_signals) ** 2).mean()

        return loss, matched_signals, best_k

    if loss_type == "ce":
        ce_terms = []

        for i in range(exp_signals.shape[0]):
            exp_i = exp_signals[i:i + 1]      # (1, D)
            sim_i = sim_signals_kn[:, i]      # (K, D)

            ce_i = mixture_cross_entropy(
                exp_images=exp_i,
                sim_images=sim_i,
                sigma=sigma,
            )

            ce_terms.append(ce_i)

        loss = torch.stack(ce_terms).mean()

        return loss, None, None

    sim_pool = flatten_sim_pool(sim_signals_kn)

    if loss_type == "ed":
        loss = energy_distance(exp_signals, sim_pool)
        return loss, None, None

    if loss_type == "mmd":
        loss = mmd_rbf(exp_signals, sim_pool, gamma=mmd_gamma)
        return loss, None, None

    raise ValueError(f"Unknown loss_type: {loss_type}")


def fit_templates(
    exp_signals,
    loss_type="mse",
    K=1,
    steps=800,
    lr=1e-2,
    sigma=0.3,
    mmd_gamma=None,
    sim_noise_std=0.0,
    device="cpu",
    reg_l2=0.0,
    angles=None,
    init_templates=None,
):
    """
    Learn K 2D prototype templates from experimental 1D signals.

    Parameters
    ----------
    exp_signals : torch.Tensor
        Experimental 1D signals, shape (N, D)

    loss_type : str
        One of: "mse", "ce", "ed", "mmd"

    K : int
        Number of learned 2D prototypes.

    steps : int
        Number of optimization steps.

    lr : float
        Learning rate.

    sigma : float
        Kernel width for CE.

    angles : torch.Tensor
        Known rotation angles, shape (N,)

    init_templates : torch.Tensor or None
        If provided, initialize learned templates from true templates.
        Shape should be at least (K, D, D).

    Returns
    -------
    dict with:
        protos: learned 2D templates, shape (K, D, D)
        losses: loss curve
        final_assignments: final hard assignments for MSE, otherwise None
    """
    exp_signals = exp_signals.to(device)

    if angles is None:
        raise ValueError("angles must be provided")

    angles = angles.to(device)

    N, D = exp_signals.shape

    # ============================================================
    # Initialize learnable templates
    # ============================================================
    if init_templates is None:
        # Random initialization.
        # Shape is now (K, D, D), not (K, D, D, D).
        Theta = torch.nn.Parameter(
            -4.0 + torch.randn(K, D, D, device=device) * 0.5
        )
    else:
        init_templates = init_templates.to(device)

        if init_templates.shape[0] < K:
            raise ValueError(
                f"init_templates has {init_templates.shape[0]} templates, "
                f"but K={K}. Need at least K templates."
            )

        init_templates = init_templates[:K]

        eps = 1e-4
        init_templates = init_templates.clamp(eps, 1.0 - eps)

        init_theta = torch.log(init_templates / (1.0 - init_templates))
        Theta = torch.nn.Parameter(init_theta.clone())

    opt = torch.optim.Adam([Theta], lr=lr)

    losses = []
    assignment_history = []

    # ============================================================
    # Optimization loop
    # ============================================================
    for step in range(steps):
        opt.zero_grad()

        # Convert unconstrained parameters to image intensities in (0, 1).
        templates = torch.sigmoid(Theta)  # (K, D, D)

        sim_signals_kn = render_sim_signals_conditioned(
            templates,
            angles,
            sim_noise_std=sim_noise_std,
        )

        loss, matched_signals, best_k = compute_loss(
            exp_signals=exp_signals,
            sim_signals_kn=sim_signals_kn,
            loss_type=loss_type,
            sigma=sigma,
            mmd_gamma=mmd_gamma,
        )

        if reg_l2 > 0:
            loss = loss + reg_l2 * (templates ** 2).mean()

        loss.backward()
        opt.step()

        losses.append(float(loss.item()))

        if best_k is not None:
            assignment_history.append(best_k.detach().cpu())

        if (step + 1) % 100 == 0 or step == 0:
            if best_k is not None:
                counts = torch.bincount(best_k, minlength=K).detach().cpu().tolist()

                print(
                    f"{loss_type} | step {step + 1:4d}/{steps} | "
                    f"loss = {loss.item():.6f} | assignments = {counts}"
                )
            else:
                print(
                    f"{loss_type} | step {step + 1:4d}/{steps} | "
                    f"loss = {loss.item():.6f}"
                )

    final_assignments = (
        assignment_history[-1]
        if len(assignment_history) > 0
        else None
    )

    return {
        "protos": torch.sigmoid(Theta).detach(),
        "losses": losses,
        "final_assignments": final_assignments,
    }
