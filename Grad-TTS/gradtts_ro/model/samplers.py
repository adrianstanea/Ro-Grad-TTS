"""Fast samplers for the Grad-TTS decoder, inference only (G1: docs/collab/contract/S5-G1-brief.md; research/35 §3).

The decoder's reverse process is the VP diffusion of ``Y = X - mu`` with Grad-TTS's linear beta(t)
(``beta_min``, ``beta_max``): ``X_t = a_t X_0 + (1 - a_t) mu + sigma_t eps`` with ``log a_t = -beta_min t / 2 -
(beta_max - beta_min) t^2 / 4`` and ``sigma_t^2 = 1 - a_t^2`` (``diffusion.get_noise``), so ``Y_t = a_t Y_0 + sigma_t
eps`` is a standard continuous VP process and the U-Net's score of ``X_t`` is the score of ``Y_t``. Every solver here
starts from ``Y_T = (z - mu) * mask``, the terminal sample ``GradTTS.forward`` builds for Euler (``z = mu + eps /
temperature``, eps from the item generator), integrates from ``T_START`` = 1 to ``T_END`` = 1e-3 (the brief's
"Additions" 2: no extra denoising step), and returns ``(mu + Y) * mask``:

- ``dpmpp_2m``, ``dpmpp_3m``: DPM-Solver++ multistep, orders 2 and 3 (Lu et al., arXiv:2211.01095), ported from
  LuChengTHU/dpm-solver ``dpm_solver_pytorch.py`` at commit ``52bc3fbcd5de56d60917b826b15d2b69460fc2fa``
  (https://github.com/LuChengTHU/dpm-solver/blob/52bc3fbcd5de56d60917b826b15d2b69460fc2fa/dpm_solver_pytorch.py,
  MIT, Copyright (c) 2022 Cheng Lu): ``NoiseScheduleVP('linear')`` with ``continuous_beta_0/1`` = the model's
  ``beta_min/max``; ``DPM_Solver(algorithm_type="dpmsolver++")`` without correcting functions;
  ``sample(method='multistep', skip_type='time_uniform', lower_order_final=True, solver_type='dpmsolver',
  denoise_to_zero=False)``, the upstream defaults. The U-Net's score ``s`` becomes the noise prediction
  ``eps_hat = -sigma_t s`` (Grad-TTS trains ``s sigma_t`` to equal ``-eps``, ``Diffusion.loss_t``), and the data
  prediction is upstream's ``(Y - sigma_t eps_hat) / a_t``. NFE = steps (the last model value isn't evaluated).
- ``ml_sde``: the maximum-likelihood SDE solver of Popov et al., "Diffusion-Based Voice Conversion with Fast
  Maximum Likelihood Sampling Scheme" (arXiv:2109.13821), as Speech-Backbones implements it in
  ``DiffVC/model/diffusion.py`` ``Diffusion.reverse_diffusion(mode='ml')`` at commit
  ``7782c7a223dd25df47b4538698ee9756774e2924``
  (https://github.com/huawei-noah/Speech-Backbones/blob/7782c7a223dd25df47b4538698ee9756774e2924/DiffVC/model/diffusion.py,
  MIT, Copyright (C) 2022 Huawei Technologies Co., Ltd.): the same update and python-float coefficients, written in
  ``Y`` (DiffVC's ``mean - xt`` is ``-Y``), with ``h = (T_START - T_END) / nfe`` instead of DiffVC's ``1 / nfe`` so
  the range is the DPM-Solver one. Its per-step noise comes from the caller's ``draw_noise`` (the backend: the
  item's generator, after the terminal noise), so it never touches the global RNG.

Everything runs in the dtype of ``Y`` (fp32 in the model; tests/test_g1.py also runs the toy in fp64).
"""

import math

import torch

DPM_SOLVER_COMMIT = "52bc3fbcd5de56d60917b826b15d2b69460fc2fa"  # LuChengTHU/dpm-solver, verified 2026-12-06
SPEECH_BACKBONES_COMMIT = "7782c7a223dd25df47b4538698ee9756774e2924"  # huawei-noah/Speech-Backbones, DiffVC/
T_START, T_END = 1.0, 1e-3
DPM_ORDERS = {"dpmpp_2m": 2, "dpmpp_3m": 3}
SOLVERS = frozenset({"ml_sde", *DPM_ORDERS})  # Diffusion.forward runs "euler" (upstream) itself, these through sample


def min_nfe(solver: str) -> int:
    """The least NFE ``solver`` runs with: a multistep solver's order, else 1."""
    return DPM_ORDERS.get(solver, 1)


class LinearVP:
    """dpm-solver ``NoiseScheduleVP(schedule='linear', continuous_beta_0=beta_min, continuous_beta_1=beta_max)``:
    the marginal functions only (``T`` = 1)."""

    def __init__(self, beta_min: float, beta_max: float) -> None:
        self.beta_0 = beta_min
        self.beta_1 = beta_max

    def marginal_log_mean_coeff(self, t):
        return -0.25 * t**2 * (self.beta_1 - self.beta_0) - 0.5 * t * self.beta_0

    def marginal_alpha(self, t):
        return torch.exp(self.marginal_log_mean_coeff(t))

    def marginal_std(self, t):
        return torch.sqrt(1.0 - torch.exp(2.0 * self.marginal_log_mean_coeff(t)))

    def marginal_lambda(self, t):
        log_mean_coeff = self.marginal_log_mean_coeff(t)
        log_std = 0.5 * torch.log(1.0 - torch.exp(2.0 * log_mean_coeff))
        return log_mean_coeff - log_std


def dpm_solver_pp(score, y, steps: int, order: int, ns: LinearVP, t_start: float = T_START, t_end: float = T_END):
    """DPM-Solver++ multistep of order ``order`` (2 or 3) from ``t_start`` to ``t_end`` in ``steps`` model calls.

    ``score(y, t)``: the score of ``Y_t`` at ``y`` (B, ...) and times ``t`` (B,). Returns ``Y`` at ``t_end``.
    """
    if order not in (2, 3) or steps < order:
        raise ValueError(f"DPM-Solver++ multistep needs order 2 or 3 and nfe >= order; got order {order}, nfe {steps}")

    def model_fn(x, t):  # DPM_Solver.data_prediction_fn of the noise prediction -sigma_t * score
        noise = -ns.marginal_std(t) * score(x, t.expand(x.shape[0]))
        alpha_t, sigma_t = ns.marginal_alpha(t), ns.marginal_std(t)
        return (x - sigma_t * noise) / alpha_t

    def update(x, model_prev_list, t_prev_list, t, step_order):  # multistep_dpm_solver_update, dpmsolver++
        lambda_t = ns.marginal_lambda(t)
        lambda_prev_0 = ns.marginal_lambda(t_prev_list[-1])
        sigma_prev_0, sigma_t = ns.marginal_std(t_prev_list[-1]), ns.marginal_std(t)
        alpha_t = torch.exp(ns.marginal_log_mean_coeff(t))
        h = lambda_t - lambda_prev_0
        phi_1 = torch.expm1(-h)
        model_prev_0 = model_prev_list[-1]
        if step_order == 1:  # dpm_solver_first_update
            return sigma_t / sigma_prev_0 * x - alpha_t * phi_1 * model_prev_0
        model_prev_1 = model_prev_list[-2]
        lambda_prev_1 = ns.marginal_lambda(t_prev_list[-2])
        h_0 = lambda_prev_0 - lambda_prev_1
        r0 = h_0 / h
        D1_0 = (1.0 / r0) * (model_prev_0 - model_prev_1)
        if step_order == 2:  # multistep_dpm_solver_second_update, solver_type 'dpmsolver'
            return (sigma_t / sigma_prev_0) * x - (alpha_t * phi_1) * model_prev_0 - 0.5 * (alpha_t * phi_1) * D1_0
        model_prev_2 = model_prev_list[-3]  # multistep_dpm_solver_third_update
        lambda_prev_2 = ns.marginal_lambda(t_prev_list[-3])
        h_1 = lambda_prev_1 - lambda_prev_2
        r1 = h_1 / h
        D1_1 = (1.0 / r1) * (model_prev_1 - model_prev_2)
        D1 = D1_0 + (r0 / (r0 + r1)) * (D1_0 - D1_1)
        D2 = (1.0 / (r0 + r1)) * (D1_0 - D1_1)
        phi_2 = phi_1 / h + 1.0
        phi_3 = phi_2 / h - 0.5
        return (sigma_t / sigma_prev_0) * x - (alpha_t * phi_1) * model_prev_0 + (alpha_t * phi_2) * D1 - (
            alpha_t * phi_3
        ) * D2

    # DPM_Solver.sample(method='multistep'): get_time_steps('time_uniform'), in the dtype of y (upstream: float32)
    timesteps = torch.linspace(t_start, t_end, steps + 1, dtype=y.dtype).to(y.device)
    x = y
    t = timesteps[0]
    t_prev_list = [t]
    model_prev_list = [model_fn(x, t)]
    for step in range(1, order):  # init the first values by lower order multistep DPM-Solver
        t = timesteps[step]
        x = update(x, model_prev_list, t_prev_list, t, step)
        t_prev_list.append(t)
        model_prev_list.append(model_fn(x, t))
    for step in range(order, steps + 1):
        t = timesteps[step]
        step_order = min(order, steps + 1 - step) if steps < 10 else order  # lower_order_final, only for steps < 10
        x = update(x, model_prev_list, t_prev_list, t, step_order)
        for i in range(order - 1):
            t_prev_list[i] = t_prev_list[i + 1]
            model_prev_list[i] = model_prev_list[i + 1]
        t_prev_list[-1] = t
        if step < steps:  # the final model value isn't needed
            model_prev_list[-1] = model_fn(x, t)
    return x


def ml_sde(score, y, mask, steps: int, ns: LinearVP, draw_noise, t_start: float = T_START, t_end: float = T_END):
    """The DiffVC maximum-likelihood SDE solver (``mode='ml'``) in ``Y``, ``steps`` model calls and ``steps`` noise
    draws (``draw_noise()``: a standard normal tensor shaped like ``y``) from ``t_start`` to ``t_end``."""
    if steps < 1:
        raise ValueError(f"ML-SDE needs nfe >= 1; got {steps}")
    beta_min, beta_max = ns.beta_0, ns.beta_1

    def get_beta(t):
        return beta_min + (beta_max - beta_min) * t

    def get_gamma(s, t, p=1.0):
        beta_integral = beta_min + 0.5 * (beta_max - beta_min) * (t + s)
        beta_integral *= t - s
        return math.exp(-0.5 * p * beta_integral)

    def get_mu(s, t):
        return get_gamma(s, t) * (1.0 - get_gamma(0, s, p=2.0)) / (1.0 - get_gamma(0, t, p=2.0))

    def get_nu(s, t):
        return get_gamma(0, s) * (1.0 - get_gamma(s, t, p=2.0)) / (1.0 - get_gamma(0, t, p=2.0))

    def get_sigma(s, t):
        a = 1.0 - get_gamma(0, s, p=2.0)
        b = 1.0 - get_gamma(s, t, p=2.0)
        c = 1.0 - get_gamma(0, t, p=2.0)
        return math.sqrt(a * b / c)

    h = (t_start - t_end) / steps
    yt = y * mask
    for i in range(steps):
        t = t_start - i * h
        s = t - h
        time = t * torch.ones(y.shape[0], dtype=y.dtype, device=y.device)
        beta_t = get_beta(t)
        kappa = get_gamma(0, s) * (1.0 - get_gamma(s, t, p=2.0)) / (get_gamma(0, t) * beta_t * h) - 1.0
        omega = get_nu(s, t) / get_gamma(0, t) + get_mu(s, t) - (0.5 * beta_t * h + 1.0)
        sigma = get_sigma(s, t)
        # DiffVC: dxt = (mean - xt)(beta h / 2 + omega) - score (1 + kappa) beta h + noise sigma; xt = xt - dxt
        dyt = -yt * (0.5 * beta_t * h + omega) - score(yt, time) * (1.0 + kappa) * (beta_t * h) + draw_noise() * sigma
        yt = (yt - dyt) * mask
    return yt


def sample(diffusion, solver: str, z, mask, mu, nfe: int, spk=None, generator=None):
    """The decoder output for ``solver`` (one of ``SOLVERS``) from the terminal sample ``z``, with
    ``diffusion``'s estimator and beta schedule. ``generator``: ML-SDE's per-step noise is drawn from it on the CPU in
    float32 (as ``GradTTS.forward`` draws ``z``); None draws ``randn_like`` from the global RNG, as upstream."""
    ns = LinearVP(diffusion.beta_min, diffusion.beta_max)

    def score(y, t):
        return diffusion.estimator(mu + y, mask, mu, t, spk)

    y = (z - mu) * mask
    if solver in DPM_ORDERS:
        y = dpm_solver_pp(score, y, nfe, DPM_ORDERS[solver], ns)
    elif solver == "ml_sde":

        def draw_noise():
            if generator is None:
                return torch.randn_like(mu)
            return torch.randn(mu.shape, generator=generator, dtype=torch.float32, device="cpu").to(mu)

        y = ml_sde(score, y, mask, nfe, ns, draw_noise)
    else:
        raise ValueError(f"unknown solver {solver!r}; expected 'euler' or one of {sorted(SOLVERS)}")
    return (mu + y) * mask
