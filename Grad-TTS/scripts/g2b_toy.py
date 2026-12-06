"""G2b: the exact-velocity solver toy for G2's sampler (docs/collab/contract/G2-brief.md §6; THESIS §10 answer 2),
and THESIS's rule, set after the dry run (research/35 §6.2, collab/thesis be249aa; ``g2b_rule``): on every row, the
log-log slope of the relative endpoint error over NFE 4-100 is in [-1.1, -0.9] (first order: Euler) and the relative
endpoint error at NFE 1000 is <= 2e-3. The rows are s 0.5 and 2.0 x seeds 1-3, each in fp32 and in fp64.

Setup. Per dimension (80 mel bins x 64 frames, one utterance), the start is N(a, I) and the target N(b, s^2 I), with
a and b fixed vectors (uniform in [-2, 2] from a fixed generator). The start is built as G2 builds it,
``x_0 = mu + eps`` with ``mu = a`` (the encoder output) and ``eps ~ N(0, I)``. No learned model: the estimator is the
closed-form OT-CFM marginal velocity, and the sampler is G2's own ``Diffusion.forward`` under ``objective cfm``
(``sample_euler_cfm``: forward Euler over ``linspace(0, 1, n + 1)``, t of shape (b,) to the estimator).

The marginal velocity (derived here). OT-CFM with sigma_min = sigma (Lipman et al. 2023, eq. 20-23; Matcha's
``BASECFM.compute_loss``) uses the conditional path ``x_t = alpha_t x_0 + t x_1`` with ``alpha_t = 1 - (1 - sigma)
t`` and the conditional target ``u = x_1 - (1 - sigma) x_0``. With x_0 ~ N(a, 1) and x_1 ~ N(b, s^2) independent,
(x_t, u) is jointly Gaussian per dimension:

    m_t = alpha_t a + t b,              v_t = Var x_t = alpha_t^2 + t^2 s^2,
    E u = b - (1 - sigma) a = dm_t/dt,  Cov(u, x_t) = t s^2 - (1 - sigma) alpha_t = (dv_t/dt) / 2,

so the marginal velocity, the regression target the CFM loss is minimised by, is

    u_t(x) = E[u | x_t = x] = (b - (1 - sigma) a) + (t s^2 - (1 - sigma) alpha_t) / (alpha_t^2 + t^2 s^2) (x - m_t).

Its ODE ``dx/dt = u_t(x)`` is solved by ``x_t = m_t + sqrt(v_t / v_0) (x_0 - m_0)`` (differentiate: dm_t/dt +
(dv_t/dt) / (2 v_t) (x_t - m_t)), with v_0 = 1 and m_0 = a. So the exact endpoint from a start x_0 is

    x_1 = b + sigma a + sqrt(sigma^2 + s^2) (x_0 - a).

Reported per (noise seed, s, dtype): the endpoint's relative L2 error ``||x_hat - x_1|| / ||x_1||`` and its max
absolute error over NFE 4, 10, 25, 50, 100 and 1000, and the least-squares log-log slope of the relative error over
NFE 4-100. dtype is the state's: float32 (the model's sampling precision) and float64; t is fp32 in both, as G2's
sampler builds ``t_span`` with the default dtype.

    python scripts/g2b_toy.py   # a JSON line per (seed, s, dtype), a summary line, each row's verdict, then
                                # "G2b rule (research/35 §6.2): PASS" (exit 0) or FAIL (exit 1)
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from gradtts_ro.model.diffusion import Diffusion  # noqa: E402

SIGMA_MIN = 1e-4  # round3_g2's model.objective.sigma_min
NFES = (4, 10, 25, 50, 100)
NFE_FINE = 1000
SEEDS = (1, 2, 3)
SCALES = (0.5, 2.0)  # target SD s: narrower and wider than the start's
N_FEATS, FRAMES = 80, 64
SLOPE_RANGE = (-1.1, -0.9)  # THESIS's rule (research/35 §6.2)
REL_ERR_FINE_MAX = 2e-3


def g2b_rule(row: dict) -> dict:
    """THESIS's G2b rule on one row: {criterion: passed}."""
    slope = row["slope_rel_err_nfe_4_100"]
    return {
        "slope": SLOPE_RANGE[0] <= slope <= SLOPE_RANGE[1],
        "rel_err_nfe_1000": row["rel_err"][str(NFE_FINE)] <= REL_ERR_FINE_MAX,
    }


class ExactVelocity(torch.nn.Module):
    """The closed-form OT-CFM marginal velocity of N(a, I) -> N(b, s^2 I) (module docstring), behind the Grad-TTS
    estimator's signature ``(x, mask, mu, t, spk)``; ``t`` is (b,), all equal."""

    def __init__(self, a: torch.Tensor, b: torch.Tensor, s: float, sigma: float):
        super().__init__()
        self.a, self.b, self.s, self.sigma = a, b, s, sigma

    def forward(self, x, mask, mu, t, spk=None):
        assert t.shape == (x.shape[0],) and spk is None
        tt = t.to(torch.float64).view(-1, 1, 1)
        a, b = self.a.to(torch.float64), self.b.to(torch.float64)
        alpha = 1 - (1 - self.sigma) * tt
        m = alpha * a + tt * b
        v = alpha**2 + tt**2 * self.s**2
        gain = (tt * self.s**2 - (1 - self.sigma) * alpha) / v
        u = (b - (1 - self.sigma) * a) + gain * (x.to(torch.float64) - m)
        return (u * mask).to(x.dtype)


def problem(seed: int, dtype: torch.dtype):
    g = torch.Generator().manual_seed(1000)  # a and b are the same for every seed
    a = (torch.rand(1, N_FEATS, FRAMES, generator=g, dtype=torch.float64) * 4 - 2).to(dtype)
    b = (torch.rand(1, N_FEATS, FRAMES, generator=g, dtype=torch.float64) * 4 - 2).to(dtype)
    eps = torch.randn(1, N_FEATS, FRAMES, generator=torch.Generator().manual_seed(seed), dtype=torch.float64)
    return a, b, eps.to(dtype)


def exact_endpoint(a, b, x0, s: float, sigma: float) -> torch.Tensor:
    a, b, x0 = a.double(), b.double(), x0.double()
    return b + sigma * a + (sigma**2 + s**2) ** 0.5 * (x0 - a)


def loglog_slope(nfes, errors) -> float:
    return float(np.polyfit(np.log(np.asarray(nfes, float)), np.log(np.asarray(errors, float)), 1)[0])


def run(seed: int, s: float, dtype: torch.dtype) -> dict:
    a, b, eps = problem(seed, dtype)
    mask = torch.ones(1, 1, FRAMES, dtype=dtype)
    x0 = a + eps  # G2's start mu + eps, temperature 1
    dec = Diffusion(N_FEATS, 8, objective={"name": "cfm", "sigma_min": SIGMA_MIN})
    dec.estimator = ExactVelocity(a, b, s, SIGMA_MIN)
    exact = exact_endpoint(a, b, x0, s, SIGMA_MIN)
    rel, mx = {}, {}
    for n in (*NFES, NFE_FINE):
        x = dec(x0, mask, a, n)
        assert x.dtype == dtype
        diff = x.double() - exact
        rel[str(n)] = float(torch.linalg.norm(diff) / torch.linalg.norm(exact))
        mx[str(n)] = float(diff.abs().max())
    return {
        "seed": seed, "s": s, "dtype": str(dtype).removeprefix("torch."), "sigma_min": SIGMA_MIN,
        "rel_err": rel, "max_abs_err": mx, "slope_rel_err_nfe_4_100": loglog_slope(NFES, [rel[str(n)] for n in NFES]),
    }  # fmt: skip


def rows() -> list[dict]:
    return [run(seed, s, dtype) for dtype in (torch.float32, torch.float64) for s in SCALES for seed in SEEDS]


def main() -> int:
    print(f"# G2b; torch {torch.__version__}", file=sys.stderr)
    out = rows()
    for row in out:
        print(json.dumps(row, sort_keys=True))
    slopes = [r["slope_rel_err_nfe_4_100"] for r in out]
    print(json.dumps({"summary": {"rows": len(out), "slope_min": min(slopes), "slope_max": max(slopes)}}))
    verdicts = [g2b_rule(r) for r in out]
    for r, v in zip(out, verdicts, strict=True):
        print(f"seed {r['seed']} s {r['s']} {r['dtype']} rule: {v}")
    passed = all(all(v.values()) for v in verdicts)
    print(f"G2b rule (research/35 §6.2): {'PASS' if passed else 'FAIL'}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
