"""G1 gates G0, G1a and G1c: fast samplers for Grad-TTS, inference only (docs/collab/contract/S5-G1-brief.md "G1"
and "Additions" 2-3; research/35 §3).

CRITERIA (pre-registered: fixed in this file before the solver code was first run):

- G0 (default unchanged): the ``native``/``euler`` path is byte-identical. The existing backend tests and
  ``check_backend`` pass unchanged (the full suite is run; tests/test_backend.py and tests/test_s5_unchanged.py, which
  pins an R1-spk export's mel to the A4′ base, are not edited). Here in addition: ``GradTTS.forward`` with
  ``solver="euler"`` gives the same tensors, bit for bit, as without the argument, and the backend's ``native`` and
  ``euler`` give the same mel as a direct ``GradTTS.forward`` without ``solver``.
- G1a (exactness, analytic toy): Y-space data ``Y_0 ~ N(m, s^2)`` per dimension (64 dims, m in [-2, 2], s in
  [0.3, 1.5]) under the trained model's own linear VP schedule (``beta_min`` 0.05, ``beta_max`` 20, the Grad-TTS
  config), so the exact score is ``-(y - a_t m) / (a_t^2 s^2 + sigma_t^2)`` and the probability-flow ODE maps
  ``y_T`` to ``a_t m + sqrt(v_t / v_T) (y_T - a_T m)`` with ``v_t = a_t^2 s^2 + sigma_t^2``. Start ``y_T = z / tau``
  (tau 1.5, z standard normal, fixed seed), integrate from t = 1 to t = 1e-3 (no denoising step), and take the
  relative error ``||y_hat - y_exact|| / ||y_exact||`` at t = 1e-3.
  - DPM-Solver++ 2M and 3M: the log-log slope of the error against NFE, a least-squares fit over NFE 10, 25, 50
    (the spec's NFE values in 10..50), computed in float64 (the port's truncation order, not fp32 round-off), is
    within ±0.5 of minus the nominal order (2, 3); at NFE 50 the relative error is below 1e-4, in float64 and in
    float32 (the model's sampling precision).
  - ML-SDE: on the same toy (exact score, a nonzero mean ``mu``), the implementation equals a direct transcription
    of Speech-Backbones DiffVC ``Diffusion.reverse_diffusion(mode='ml')`` (X-space, ``mean`` = mu, python-float
    coefficients) fed the same per-step noise draws, to numerical precision: max |difference| <= 1e-9 * max |ref|
    in float64, at NFE 4, 10, 25, 50, both on DiffVC's own range [0, 1] and on the spec's [1e-3, 1].
- G1c (determinism): for each solver (native, euler, dpmpp_2m, dpmpp_3m, ml_sde), ``check_backend`` passes on the
  tiny round1 and round1_spk exports (the same seed and item give bitwise-identical mels, independent of item order
  and of the other items in the request; the global RNG is untouched; another seed gives another mel). In addition
  every solver's backend mel equals a direct ``GradTTS.forward(..., solver=...)`` with the item-seeded generator,
  bit for bit, and the solvers start from the same per-item terminal noise (the Euler start).
- NFE 4, 10, 25, 50 all run for every solver and give finite mels; an unknown solver, ``stoc=True`` with a new
  solver, and an NFE below a multistep solver's order are refused.

REVISED G1a for DPM-Solver++ (research/35 §3.1, THESIS ruling 2026-12-06, made after the gate above failed; option
a). The original DPM-Solver++ criteria stay in this file as two strict xfails, the record of the original gate:

- (i) the fp32 port is bitwise equal to upstream LuChengTHU/dpm-solver ``52bc3fbcd5`` for orders 2 and 3 at NFE 3,
  4, 5, 10, 25, 50: scripts/g1_upstream_parity.py checks it against the upstream file (verified by its git blob sha)
  and prints the output hashes; ``UPSTREAM_PARITY_SHA256`` pins them here and the test recomputes the port's outputs.
- (ii) on the same fp64 toy, at upstream's default spacing (time-uniform, lower-order final), the least-squares
  log-log slope over NFE 100, 200, 400 is within ±0.5 of minus the nominal order (2, 3). Other spacings are not
  solver options.

``SamplingSpec.solver`` in ro_tts_infer does not yet list ``dpmpp_2m``, ``dpmpp_3m`` and ``ml_sde`` (another lane owns
that file): until it does, these tests build the spec with ``model_copy(update=...)``, which skips validation.
"""

import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "tests"))

from gradtts_ro.backend import GradTTSBackend, check_sampling  # noqa: E402
from gradtts_ro.model import samplers  # noqa: E402
from gradtts_ro.model.samplers import LinearVP, dpm_solver_pp, ml_sde  # noqa: E402
from ro_tts_infer.backend import item_seed  # noqa: E402
from ro_tts_infer.contracts import SamplingSpec, SynthItem  # noqa: E402
from ro_tts_infer.testing import check_backend  # noqa: E402
from test_backend import _inputs, make_export, needs_manifest, tiny_model, train_engine  # noqa: E402

_MODEL = train_engine.load_config(["experiment=round1"]).model
BETA_MIN, BETA_MAX = _MODEL.beta_min, _MODEL.beta_max  # the trained model's schedule (0.05, 20)
TAU = 1.5  # research/26 A9 h
NEW_SOLVERS = tuple(sorted(samplers.SOLVERS))  # dpmpp_2m, dpmpp_3m, ml_sde
ALL_SOLVERS = ("native", "euler", *NEW_SOLVERS)
NFES = (4, 10, 25, 50)
ORDER = samplers.DPM_ORDERS


# --- G1a: the analytic Gaussian toy ---------------------------------------------------------------------------


def toy(dtype, dims=64, seed=0):
    g = torch.Generator().manual_seed(seed)
    m = (torch.rand(dims, generator=g, dtype=torch.float64) * 4 - 2).to(dtype)
    s = (torch.rand(dims, generator=g, dtype=torch.float64) * 1.2 + 0.3).to(dtype)
    z = torch.randn(1, dims, generator=g, dtype=torch.float64).to(dtype)
    return m, s, z / TAU


def toy_moments(ns, m, s, t):
    a = ns.marginal_alpha(t)
    sig = ns.marginal_std(t)
    return a, a**2 * s**2 + sig**2


def toy_score(ns, m, s):
    def score(y, t):  # t: (B,), all equal
        a, v = toy_moments(ns, m, s, t[:1])
        return -(y - a * m) / v

    return score


def exact_flow(m, s, y_t, t_from, t_to):
    """The probability-flow map of N(m, s^2) data, in float64."""
    ns = LinearVP(BETA_MIN, BETA_MAX)
    m, s, y_t = m.double(), s.double(), y_t.double()
    a0, v0 = toy_moments(ns, m, s, torch.tensor([t_from], dtype=torch.float64))
    a1, v1 = toy_moments(ns, m, s, torch.tensor([t_to], dtype=torch.float64))
    return a1 * m + torch.sqrt(v1 / v0) * (y_t - a0 * m)


def dpm_error(solver, nfe, dtype):
    m, s, y_T = toy(dtype)
    ns = LinearVP(BETA_MIN, BETA_MAX)
    y = dpm_solver_pp(toy_score(ns, m, s), y_T, nfe, ORDER[solver], ns)
    assert y.dtype == dtype
    exact = exact_flow(m, s, y_T, samplers.T_START, samplers.T_END)
    return float(torch.linalg.norm(y.double() - exact) / torch.linalg.norm(exact))


def loglog_slope(nfes, errors):
    x, y = np.log(np.asarray(nfes, float)), np.log(np.asarray(errors, float))
    return float(np.polyfit(x, y, 1)[0])


# RESULT (2026-12-06, first run, before any change to the solver or the toy): FAILS for both orders. fp64 errors at
# NFE 10/25/50: 2M 1.415e-1/4.015e-2/1.135e-2 (slope -1.56: within ±0.5 of -2, but the NFE-50 error is 100x the
# bound), 3M 1.668e-1/6.050e-2/1.579e-2 (slope -1.45: outside ±0.5 of -3, and the NFE-50 bound fails); fp32 at NFE
# 50 the same to 4 digits. The port equals upstream dpm_solver_pytorch.py at 52bc3fbcd5 bit for bit in fp32 (NFE
# 3-50, both orders, checked outside this suite against the upstream file), so this is the solver itself: with the
# upstream default time-uniform steps on Grad-TTS's schedule over [1e-3, 1], the last step spans 3.8/2.9/2.3 in
# lambda at NFE 10/25/50 and the nominal order only shows from about NFE 100 (2M) and 200 (3M) (diagnostic below).
# Kept as pre-registered; strict xfail so the suite stays usable and flags it if it ever passes.
# RULING: research/35 §3.1 (THESIS, 2026-12-06, collab/thesis f59885e) records that this threshold was set without
# checking it against the schedule and was revised AFTER this gate failed (option a). These two strict xfails stay as
# the record of the original gate; the revised G1a for DPM-Solver++ is test_g1a_dpm_port_is_upstream_bit_for_bit
# (i) and test_g1a_dpm_solver_pp_asymptotic_order (ii) below.
@pytest.mark.xfail(strict=True, reason="G1a as pre-registered fails: pre-asymptotic at NFE 10-50 (see RESULT)")
@pytest.mark.parametrize("solver", list(ORDER))
def test_g1a_dpm_solver_pp_converges_at_its_order(solver):
    errors = {n: dpm_error(solver, n, torch.float64) for n in (10, 25, 50)}
    slope = loglog_slope(list(errors), list(errors.values()))
    e32 = dpm_error(solver, 50, torch.float32)
    print(f"G1a {solver}: errors(fp64) {errors}, slope {slope:.3f}, NFE50 fp32 {e32:.3e}")
    assert abs(slope + ORDER[solver]) <= 0.5, (slope, errors)
    assert errors[50] < 1e-4 and e32 < 1e-4, (errors[50], e32)


@pytest.mark.parametrize("solver", list(ORDER))
def test_g1a_dpm_solver_pp_asymptotic_order(solver):
    """Revised G1a (ii) (research/35 §3.1): on the same toy in fp64, at upstream's default spacing (time-uniform,
    lower-order final), the least-squares log-log slope over NFE 100, 200, 400 is within ±0.5 of minus the nominal
    order. (First added as a post-hoc diagnostic after the original gate failed; the ruling made it the gate.)"""
    errors = {n: dpm_error(solver, n, torch.float64) for n in (100, 200, 400)}
    slope = loglog_slope(list(errors), list(errors.values()))
    print(f"G1a(ii) {solver}: errors(fp64) {errors}, slope {slope:.3f}")
    assert abs(slope + ORDER[solver]) <= 0.5, (slope, errors)


# sha256 of the port's fp32 outputs on scripts/g1_upstream_parity.py's toy, printed by that script after it asserted
# them bitwise equal to upstream dpm_solver_pytorch.py at 52bc3fbcd5 (git blob a87f1526...); run on staria in
# bogdan/ro-tts-gradtts:latest (torch 2.6.0a0+df5bbc09d1.nv24.12), CPU, 2026-12-06; the same hashes
# came out locally with torch 2.6.0+cpu. Order 3 at NFE 3 and 4 equals order 2: upstream's
# lower_order_final gives both the step orders 1, 2, 1 and 1, 2, 2, 1.
UPSTREAM_PARITY_SHA256 = {
    (2, 3): "72df1951be4fb4d4b6ed2e995f9265456b8c6d3f5642dc549f6491dbb9d25aeb",
    (2, 4): "18686a28a417b9dcafd9a69dadefd40cbe98355548a8106176a03e4036f9e3b0",
    (2, 5): "4af6519cfabe4957d2bf0ded739a349bd3dd3b4310fabcffc7d8a8a269a132a8",
    (2, 10): "1910126419d3deb84d0cfcd32c311a789a6f396fb6bc63846e10eff07012bb24",
    (2, 25): "806873d98f6fff8054e00316dbaff241f4d16cf6fbcc2558fd904555c93a6661",
    (2, 50): "ab385564085b4110ae0d1a8a5201cb1f86ffe40cdb76a169093273e6e1d89f95",
    (3, 3): "72df1951be4fb4d4b6ed2e995f9265456b8c6d3f5642dc549f6491dbb9d25aeb",
    (3, 4): "18686a28a417b9dcafd9a69dadefd40cbe98355548a8106176a03e4036f9e3b0",
    (3, 5): "87b25579acf14730ba4901cdae05798314a7e7c8e9c83a74a3187b78ee1c721c",
    (3, 10): "88b0d2aca16a9c4e9f74e7f20525f74937a435ef840a5528367bf063f8c916b3",
    (3, 25): "616a093fe39247c246c313ab7e57b16b71df43f0479fc8b06ae375b22db59a45",
    (3, 50): "7900507d6b5a98cdc35bc875189732709d1144edfaca5201cba26a151031dae9",
}


def test_g1a_dpm_port_is_upstream_bit_for_bit():
    """Revised G1a (i) (research/35 §3.1): the port's fp32 outputs for orders 2 and 3 at NFE 3, 4, 5, 10, 25, 50 have
    the bytes scripts/g1_upstream_parity.py found bitwise equal to upstream's."""
    parity = _load_parity_script()
    assert set(UPSTREAM_PARITY_SHA256) == set(parity.CASES)
    got = {case: parity.digest(out) for case, out in parity.port_outputs().items()}
    assert got == UPSTREAM_PARITY_SHA256


def _load_parity_script():
    import importlib.util

    spec = importlib.util.spec_from_file_location("g1_upstream_parity", HERE / "scripts" / "g1_upstream_parity.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def diffvc_ml_reference(estimator, z, mask, mean, n_timesteps, beta_min, beta_max, noises, t_end=0.0):
    """Speech-Backbones DiffVC/model/diffusion.py ``Diffusion.reverse_diffusion`` with ``mode == 'ml'``
    (https://github.com/huawei-noah/Speech-Backbones/blob/7782c7a223dd25df47b4538698ee9756774e2924/DiffVC/model/diffusion.py),
    transcribed line by line: ``estimator(xt, t)`` stands for the U-Net call (no reference mel here), ``noises[i]``
    for ``torch.randn_like(z)`` at step i, and ``h`` is ``(1 - t_end) / n_timesteps`` (DiffVC's ``1 / n_timesteps``
    when ``t_end`` is 0)."""

    def get_beta(t):
        return beta_min + (beta_max - beta_min) * t

    def get_gamma(s, t, p=1.0):
        beta_integral = beta_min + 0.5 * (beta_max - beta_min) * (t + s)
        beta_integral *= t - s
        return math.exp(-0.5 * p * beta_integral)

    def get_mu(s, t):
        a = get_gamma(s, t)
        b = 1.0 - get_gamma(0, s, p=2.0)
        c = 1.0 - get_gamma(0, t, p=2.0)
        return a * b / c

    def get_nu(s, t):
        a = get_gamma(0, s)
        b = 1.0 - get_gamma(s, t, p=2.0)
        c = 1.0 - get_gamma(0, t, p=2.0)
        return a * b / c

    def get_sigma(s, t):
        a = 1.0 - get_gamma(0, s, p=2.0)
        b = 1.0 - get_gamma(s, t, p=2.0)
        c = 1.0 - get_gamma(0, t, p=2.0)
        return math.sqrt(a * b / c)

    h = (1.0 - t_end) / n_timesteps
    xt = z * mask
    for i in range(n_timesteps):
        t = 1.0 - i * h
        time = t * torch.ones(z.shape[0], dtype=z.dtype, device=z.device)
        beta_t = get_beta(t)
        kappa = get_gamma(0, t - h) * (1.0 - get_gamma(t - h, t, p=2.0))
        kappa /= get_gamma(0, t) * beta_t * h
        kappa -= 1.0
        omega = get_nu(t - h, t) / get_gamma(0, t)
        omega += get_mu(t - h, t)
        omega -= 0.5 * beta_t * h + 1.0
        sigma = get_sigma(t - h, t)
        dxt = (mean - xt) * (0.5 * beta_t * h + omega)
        dxt -= estimator(xt, time) * (1.0 + kappa) * (beta_t * h)
        dxt += noises[i] * sigma
        xt = (xt - dxt) * mask
    return xt


@pytest.mark.parametrize("t_end", [0.0, samplers.T_END])
@pytest.mark.parametrize("nfe", NFES)
def test_g1a_ml_sde_equals_the_diffvc_recursion(nfe, t_end):
    m, s, y_T = toy(torch.float64)
    ns = LinearVP(BETA_MIN, BETA_MAX)
    score = toy_score(ns, m, s)
    mu = torch.linspace(-3, 3, m.shape[0], dtype=torch.float64)[None]
    mask = torch.ones_like(mu)
    mask[..., -5:] = 0  # padded frames stay zero, as DiffVC's mask keeps them
    gen = torch.Generator().manual_seed(123)
    noises = [torch.randn(mu.shape, generator=gen, dtype=torch.float32).double() for _ in range(nfe)]
    ref = diffvc_ml_reference(lambda x, t: score(x - mu, t) * mask, mu + y_T, mask, mu, nfe, BETA_MIN, BETA_MAX,
                              noises, t_end=t_end)  # fmt: skip
    draws = iter(noises)
    y = ml_sde(lambda y, t: score(y, t) * mask, (y_T * mask), mask, nfe, ns, lambda: next(draws), t_end=t_end)
    got = (mu + y) * mask
    dev = float((got - ref).abs().max())
    print(f"G1a ml_sde nfe {nfe} t_end {t_end}: max |dev| {dev:.3e} (max |ref| {float(ref.abs().max()):.3f})")
    assert dev <= 1e-9 * float(ref.abs().max())
    assert next(draws, None) is None, "the solver didn't draw exactly one noise tensor per step"


# --- G0, G1c: the model and the backend ------------------------------------------------------------------------


def test_g0_forward_with_solver_euler_is_the_default():
    torch.manual_seed(0)
    model = tiny_model()
    x, x_lengths = _inputs()
    for seed in (None, 3):  # the global-RNG default path and the generator path

        def gen():
            return {} if seed is None else {"generator": torch.Generator().manual_seed(seed)}

        torch.manual_seed(11)
        a = model(x, x_lengths, n_timesteps=3, temperature=1.5, **gen())
        torch.manual_seed(11)
        b = model(x, x_lengths, n_timesteps=3, temperature=1.5, solver="euler", **gen())
        assert all(torch.equal(u, v) for u, v in zip(a, b))


@pytest.mark.parametrize("solver", NEW_SOLVERS)
@pytest.mark.parametrize("nfe", NFES)
def test_every_solver_runs_at_every_nfe_and_leaves_the_global_rng_alone(solver, nfe):
    torch.manual_seed(0)
    model = tiny_model()
    x, x_lengths = _inputs()
    before = torch.get_rng_state()
    _, dec, _ = model(x, x_lengths, n_timesteps=nfe, temperature=TAU, solver=solver,
                      generator=torch.Generator().manual_seed(5))  # fmt: skip
    assert torch.equal(before, torch.get_rng_state())
    assert dec.dtype == torch.float32 and torch.isfinite(dec).all()


def test_solvers_start_from_the_euler_terminal_noise(monkeypatch):
    """Every solver gets the same z (= mu_y + eps / temperature from the item generator) as Euler."""
    torch.manual_seed(0)
    model = tiny_model()
    x, x_lengths = _inputs()
    seen = {}

    def spy(name):
        def run(score, y, *args, **kwargs):
            seen[name] = y.clone()
            return y

        return run

    monkeypatch.setattr(samplers, "dpm_solver_pp", spy("dpm"))
    monkeypatch.setattr(samplers, "ml_sde", spy("ml"))
    starts = {}
    orig = model.decoder.reverse_diffusion

    def euler_spy(z, mask, mu, *a, **k):
        starts["euler"] = ((z - mu) * mask).clone()
        # the Grad-TTS convention (A9 h "divide"): z = mu + eps / temperature, eps the generator's first draw.
        # Added after the first run (2026-12-06): the pinned G0 mels use temperature 1, where a change of this
        # convention (e.g. eps / sqrt(temperature)) would be invisible.
        eps = torch.randn(mu.shape, generator=torch.Generator().manual_seed(9), dtype=torch.float32)
        assert torch.equal(z, mu + eps / TAU)
        return orig(z, mask, mu, *a, **k)

    monkeypatch.setattr(model.decoder, "reverse_diffusion", euler_spy)
    for solver in ("euler", "dpmpp_2m", "ml_sde"):
        model(x, x_lengths, n_timesteps=4, temperature=TAU, solver=solver, generator=torch.Generator().manual_seed(9))
    assert torch.equal(seen["dpm"], starts["euler"]) and torch.equal(seen["ml"], starts["euler"])
    assert float(starts["euler"].abs().sum()) > 0


def test_refusals():
    model = tiny_model()
    x, x_lengths = _inputs()
    with pytest.raises(ValueError, match="solver"):
        model(x, x_lengths, n_timesteps=4, solver="dpm2")
    with pytest.raises(ValueError, match="stoc"):
        model(x, x_lengths, n_timesteps=4, solver="dpmpp_2m", stoc=True)
    with pytest.raises(ValueError, match="order"):
        model(x, x_lengths, n_timesteps=2, solver="dpmpp_3m")
    with pytest.raises(ValueError, match="nfe >= 1"):  # code review: was a ZeroDivisionError
        model(x, x_lengths, n_timesteps=0, solver="ml_sde")
    with pytest.raises(ValueError, match="nfe >= 3"):
        check_sampling(SamplingSpec(seed=1, nfe=2, temperature=1.0).model_copy(update={"solver": "dpmpp_3m"}))
    for bad in ("dpm2", "dpm3", "ml-sde"):
        with pytest.raises(ValueError, match="not supported"):
            check_sampling(SamplingSpec(seed=1, nfe=4, temperature=1.0).model_copy(update={"solver": bad}))
    for good in ALL_SOLVERS:
        check_sampling(SamplingSpec(seed=1, nfe=4, temperature=1.0).model_copy(update={"solver": good}))


G1C_ARMS = ("round1", "round1_spk")


@pytest.fixture(scope="module")
def g1_exports(tmp_path_factory):
    return {arm: make_export(tmp_path_factory.mktemp(f"g1-{arm}"), arm) for arm in G1C_ARMS}


def sampling(solver, nfe=4):
    return SamplingSpec(seed=7, nfe=nfe, temperature=TAU).model_copy(update={"solver": solver})


@needs_manifest
@pytest.mark.parametrize("arm", G1C_ARMS)
@pytest.mark.parametrize("solver", ALL_SOLVERS)
def test_g1c_check_backend(g1_exports, arm, solver):
    summary = check_backend(GradTTSBackend, g1_exports[arm], sampling=sampling(solver))
    assert summary["items"] == 3 and all(n > 0 for n in summary["frames"].values())


@needs_manifest
@pytest.mark.parametrize("arm", G1C_ARMS)
def test_g1c_backend_mel_is_the_item_seeded_forward(g1_exports, arm):
    b = GradTTSBackend()
    b.load(g1_exports[arm], device="cpu", dtype="float32")
    code = sorted(b.export.speaker_ids)[1] if b.export.n_spks > 1 else None
    row = b.export.speaker_row(code)
    item = SynthItem("rotts-0001", "Bună ziua, ce mai faci?", speaker_id=row, speaker=code)
    tokens, stress = b.encode(item.text)
    mels = {}
    for solver in ALL_SOLVERS:
        (out,) = b.synthesise([item], sampling(solver, nfe=10))
        kwargs = {} if solver == "native" else {"solver": solver}
        _, y, _ = b.model(
            torch.tensor([tokens]), torch.tensor([len(tokens)]), n_timesteps=10, temperature=TAU,
            spk=None if row is None else torch.tensor([row]), stress=torch.tensor([stress]),
            generator=torch.Generator().manual_seed(item_seed(7, item.item_id)), **kwargs,
        )  # fmt: skip
        assert out.failure is None and out.mel.dtype == np.float32
        assert np.array_equal(out.mel, y[0].numpy()), solver
        mels[solver] = out.mel
    assert np.array_equal(mels["native"], mels["euler"])
    for a in NEW_SOLVERS:  # each solver is a different sampler, not an alias
        assert not np.array_equal(mels[a], mels["euler"]), a
    assert not np.array_equal(mels["dpmpp_2m"], mels["dpmpp_3m"])
