"""G1a (i) for DPM-Solver++ (research/35 §3.1, THESIS ruling 2026-12-06): the port in ``gradtts_ro/model/samplers.py``
is bitwise equal in fp32 to upstream LuChengTHU/dpm-solver ``dpm_solver_pytorch.py`` at ``52bc3fbcd5``, orders 2 and 3,
NFE 3-50.

    python scripts/g1_upstream_parity.py <path to upstream dpm_solver_pytorch.py>

The upstream file is not vendored. Fetch it at the pinned commit, e.g.
``https://raw.githubusercontent.com/LuChengTHU/dpm-solver/52bc3fbcd5de56d60917b826b15d2b69460fc2fa/dpm_solver_pytorch.py``;
the script refuses a file whose git blob sha differs from the one at that commit. On one fixed fp32 toy (Gaussian data
under the Grad-TTS beta schedule, the exact score as the model, fixed seed and shapes) it runs upstream
``DPM_Solver(algorithm_type="dpmsolver++").sample(method='multistep', skip_type='time_uniform', lower_order_final=True,
solver_type='dpmsolver', t_start=1, t_end=1e-3)`` and the port for every (order, NFE) in ``CASES``, asserts bitwise
equality, and prints the sha256 of each output's bytes. tests/test_g1.py pins those hashes and recomputes the port's
outputs, so the port stays pinned to upstream's bits without the upstream file.
"""

import hashlib
import importlib.util
import sys
from pathlib import Path

import torch

UPSTREAM_COMMIT = "52bc3fbcd5de56d60917b826b15d2b69460fc2fa"
# git blob sha of dpm_solver_pytorch.py at UPSTREAM_COMMIT, from
# gh api "repos/LuChengTHU/dpm-solver/contents/dpm_solver_pytorch.py?ref=52bc3fbcd5de56d60917b826b15d2b69460fc2fa" (.sha)
UPSTREAM_BLOB = "a87f152687da517dca2c0058576351733a0b2d6d"
CASES = tuple((order, nfe) for order in (2, 3) for nfe in (3, 4, 5, 10, 25, 50))
BETA_MIN, BETA_MAX = 0.05, 20.0  # configs/model/gradtts.yaml
T_START, T_END = 1.0, 1e-3
SAMPLERS = Path(__file__).resolve().parents[1] / "gradtts_ro" / "model" / "samplers.py"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_port():
    """``gradtts_ro/model/samplers.py`` by path (it imports only math and torch; the package would build the model)."""
    return _load("g1_samplers", SAMPLERS)


def git_blob_sha(path: Path) -> str:
    data = path.read_bytes()
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def toy():
    """Fixed fp32 toy: data N(m, s^2) per dimension, 64 dims, a batch of 3 starts y_T = z / 1.5. Drawn in float64 from a
    seeded generator and cast, so the input doesn't depend on the CPU's vectorised fp32 sampler."""
    g = torch.Generator().manual_seed(20261206)
    m = torch.rand(64, generator=g, dtype=torch.float64) * 4 - 2
    s = torch.rand(64, generator=g, dtype=torch.float64) * 1.2 + 0.3
    y = torch.randn(3, 64, generator=g, dtype=torch.float64) / 1.5
    return m.float(), s.float(), y.float()


def toy_score(ns, m, s):
    """The exact score of the toy's marginal N(a_t m, a_t^2 s^2 + sigma_t^2), the "model" both solvers call."""

    def score(x, t):  # x: (B, 64), t: (B,)
        a, sig = ns.marginal_alpha(t)[:, None], ns.marginal_std(t)[:, None]
        return -(x - a * m) / (a**2 * s**2 + sig**2)

    return score


def port_outputs(port=None) -> dict:
    port = port or load_port()
    m, s, y = toy()
    ns = port.LinearVP(BETA_MIN, BETA_MAX)
    score = toy_score(ns, m, s)
    return {(o, n): port.dpm_solver_pp(score, y.clone(), n, o, ns, T_START, T_END) for o, n in CASES}


def upstream_outputs(upstream, port) -> dict:
    m, s, y = toy()
    score = toy_score(port.LinearVP(BETA_MIN, BETA_MAX), m, s)  # the same model function as the port's
    ns = upstream.NoiseScheduleVP("linear", continuous_beta_0=BETA_MIN, continuous_beta_1=BETA_MAX)

    def noise_fn(x, t):  # the port's conversion of the score to upstream's noise-prediction model
        return -ns.marginal_std(t)[:, None] * score(x, t)

    out = {}
    for o, n in CASES:
        solver = upstream.DPM_Solver(noise_fn, ns, algorithm_type="dpmsolver++")
        out[o, n] = solver.sample(
            y.clone(), steps=n, t_start=T_START, t_end=T_END, order=o, skip_type="time_uniform",
            method="multistep", lower_order_final=True, denoise_to_zero=False, solver_type="dpmsolver",
        )  # fmt: skip
    return out


def digest(t: torch.Tensor) -> str:
    t = t.detach().cpu().contiguous()
    return hashlib.sha256(f"{t.dtype}{tuple(t.shape)}".encode() + t.numpy().tobytes()).hexdigest()


def main(path: str) -> int:
    upstream_path = Path(path)
    blob = git_blob_sha(upstream_path)
    if blob != UPSTREAM_BLOB:
        print(f"{upstream_path}: git blob {blob} != {UPSTREAM_BLOB} (dpm_solver_pytorch.py at {UPSTREAM_COMMIT})")
        return 2
    print(f"upstream {upstream_path} blob {blob} = dpm-solver {UPSTREAM_COMMIT}; torch {torch.__version__}")
    port = load_port()
    up = upstream_outputs(_load("dpm_solver_upstream", upstream_path), port)
    ours = port_outputs(port)
    hashes = {}
    for case in CASES:
        assert ours[case].dtype == up[case].dtype == torch.float32
        assert torch.equal(ours[case], up[case]), f"order {case[0]} nfe {case[1]}: not bitwise equal to upstream"
        hashes[case] = digest(ours[case])
        print(f"order {case[0]} nfe {case[1]:>2}: bitwise equal, sha256 {hashes[case]}")
    print("UPSTREAM_PARITY_SHA256 = {")
    for case, h in hashes.items():
        print(f'    {case}: "{h}",')
    print("}")
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    sys.exit(main(sys.argv[1]))
