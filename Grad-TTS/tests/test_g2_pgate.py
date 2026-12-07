"""G2 P-gate checklist (docs/collab/contract/G2-brief.md §6 P0-P5; modelled on the Matcha D1 tests/test_d1_pgate.py):
the items the CPU gates could not settle. Each runs on the CPU now and is the V100 check under
``GRADTTS_TEST_DEVICE=cuda`` (the P-gate driver sets it).

CRITERIA (fixed before these tests were run):

- **(i) D0b, the CUDA half.** Building round3_g2 after ``set_seed`` leaves every CUDA generator exactly as building
  round1_spk does: on cuda, ``torch.cuda.get_rng_state_all()`` after the build is bitwise R1-spk's (and the CPU
  state too, as tests/test_g2.py's D0b). On the CPU, where there is no CUDA RNG to read, the property is checked at
  its source: the calls that reach ``torch.cuda.manual_seed``/``manual_seed_all`` during the build are the same,
  with the same seeds, for both arms (``set_seed`` makes them; G2 adds none).
- **(ii) Compile.** The round3_g2 model with the engine's compile targets (configs/compile/inductor.yaml:
  ``encoder`` and ``decoder.estimator``, ``torch.compile(forward, dynamic=True, backend="inductor")`` as
  ``ro_tts_train.Engine`` compiles them) gives, on the same weights, batch and draws (train mode, ``compute_loss``,
  out_size 172, torch and Python seeds 5), the same three losses as eager within ``rtol=1e-5, atol=1e-6``
  (``torch.testing.assert_close``; fp32, so only reassociation in fused kernels may differ), and the compiled
  ``cfm_loss`` is finite. The tolerance is fixed here, before any compiled run. On the CPU this is a strict xfail
  (``BackendCompilerFailed``): CPU inductor in bogdan/ro-tts-gradtts (torch 2.6.0a0 nv24.12) cannot compile the
  U-Net with dynamic shapes for R1-spk either (``cannot determine truth value of Relational``; the encoder alone
  compiles; staria g2v4dev2-logs/diag.log, sha256 9bee75d6...79aa), so the check is the V100's.
- **(iii) fp32 everywhere.** round3_g2's resolved config trains with ``engine.mixed_precision: "no"``; every
  parameter is float32; in one training ``compute_loss`` and one NFE-4 synthesis, every tensor input and the output
  of every ``decoder.estimator`` call are float32 (``t`` included), and the three losses and the mel are float32.
"""

import os
import random
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from _g2_probe import batch_for  # noqa: E402
from _g2_probe import build as build_arm  # noqa: E402
from _g2_probe import cfg as arm_cfg  # noqa: E402

DEVICE = os.environ.get("GRADTTS_TEST_DEVICE", "cpu")
assert DEVICE in ("cpu", "cuda"), DEVICE
pytestmark = pytest.mark.skipif(DEVICE == "cuda" and not torch.cuda.is_available(), reason="needs a GPU")
COMPILE_RTOL, COMPILE_ATOL = 1e-5, 1e-6  # (ii), fixed before any compiled run


def _batch():
    return {k: v.to(DEVICE) for k, v in batch_for("round1_spk").items()}


def _losses(model, b):
    torch.manual_seed(5)
    random.seed(5)  # the decoder crop offsets
    return model.compute_loss(b["x"], b["x_lengths"], b["y"], b["y_lengths"], spk=b["spk"], out_size=172)


# === (i) D0b, the CUDA half ========================================================================================


def test_i_build_seeds_cuda_as_r1spk(monkeypatch):
    calls = []
    for name in ("manual_seed", "manual_seed_all"):
        original = getattr(torch.cuda, name)
        monkeypatch.setattr(
            torch.cuda, name, lambda seed, _name=name, _f=original: (calls.append((_name, int(seed))), _f(seed))[1]
        )
    seen = {}
    for arm in ("round3_g2", "round1_spk"):
        start = len(calls)
        build_arm(arm)
        seen[arm] = calls[start:]
    assert seen["round1_spk"], "set_seed seeds the CUDA generators: the spy must see that call"
    assert seen["round3_g2"] == seen["round1_spk"]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the CUDA RNG exists only with a GPU")
def test_i_cuda_rng_after_build_is_r1spks():
    torch.cuda.init()  # the generators exist before set_seed, so its seeding and any later one land at once
    states = {}
    for arm in ("round3_g2", "round1_spk"):
        _, _, _, cpu = build_arm(arm)
        states[arm] = (cpu, [s.clone() for s in torch.cuda.get_rng_state_all()])
    (cpu_g2, cuda_g2), (cpu_spk, cuda_spk) = states["round3_g2"], states["round1_spk"]
    assert torch.equal(cpu_g2, cpu_spk)
    assert cuda_g2 and len(cuda_g2) == len(cuda_spk)
    assert all(torch.equal(x, y) for x, y in zip(cuda_g2, cuda_spk, strict=True))


# === (ii) compile ==================================================================================================


@pytest.mark.xfail(
    DEVICE == "cpu",
    raises=torch._dynamo.exc.BackendCompilerFailed,
    strict=True,
    reason="CPU inductor can't compile the Grad-TTS U-Net with dynamic shapes (R1-spk too): the V100 check",
)
@pytest.mark.parametrize("mode", ["train", "eval"])
def test_ii_compiled_losses_match_eager(mode, monkeypatch):
    """Changed after the V100 P-gate run (2026-12-07, GPU 7, fork e7d50ab, log sha256 b611e821...): in train mode the
    compiled encoder's dropout draws from inductor's own RNG, not eager's, so the first version compared two random
    streams (dur 7.3e-2 apart). Diagnosis on GPU 6 (log sha256 20c437d5...): with inductor's ``fallback_random`` the
    compiled losses are 2.2e-7 from eager's (R1-spk the same), and in eval mode, default config, 2.5e-7. So: train
    mode with ``fallback_random`` (the same random stream), and eval mode with the default config (the config training
    uses, no random ops in the graph). The tolerance is unchanged."""
    import torch._inductor.config

    torch._dynamo.reset()
    if mode == "train":
        monkeypatch.setattr(torch._inductor.config, "fallback_random", True)
    c, _, model, _ = build_arm("round3_g2", "compile=inductor")
    assert tuple(c.engine.compile_targets) == ("encoder", "decoder.estimator")
    if DEVICE == "cuda":
        torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
    model = model.to(DEVICE).train(mode == "train")
    b = _batch()
    eager = [x.detach() for x in _losses(model, b)]
    for name in c.engine.compile_targets:  # as ro_tts_train.Engine compiles them
        sub = model.get_submodule(name)
        sub.forward = torch.compile(sub.forward, dynamic=c.engine.compile_dynamic, backend=c.engine.compile_backend)
    compiled = [x.detach() for x in _losses(model, b)]
    print(f"(ii) {DEVICE} {mode}: eager {[float(x) for x in eager]} compiled {[float(x) for x in compiled]}")
    assert torch.isfinite(compiled[2])
    for name, e, k in zip(("dur", "prior", "cfm_loss"), eager, compiled, strict=True):
        torch.testing.assert_close(k, e, rtol=COMPILE_RTOL, atol=COMPILE_ATOL, msg=lambda m, n=name: f"{n}: {m}")


# === (iii) fp32 everywhere =========================================================================================


def test_iii_fp32_everywhere():
    c = arm_cfg("round3_g2")
    assert c.engine.mixed_precision == "no"
    _, _, model, _ = build_arm("round3_g2")
    model = model.to(DEVICE)
    assert all(p.dtype == torch.float32 for p in model.parameters())
    seen = []
    hook = model.decoder.estimator.register_forward_hook(
        lambda m, args, out: seen.append(([a.dtype for a in args if isinstance(a, torch.Tensor)], out.dtype))
    )
    try:
        b = _batch()
        model.train()
        losses = _losses(model, b)
        model.eval()
        with torch.no_grad():
            _, mel, _ = model(b["x"], b["x_lengths"], n_timesteps=4, temperature=1.5, spk=b["spk"])
    finally:
        hook.remove()
    assert len(seen) == 1 + 4  # one training call, four Euler steps
    for dtypes, out in seen:
        assert len(dtypes) == 5 and all(d == torch.float32 for d in dtypes) and out == torch.float32, (dtypes, out)
    assert all(x.dtype == torch.float32 for x in losses) and mel.dtype == torch.float32
