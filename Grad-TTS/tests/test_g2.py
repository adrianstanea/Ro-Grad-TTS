"""G2: Grad-TTS trained with OT-CFM in place of score diffusion (research/35 §6; docs/collab/contract/G2-brief.md,
signed by THESIS 2026-12-06, brief 571a680, with the §10 answers in its header).

Pre-registered CPU gates. The criteria are the brief's §6, written here before the G2 code was run; the pinned values
were computed as stated next to them. ``round3_g2`` = ``round1_spk`` + ``model.objective: {name: cfm, sigma_min:
1.0e-4}``: the decoder (the same ``GradLogPEstimator2d``, no new parameters) is trained with Matcha's OT-CFM loss from
the start ``x_start = mu + eps`` and sampled with forward Euler over ``linspace(0, 1, n + 1)``.

- **D0, flag off = the base commit.** For round1, round1_marks, round1_spk, round2_s2 and round2_s5, the probe of
  ``tests/_g2_probe.py`` (state_dict, the global RNG state after the build, the resolved config and identity, a
  fixed-seed train-mode ``compute_loss`` with its three losses and every gradient, and a fixed-``item_seed`` CPU
  synthesis for every G1 solver: euler, dpmpp_2m, dpmpp_3m, ml_sde) equals, as sha256, what the same probe gave at
  the base Ro-Grad-TTS ``bc88149`` (``D0_BASE``). The existing arms' resolved configs and identities carry no
  ``objective`` key, and their decoders have ``objective`` None.
- **D0b, G2 moves nothing at build, and its step-1 draws are R1-spk's.** At the same seed the round3_g2
  ``state_dict`` (names, order, dtypes, bytes) and the global CPU RNG state after the build equal round1_spk's (the
  CUDA half is a P-gate). On step 1 through ``GradTTSAdapter.training_step`` after the engine's per-step reseed, the
  torch draws are exactly one ``torch.rand`` and one ``torch.randn`` in both arms; G2's ``t`` after the clamp equals
  R1-spk's ``t`` (the one ``loss_t`` gets), the ``eps`` G2's loss gets is its raw ``randn`` draw and equals R1-spk's
  raw ``z`` (both before any mask: R1-spk returns ``z * mask``, G2's ``eps`` is unmasked as Matcha's start noise is),
  the RNG state after the step and the duration and prior losses are R1-spk's. (That the start is ``mu + eps`` bit
  for bit is G2a's: Matcha gets ``z := mu + eps``.) With ``torch.rand`` forced to [0, 1,
  0.5], both arms clamp ``t`` to the same [1e-5, 1 - 1e-5, 0.5].
- **G2a, port exactness against our Matcha fork ``fa95827``.** ``matcha/models/components/flow_matching.py``,
  accepted only at its git blob ``07834c3f``, loaded with stub ``matcha`` modules for its two imports (``Decoder``
  and ``get_pylogger``, which ``BASECFM.compute_loss``/``solve_euler`` never touch: those two methods use only
  ``torch``, ``F.mse_loss``, ``self.sigma_min`` and ``self.estimator``, so the stubs cannot change their arithmetic).
  The Grad-TTS U-Net (a copy with the same weights, its Rezero gains set to 0.1 so the attention paths count) is
  wrapped to Matcha's ``estimator(x, mask, mu, t, spks, cond)`` signature with ``t`` reshaped to (b,). With the same
  x1, mask, mu and speaker embedding, and Matcha's ``t`` and start state injected (its ``torch.rand`` returns our
  clamped ``t`` as (b, 1, 1), its ``torch.randn_like`` returns ``mu + eps``, our ``eps``): ``Diffusion.compute_loss``
  under cfm equals ``BASECFM.compute_loss`` (loss, ``y``, every estimator gradient), and our draws are exactly
  ``rand(b)``, the clamp and ``randn(x1.shape)`` (the RNG state after it). ``Diffusion.forward`` under cfm equals
  ``solve_euler`` over ``linspace(0, 1, n + 1)`` at NFE 4 and 10 from the same start. Bitwise in fp32, batch 3
  (ragged) and batch 1 (Matcha's ``t.squeeze()`` is 0-d there), with and without the speaker MLP. ``G2A_SHA256``
  pins our outputs, so the port stays pinned to Matcha's bits when the reference file isn't at hand (it is found
  through ``G2_MATCHA_CFM``; absent, only the live comparison skips).
- **G2b, the exact-velocity solver toy** (``scripts/g2b_toy.py``). The structural facts: every endpoint error is
  finite, the errors fall strictly from NFE 4 to 10, 25, 50 and 100, and NFE 1000 is closer to the closed form than
  NFE 100. THE RULE (THESIS, research/35 §6.2, collab/thesis be249aa, set after the dry run; ``g2b_rule``), slow
  test: on every row the toy prints (s 0.5 and 2.0 x seeds 1-3, in fp32 and in fp64), the log-log slope of the
  relative endpoint error over NFE 4-100 is in [-1.1, -0.9] and the relative endpoint error at NFE 1000 is <= 2e-3.
- **Routing of mu's gradient (THESIS ruling C, research/35 §6.3, collab/thesis c93ef7b).** mu is detached in the
  target only: ``u = x1 - (1 - sigma_min) (mu.detach() + eps)``, while ``y = (1 - (1 - sigma_min) t) (mu + eps) + t
  x1`` and the estimator's mu conditioning keep mu's gradient, with the same ``eps`` in both. (i) On one G2 decoder
  loss (``Diffusion.compute_loss``, mu a leaf that requires grad), mu's gradient and every estimator gradient equal,
  bit for bit, an independent re-implementation in this file with mu detached in ``u`` only (same seed, same draws);
  the re-implementations without the detach (A) and with mu detached in ``y`` too (B) give another mu gradient (the
  test can tell the three apart). (ii) mu's gradient from ``cfm_loss`` is nonzero and finite, and on the whole
  round3_g2 model ``cfm_loss`` alone gives the encoder (``encoder.proj_m``, through mu) a nonzero, finite gradient.
  Forward values are unchanged by the detach: the G2a pins and the G2b rows are those of the code before it.
- **G2c, determinism and noise isolation.** (i) The same ``item_seed`` gives a bitwise-identical synthesis (encoder
  output, mel, alignment) twice in one process and in a second process; another seed gives another mel. (ii) G2's
  start state equals R1-spk's ``z`` for the item: with the samplers patched to return their start, the G2 and R1-spk
  models (the same weights at the same seed) start from the same tensor, on the model and through
  ``GradTTSBackend`` on a G2 export built from an R1-spk export (the same weights, the G2 config). (iii) A synthesis
  (model and backend) leaves the global RNG state unchanged. (iv) Refusals: under cfm, ``dpmpp_2m``, ``dpmpp_3m``
  and ``ml_sde`` (model and backend, the backend before its model is called) and ``stoc=True``. NFE is any integer
  type (``operator.index``: a numpy or 0-d torch integer gives the int's samples); a float, a bool or NFE < 1 is
  refused.
- **Legacy pipeline (``GradTTSRomanian``).** A G2 export loaded through ``GradTTSRomanian.from_local`` builds its
  decoder with the export's ``model.objective`` and synthesises through ``sample_euler_cfm`` (never
  ``reverse_diffusion``); the same weights under the R1-spk config go through ``reverse_diffusion``; a
  ``config_path`` whose ``objective`` contradicts the export's is refused; a round3_g2 engine checkpoint (no config
  in it) is refused unless the config states the objective, and then samples with the CFM Euler. ``inference.py``
  (a bare state dict, the upstream script) requires an explicit ``--objective score|cfm``.
- **Adaptation bases (``GradTTSAdapter.check_init``).** A G2 engine checkpoint records its arm (the adapter state:
  ``arm``, G2 only, so the other arms' checkpoints are unchanged). round3_g2 refuses a base whose arm it can't read
  (an R1-spk engine checkpoint file, bare weights); round1_spk refuses a round3_g2 engine checkpoint file; round3_g2
  accepts its own engine checkpoint and export.
- **Config.** round3_g2 is round1_spk except arm, run name, ``engine.run_dir``/``run_uid``/``experiment`` and the
  block, which enters the resolved config and the identity. Refused: the block on another arm, round3_g2 without
  it, ``name`` other than cfm, ``sigma_min`` outside (0, 1), a round3_g2 ``sigma_min`` other than 1e-4, an unknown
  key, the block with ``dp_stress`` or ``n_stress > 0``, round3_g2 with ``n_spks`` 1; ``Diffusion`` refuses a
  malformed objective and NFE < 1.
- **Logging (THESIS §10 answer 3).** G2 logs its decoder loss as ``cfm_loss``, not ``diff``/``diff_loss``; the total
  is still dur + prior + decoder loss. R1-spk's keys are unchanged.
- **Engine path.** round3_g2 trains 2 tiny CPU fp32 steps through ``train_engine.py``; the export records the block,
  the decoder moved from its init, every logged ``cfm_loss`` is finite and no row has ``diff`` or ``diff_loss``;
  ``check_backend`` passes at NFE 4 and 10, and the backend refuses a G1 solver for it.

    python tests/test_g2.py g2a          # G2a against the Matcha file in G2_MATCHA_CFM; prints G2A_SHA256
    python tests/test_g2.py g2c          # the G2c(i) digest (the second process)
"""

import copy
import hashlib
import importlib.util
import itertools
import json
import logging
import math
import os
import subprocess
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest
import torch
from pydantic import ValidationError

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
from pinned_threads import RECORDED_THREADS  # noqa: E402

from _g2_probe import ARMS, batch_for, fingerprint, probe  # noqa: E402
from _g2_probe import build as build_arm  # noqa: E402
from _g2_probe import cfg as arm_cfg  # noqa: E402
from gradtts_ro.adapter import GradTTSAdapter  # noqa: E402
from gradtts_ro.backend import GradTTSBackend, check_objective_solver  # noqa: E402
from gradtts_ro.model import samplers  # noqa: E402
from gradtts_ro.model.diffusion import Diffusion, Rezero  # noqa: E402
from test_backend import N_SPK, TINY, needs_manifest, train_rows  # noqa: E402

from ro_tts_infer.backend import item_seed  # noqa: E402
from ro_tts_infer.contracts import SamplingSpec, SynthItem  # noqa: E402
from ro_tts_train.engine import _reseed  # noqa: E402

CFM = {"name": "cfm", "sigma_min": 1e-4}
G1_SOLVERS = tuple(sorted(samplers.SOLVERS))  # dpmpp_2m, dpmpp_3m, ml_sde
TAU = 1.5  # the R1 inference pin (research/26 A9 h)

# --- D0 ------------------------------------------------------------------------------------------------------------
# PROVENANCE: tests/_g2_probe.py (sha256 37f75d40...1c07) run as a script inside a git archive of the base Ro-Grad-TTS
# bc88149 (/home/staria/bogdan/verify/g2v/.g2-base), with the umbrella 4bbc64d packages (tree g2v, a fresh archive),
# in bogdan/ro-tts-gradtts:latest (sha256:8d419e24a935) on staria via scripts/server/run_cpu.sh, CPU, GPUs masked
# (cuda False), 2026-12-06; the log confirms gradtts_ro was imported from the base tree
# (/home/staria/bogdan/verify/g2v-logs/d0-base-probe.log, sha256 3a99ad01...4211). The state, rng, config and
# identity values of round1, round1_marks, round2_s2 and round1_spk equal the pins in tests/test_s5_unchanged.py.
# After the ruff pass removed one blank line from the probe (sha256 01a10e92...21a4), the same base run gave the same
# JSON byte for byte (g2v-logs/d0-base-probe2.log, sha256 94c138a6...7307).
D0_BASE = {
    "round1": {
        "state": "b4423929a396f040ae6ad6b7807f3d366a6f500db0c6f46b50db2ccedd3e5038",
        "rng": "01cf20f72533b7fc0503f37597cd28e07d258c6175b30bd6ba4d5f0c5cbc9175",
        "config": "81edb50852f3cce064d6cb83cef0234daf3b930d9ca459de5585180d0ce8e063",
        "identity": "88ec1e1458fdbdd9408b85e1aa1e04c9c5f7d17a552e0d3644381359b7a699eb",
        "step0": "4c37d1679c65217d04641500bf43bd7dc818b2aabd1161a3018aa6f97131b13b",
        "synth": "b67d38b76dcbb794495b786e351c6709a2a5645a5d3803f0938d3668bca48a77",
    },
    "round1_marks": {
        "state": "b4423929a396f040ae6ad6b7807f3d366a6f500db0c6f46b50db2ccedd3e5038",
        "rng": "01cf20f72533b7fc0503f37597cd28e07d258c6175b30bd6ba4d5f0c5cbc9175",
        "config": "c1e100b5d6db2208d5d919d784ea24322937c0172b10ca130a927891c7173f1a",
        "identity": "021967db1c35556dec8bc434de246b50f51c8118199501604cf0847803aa0ed9",
        "step0": "4c37d1679c65217d04641500bf43bd7dc818b2aabd1161a3018aa6f97131b13b",
        "synth": "b67d38b76dcbb794495b786e351c6709a2a5645a5d3803f0938d3668bca48a77",
    },
    "round1_spk": {
        "state": "ecdec13d6aab0900037be3bf82357e7eb61b3f63e8a286841a3825d0fcb239bb",
        "rng": "3b4bc2cc1cc78bd1a69b384df463bfffd50025d0bb852ed67d46883e1eff35c2",
        "config": "87e4c9cbc2fd143892484ceffe82c710b24db77dec35fe38e3a3198070ed0587",
        "identity": "a9e80a5862ec50d1caac452aab24bedf1df140c31682ecfe421364de93e802e8",
        "step0": "98d90a18537a90a288a4d89040f095bba02a50de9f2011ef322a50191b4e167c",
        "synth": "c36d1cb7a631310da372d7f77682c83dc7c475c33af25c2647bfe129f5a1b3e2",
    },
    "round2_s2": {
        "state": "408c7e33e41888bfe73ee500140daee2ee7ebf1fc9d098fe49e8cfc1c5ef8a07",
        "rng": "204b3a26cb8a6a68a71668c1e81fb1ebf0f3022f993733362fc04d5388a8b7d7",
        "config": "b76eb0d8438c7564d6443899f9f69ba9599592e381c55a2cc6e576594233ec0d",
        "identity": "bfaf23052ded23521a9a4108a2b5b34dd3d5e80c0c7099990ca6327807818923",
        "step0": "baf6b5c43498f6a2f4b7f19003eec293813db0b1816206032f41076d023866f1",
        "synth": "5f650463dc1566205fad0fbfde0ac7e17ad1ccfc64e7ec244ebf4777407b005d",
    },
    "round2_s5": {
        "state": "e27e2ffa840b17ac00c9d5f3f1c5cc9f5998f96f37951a1c7b0f2250952a227a",
        "rng": "3b4bc2cc1cc78bd1a69b384df463bfffd50025d0bb852ed67d46883e1eff35c2",
        "config": "f4abf63cc014dd5cfaed03ae119f28059c2725d4fadccfdc4101c97f05967640",
        "identity": "409d379ceb2c472e2816270fe573e1b06cec0bb33873b021c61908b802911363",
        "step0": "19a396a0f0a67f343d4db5f41361a0c8b64feeb9b1b0701d5b2d4df6eb306945",
        "synth": "c36d1cb7a631310da372d7f77682c83dc7c475c33af25c2647bfe129f5a1b3e2",
    },
}

# --- G2a -----------------------------------------------------------------------------------------------------------
MATCHA_COMMIT = "fa95827"  # Ro-Matcha-TTS, the reference THESIS named (G2 brief §1)
MATCHA_PATH = "matcha/models/components/flow_matching.py"
MATCHA_BLOB = "07834c3f8216d770b0bc355aa9ebc5927d8614d5"  # git rev-parse fa95827:matcha/models/components/...
G2A_CASES = ((16, 3), (16, 1), (1, 3), (1, 1))  # (n_spks, batch)
G2A_INIT_SEED = 20261206
G2A_SEEDS = (11, 12)
G2A_NFES = (4, 10)
# computed by `python tests/test_g2.py g2a` (bitwise equality to Matcha asserted first, every case) against the
# reference at blob 07834c3f, in bogdan/ro-tts-gradtts:latest on staria, CPU, 2026-12-06 (log
# /home/staria/bogdan/verify/g2v-dev-logs/t2.log, a development tree; re-checked in the fresh archive tree).
# Image-dependent (REVIEW collab/review 1798cf1): these hashes reproduce only in that image's torch build (NGC
# 2.6.0a0); other torch builds give other float rounding, so test_g2a_port_outputs_pinned fails outside it. The
# image-independent check is test_g2a_port_is_matcha_bit_for_bit (ours equals the reference in the same process).
G2A_SHA256 = {
    (16, 3): "badca73da1503b7efc4ededbac21a6983efd962467045901d203a68e48b08ed5",
    (16, 1): "e11b30ef999ce268f6303e3ca167945708004cb78bd30e6590d6d0f20fa4181c",
    (1, 3): "e475d843c16abf7508456a7ae9d8be1ef70a99f3c016b05f596a0391b307e043",
    (1, 1): "7168f2583fc9ad20793f24018d8df885e46e24112b3109f0093c7c839f0cc9e3",
}


def _sha_tensors(named: dict) -> str:
    return fingerprint(sorted(named.items()))


# === D0 ============================================================================================================


@pytest.mark.cpu_threads(RECORDED_THREADS)  # tests/pinned_threads.py
@pytest.mark.parametrize("arm", ARMS)
def test_d0_flag_off_is_the_base_commit(arm):
    assert probe(arm) == D0_BASE[arm]


@pytest.mark.parametrize("arm", ARMS)
def test_d0_existing_arms_have_no_objective(arm):
    c, _, model, _ = build_arm(arm)
    assert c.model.objective is None and model.decoder.objective is None
    assert "objective" not in c.model_dump(mode="json")["model"]
    assert "objective" not in c.identity_config()["model"]


# === D0b ===========================================================================================================


def test_d0b_state_and_rng_are_r1spks():
    _, _, g2, rng_g2 = build_arm("round3_g2")
    _, _, spk, rng_spk = build_arm("round1_spk")
    a, b = g2.state_dict(), spk.state_dict()
    assert list(a) == list(b)
    for k, v in b.items():
        assert a[k].dtype == v.dtype and torch.equal(a[k], v), k
    assert torch.equal(rng_g2, rng_spk)
    assert g2.decoder.objective == CFM and spk.decoder.objective is None


def record_step(arm: str) -> dict:
    """Step 1 as the engine takes it (``_reseed(seed, 0)``, then ``GradTTSAdapter.training_step``), recording every
    ``torch.rand``/``torch.randn`` output, the ``t`` (and G2's ``eps``) the decoder's loss gets, the adapter's logs,
    and the RNG state after the step."""
    c, speakers, model, _ = build_arm(arm)
    adapter = GradTTSAdapter(c, speakers)
    rec = {"rand": [], "randn": [], "t": [], "eps": []}
    real_rand, real_randn = torch.rand, torch.randn

    def rand(*a, **k):
        out = real_rand(*a, **k)
        rec["rand"].append(out.detach().clone())
        return out

    def randn(*a, **k):
        out = real_randn(*a, **k)
        rec["randn"].append(out.detach().clone())
        return out

    dec = model.decoder
    if dec.objective is None:
        inner = dec.loss_t

        def spy(x0, mask, mu, t, spk=None):
            rec["t"].append(t.detach().clone())
            return inner(x0, mask, mu, t, spk)

        dec.loss_t = spy
    else:
        inner = dec.loss_cfm_t

        def spy(x1, mask, mu, t, eps, spk=None):
            rec["t"].append(t.detach().clone())
            rec["eps"].append(eps.detach().clone())
            return inner(x1, mask, mu, t, eps, spk)

        dec.loss_cfm_t = spy
    model.train()
    batch = batch_for("round1_spk")  # built outside the spies: its own generator draws are not the model's
    _reseed(c.engine.effective_data_seed, 0)  # the engine's per-step reseed before step 1
    with mock.patch.object(torch, "rand", rand), mock.patch.object(torch, "randn", randn):
        loss, logs = adapter.training_step(model, batch)
    rec["rng"] = torch.get_rng_state()
    rec["loss"], rec["logs"] = loss.detach(), {k: v.detach() for k, v in logs.items()}
    return rec


@pytest.fixture(scope="module")
def steps():
    return {arm: record_step(arm) for arm in ("round3_g2", "round1_spk")}


def test_d0b_step1_draws_are_r1spks(steps):
    g2, spk = steps["round3_g2"], steps["round1_spk"]
    for r in (g2, spk):
        assert len(r["rand"]) == 1 and len(r["randn"]) == 1 and len(r["t"]) == 1
    assert torch.equal(g2["t"][0], spk["t"][0])  # t after the clamp
    assert torch.equal(g2["randn"][0], spk["randn"][0])  # eps vs R1-spk's z, both before any mask
    assert len(g2["eps"]) == 1 and torch.equal(g2["eps"][0], g2["randn"][0])  # the loss gets the raw draw
    assert torch.equal(g2["rng"], spk["rng"])
    for k in ("dur", "prior"):
        assert torch.equal(g2["logs"][k], spk["logs"][k]), k


def _decoder_t(dec: Diffusion, forced: torch.Tensor) -> torch.Tensor:
    """The ``t`` the decoder's loss gets when ``torch.rand`` returns ``forced``."""
    got = []
    if dec.objective is None:
        inner = dec.loss_t
        dec.loss_t = lambda x0, mask, mu, t, spk=None: got.append(t) or inner(x0, mask, mu, t, spk)
    else:
        inner = dec.loss_cfm_t
        dec.loss_cfm_t = lambda x1, mask, mu, t, eps, spk=None: got.append(t) or inner(x1, mask, mu, t, eps, spk)
    x1, mask, mu, spk = g2a_inputs(16, 3)
    with mock.patch.object(torch, "rand", lambda *a, **k: forced.clone()):
        dec.compute_loss(x1, mask, mu, spk)
    (t,) = got
    return t


def test_d0b_t_is_clamped_as_r1spk():
    forced = torch.tensor([0.0, 1.0, 0.5])
    t_g2 = _decoder_t(build_arm("round3_g2")[2].decoder, forced)
    t_spk = _decoder_t(build_arm("round1_spk")[2].decoder, forced)
    assert torch.equal(t_g2, t_spk)
    assert torch.equal(t_spk, torch.clamp(forced, 1e-5, 1.0 - 1e-5)) and t_spk[0] > 0 and t_spk[1] < 1


# === Logging (THESIS §10 answer 3) =================================================================================


def test_g2_logs_cfm_loss_and_r1spk_is_unchanged(steps):
    g2, spk = steps["round3_g2"], steps["round1_spk"]
    assert set(g2["logs"]) == {"dur", "prior", "cfm_loss"}
    assert set(spk["logs"]) == {"dur", "prior", "diff"}
    for r in (g2, spk):
        assert torch.equal(r["loss"], sum(r["logs"].values(), torch.zeros(())))
    assert math.isfinite(float(g2["logs"]["cfm_loss"]))


# === G2a ===========================================================================================================


def git_blob_sha(path: Path) -> str:
    data = path.read_bytes()
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


class _NoDecoder:  # stands in for matcha.models.components.decoder.Decoder: BASECFM never builds one
    def __init__(self, *args, **kwargs):
        raise RuntimeError("G2a uses BASECFM with the Grad-TTS U-Net, never Matcha's Decoder")


def load_matcha(path: Path):
    """Our Matcha fork's flow_matching.py, accepted only at its git blob. Its two imports (``Decoder``,
    ``get_pylogger``) are stubbed for the load only; ``BASECFM.compute_loss``/``solve_euler`` use neither."""
    blob = git_blob_sha(path)
    if blob != MATCHA_BLOB:
        raise ValueError(f"{path}: git blob {blob} != {MATCHA_BLOB} ({MATCHA_PATH} at {MATCHA_COMMIT})")
    names = ("matcha", "matcha.models", "matcha.models.components", "matcha.models.components.decoder",
             "matcha.utils", "matcha.utils.pylogger")  # fmt: skip
    stubs = {n: types.ModuleType(n) for n in names}
    stubs["matcha.models.components.decoder"].Decoder = _NoDecoder
    stubs["matcha.utils.pylogger"].get_pylogger = logging.getLogger
    with mock.patch.dict(sys.modules, stubs):
        spec = importlib.util.spec_from_file_location("g2_matcha_flow_matching", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    return module


class MatchaSignature(torch.nn.Module):
    """The Grad-TTS U-Net behind Matcha's ``estimator(x, mask, mu, t, spks, cond)``: ``t`` (0-d or (b,)) reshaped to
    (b,), as G2's sampler passes it."""

    def __init__(self, unet):
        super().__init__()
        self.unet = unet

    def forward(self, x, mask, mu, t, spks=None, cond=None):
        assert cond is None
        return self.unet(x, mask, mu, t.reshape(-1).expand(x.shape[0]), spks)


class _Injected:
    """Stands in for the Matcha module's ``torch`` during one ``compute_loss``: ``rand`` returns the injected ``t``
    (b, 1, 1), ``randn_like`` the injected start state; everything else is torch."""

    def __init__(self, t, z):
        self.t, self.z = t, z

    def __getattr__(self, name):
        return getattr(torch, name)

    def rand(self, size, device=None, dtype=None):
        assert list(size) == list(self.t.shape) and dtype == self.t.dtype
        return self.t

    def randn_like(self, x):
        assert x.shape == self.z.shape
        return self.z


def g2a_inputs(n_spks: int, batch: int):
    """x1, mask (b, 1, T), mu and the speaker embedding (b, 64) or None: ragged, x1 and mu zero on the padding (as
    the crop and the alignment leave them)."""
    g = torch.Generator().manual_seed(31)
    lengths = torch.tensor([40, 23, 33]) if batch == 3 else torch.tensor([28])
    t_max = 40 if batch == 3 else 28
    mask = (torch.arange(t_max)[None, :] < lengths[:, None]).float().unsqueeze(1)
    x1 = 2.0 * torch.randn(batch, 80, t_max, generator=g) * mask
    mu = torch.randn(batch, 80, t_max, generator=g) * mask
    spk = torch.randn(batch, 64, generator=g) if n_spks > 1 else None
    return x1, mask, mu, spk


def ours(n_spks: int) -> Diffusion:
    """A full-width G2 decoder (dim 64), stock init after a fixed seed, Rezero gains 0.1 (so the attention counts)."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(G2A_INIT_SEED)
        dec = Diffusion(80, 64, n_spks, 64, 0.05, 20.0, 1000, objective=dict(CFM))
    with torch.no_grad():
        for m in dec.modules():
            if isinstance(m, Rezero):
                m.g.fill_(0.1)
    return dec


def start_state(mu: torch.Tensor) -> torch.Tensor:
    """An inference start ``mu + eps / tau`` (eps from a fixed generator), as ``GradTTS.forward`` builds it."""
    eps = torch.randn(mu.shape, generator=torch.Generator().manual_seed(41))
    return mu + eps / TAU


def g2a_outputs(dec: Diffusion, n_spks: int, batch: int) -> dict:
    """Ours: losses, ``y``, every gradient and the RNG state after each loss (seeds 11, 12), and the samples."""
    x1, mask, mu, spk = g2a_inputs(n_spks, batch)
    out = {}
    dec.train()
    for s in G2A_SEEDS:
        dec.zero_grad(set_to_none=True)
        torch.manual_seed(s)
        loss, y = dec.compute_loss(x1, mask, mu, spk)
        loss.backward()
        out[f"{s}/loss"], out[f"{s}/y"], out[f"{s}/rng"] = loss.detach(), y.detach(), torch.get_rng_state()
        out |= {f"{s}/grad/{n}": p.grad.clone() for n, p in dec.named_parameters()}
    dec.eval()
    z = start_state(mu)
    for n in G2A_NFES:
        out[f"sample/{n}"] = dec(z, mask, mu, n, spk=spk)
    return out


def matcha_outputs(matcha, unet, n_spks: int, batch: int) -> dict:
    """Matcha's ``BASECFM`` with the U-Net, the same inputs, and our draws injected: ``t = clamp(rand(b))`` then
    ``eps = randn(x1.shape)`` from the same seed, ``z := mu + eps``."""
    x1, mask, mu, spk = g2a_inputs(n_spks, batch)
    cfm = matcha.BASECFM(80, SimpleNamespace(solver="euler", sigma_min=CFM["sigma_min"]), n_spks=n_spks, spk_emb_dim=64)
    cfm.estimator = MatchaSignature(unet)
    out = {}
    cfm.train()
    for s in G2A_SEEDS:
        cfm.zero_grad(set_to_none=True)
        torch.manual_seed(s)
        t = torch.clamp(torch.rand(batch, dtype=x1.dtype), 1e-5, 1.0 - 1e-5)
        eps = torch.randn(x1.shape, dtype=x1.dtype)
        rng = torch.get_rng_state()
        with mock.patch.object(matcha, "torch", _Injected(t.view(batch, 1, 1), mu + eps)):
            loss, y = cfm.compute_loss(x1, mask, mu, spks=spk)
        loss.backward()
        out[f"{s}/loss"], out[f"{s}/y"], out[f"{s}/rng"] = loss.detach(), y.detach(), rng
        out |= {f"{s}/grad/estimator.{n}": p.grad.clone() for n, p in unet.named_parameters()}
    cfm.eval()
    z = start_state(mu)
    with torch.no_grad():
        for n in G2A_NFES:
            t_span = torch.linspace(0, 1, n + 1, device=mu.device)
            out[f"sample/{n}"] = cfm.solve_euler(z, t_span=t_span, mu=mu, mask=mask, spks=spk, cond=None)
    return out


def g2a_compare(matcha, n_spks: int, batch: int) -> str:
    """Assert bitwise equality to Matcha for one case; return the digest of our outputs."""
    dec = ours(n_spks)
    unet = copy.deepcopy(dec.estimator)
    oa, ob = g2a_outputs(dec, n_spks, batch), matcha_outputs(matcha, unet, n_spks, batch)
    assert oa.keys() == ob.keys()
    for k in oa:
        assert oa[k].dtype == ob[k].dtype and torch.equal(oa[k], ob[k]), f"n_spks {n_spks} batch {batch}: {k}"
    assert all(v.dtype == torch.float32 for k, v in oa.items() if not k.endswith("/rng"))
    return _sha_tensors(oa)


def matcha_file() -> Path | None:
    path = os.environ.get("G2_MATCHA_CFM")
    return Path(path) if path and Path(path).exists() else None


@pytest.fixture(scope="module")
def matcha():
    path = matcha_file()
    if path is None:
        pytest.skip(f"set G2_MATCHA_CFM to {MATCHA_PATH} of Ro-Matcha-TTS {MATCHA_COMMIT} (blob {MATCHA_BLOB})")
    return load_matcha(path)


@pytest.mark.cpu_threads(RECORDED_THREADS)  # tests/pinned_threads.py
@pytest.mark.parametrize(("n_spks", "batch"), G2A_CASES)
def test_g2a_port_is_matcha_bit_for_bit(matcha, n_spks, batch):
    assert g2a_compare(matcha, n_spks, batch) == G2A_SHA256[n_spks, batch]


@pytest.mark.cpu_threads(RECORDED_THREADS)  # tests/pinned_threads.py
@pytest.mark.parametrize(("n_spks", "batch"), G2A_CASES)
def test_g2a_port_outputs_pinned(n_spks, batch):
    """The G2A outputs equal the pinned hashes. Valid only in bogdan/ro-tts-gradtts (torch 2.6.0a0, NGC): the pins
    are that build's float rounding and differ under other torch builds (see G2A_SHA256)."""
    assert _sha_tensors(g2a_outputs(ours(n_spks), n_spks, batch)) == G2A_SHA256[n_spks, batch]


def test_g2a_reference_blob_is_checked(tmp_path):
    fake = tmp_path / "flow_matching.py"
    fake.write_text("# not the reference\n")
    with pytest.raises(ValueError, match="git blob"):
        load_matcha(fake)


# === Routing of mu's gradient (THESIS ruling C) ====================================================================


def reference_cfm_loss(est, x1, mask, mu, spk, seed: int, route: str) -> torch.Tensor:
    """An independent OT-CFM loss (not ``Diffusion``'s code): R1-spk's draws from ``seed`` (``rand(b)``, the clamp,
    ``randn(x1.shape)``), the start ``mu + eps``, and mu routed per ``route``: "C" (THESIS's ruling) detaches mu in
    the target ``u`` only; "A" detaches nothing; "B" detaches mu in ``y`` and ``u`` (only the conditioning keeps it)."""
    sigma = CFM["sigma_min"]
    torch.manual_seed(seed)
    t = torch.clamp(torch.rand(x1.shape[0], dtype=x1.dtype), 1e-5, 1.0 - 1e-5)
    eps = torch.randn(x1.shape, dtype=x1.dtype)
    mu_path = mu.detach() if route == "B" else mu
    mu_target = mu if route == "A" else mu.detach()
    tt = t[:, None, None]
    y = (1 - (1 - sigma) * tt) * (mu_path + eps) + tt * x1
    u = x1 - (1 - sigma) * (mu_target + eps)
    v = est(y, mask, mu, t, spk)
    return torch.nn.functional.mse_loss(v, u * mask, reduction="sum") / (mask.sum() * x1.shape[1])


def _mu_routing(base: Diffusion, route: str | None, seed: int = 11):
    """(mu's gradient, the estimator's gradients) from one decoder loss on a copy of ``base``: ours (``route`` None)
    or the reference."""
    x1, mask, mu, spk = g2a_inputs(16, 3)
    mu = mu.clone().requires_grad_(True)
    dec = copy.deepcopy(base)
    dec.train()
    if route is None:
        torch.manual_seed(seed)
        loss, _ = dec.compute_loss(x1, mask, mu, spk)
    else:
        loss = reference_cfm_loss(dec.estimator, x1, mask, mu, spk, seed, route)
    loss.backward()
    return mu.grad, {n: p.grad for n, p in dec.estimator.named_parameters()}


def test_mu_is_detached_in_the_target_only():
    """(i) ours == the ruling-C reference, bit for bit; A and B give other mu gradients. (ii) mu's gradient is
    nonzero and finite."""
    base = ours(16)
    got_mu, got_est = _mu_routing(base, None)
    want_mu, want_est = _mu_routing(base, "C")
    assert torch.equal(got_mu, want_mu)
    assert got_est.keys() == want_est.keys() and all(torch.equal(got_est[k], want_est[k]) for k in got_est)
    for other in ("A", "B"):
        assert not torch.equal(_mu_routing(base, other)[0], want_mu), other
    assert torch.isfinite(got_mu).all() and got_mu.abs().sum() > 0


def test_cfm_loss_alone_reaches_the_encoder():
    """(ii) on the whole round3_g2 model: ``cfm_loss`` alone gives ``encoder.proj_m`` (mu's last layer) a nonzero,
    finite gradient."""
    import random

    _, _, model, _ = build_arm("round3_g2")
    b = batch_for("round1_spk")
    model.train()
    torch.manual_seed(5)
    random.seed(5)
    _, _, cfm = model.compute_loss(
        b["x"], b["x_lengths"], b["y"], b["y_lengths"], spk=b["spk"], out_size=172, stress=None
    )
    cfm.backward()
    for name in ("encoder.proj_m.weight", "encoder.proj_m.bias"):
        g = dict(model.named_parameters())[name].grad
        assert g is not None and torch.isfinite(g).all() and g.abs().sum() > 0, name


# === G2b ===========================================================================================================


def _toy():
    spec = importlib.util.spec_from_file_location("g2b_toy", ROOT / "scripts" / "g2b_toy.py")
    toy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(toy)
    return toy


def test_g2b_structural():
    """G2b's structural facts (the rule is ``test_g2b_rule``): finite errors, strictly falling over NFE 4,
    10, 25, 50, 100, and NFE 1000 closer to the closed form than NFE 100, through ``Diffusion.forward``."""
    toy = _toy()
    assert toy.NFES == (4, 10, 25, 50, 100) and toy.NFE_FINE == 1000
    for dtype in (torch.float64, torch.float32):
        row = toy.run(seed=1, s=toy.SCALES[0], dtype=dtype)
        errs = [row["rel_err"][str(n)] for n in toy.NFES]
        assert all(math.isfinite(e) for e in errs) and math.isfinite(row["rel_err"][str(toy.NFE_FINE)])
        assert all(a > b for a, b in itertools.pairwise(errs)), (dtype, errs)
        assert row["rel_err"][str(toy.NFE_FINE)] < errs[-1], dtype


@pytest.mark.slow
def test_g2b_rule():
    """G2b (THESIS rule, research/35 §6.2, collab/thesis be249aa): every row of the toy (s 0.5 and 2.0 x seeds 1-3, fp32
    and fp64) has its NFE 4-100 log-log slope in [-1.1, -0.9] and its NFE 1000 relative error <= 2e-3."""
    toy = _toy()
    assert (toy.NFES, toy.NFE_FINE, toy.SEEDS, toy.SCALES, toy.SIGMA_MIN) == (
        (4, 10, 25, 50, 100), 1000, (1, 2, 3), (0.5, 2.0), 1e-4
    )  # fmt: skip
    assert (toy.SLOPE_RANGE, toy.REL_ERR_FINE_MAX) == ((-1.1, -0.9), 2e-3)
    rows = toy.rows()
    assert len(rows) == 12 and {(r["s"], r["seed"], r["dtype"]) for r in rows} == {
        (s, seed, d) for s in (0.5, 2.0) for seed in (1, 2, 3) for d in ("float32", "float64")
    }
    for row in rows:
        verdict = toy.g2b_rule(row)
        assert verdict == {"slope": True, "rel_err_nfe_1000": True}, (row, verdict)
    bad = dict(rows[0], slope_rel_err_nfe_4_100=-0.85)
    assert toy.g2b_rule(bad)["slope"] is False  # the rule can fail
    assert toy.g2b_rule(dict(rows[0], rel_err={**rows[0]["rel_err"], "1000": 2.1e-3}))["rel_err_nfe_1000"] is False


# === G2c ===========================================================================================================


def _forward(model, b, seed_item="g2c-item", nfe=10, **kwargs):
    gen = torch.Generator().manual_seed(item_seed(7, seed_item))
    return model(b["x"], b["x_lengths"], n_timesteps=nfe, temperature=TAU, spk=b.get("spk"), generator=gen, **kwargs)


def g2c_digest() -> str:
    """The G2 model at seed 1: one fixed synthesis (encoder output, mel, alignment)."""
    _, _, model, _ = build_arm("round3_g2")
    model.eval()
    enc, dec, attn = _forward(model, batch_for("round1_spk"))
    return _sha_tensors({"enc": enc, "dec": dec, "attn": attn})


def test_g2c_same_item_seed_same_mel_in_and_across_processes():
    first, second = g2c_digest(), g2c_digest()
    assert first == second
    env = os.environ | {"PYTHONPATH": os.pathsep.join([str(ROOT), os.environ.get("PYTHONPATH", "")])}
    res = subprocess.run(
        [sys.executable, str(Path(__file__)), "g2c"], cwd=ROOT, env=env, capture_output=True, text=True, timeout=900
    )
    assert res.returncode == 0, res.stderr[-3000:]
    assert res.stdout.strip().splitlines()[-1] == first
    _, _, model, _ = build_arm("round3_g2")
    model.eval()
    b = batch_for("round1_spk")
    assert not torch.equal(_forward(model, b)[1], _forward(model, b, seed_item="another-item")[1])


def _capture_start(model) -> list:
    """Patch the model's sampler (G2: ``sample_euler_cfm``; R1-spk: ``reverse_diffusion``) to record its start state
    and return it."""
    starts = []
    dec = model.decoder
    if dec.objective is None:
        dec.reverse_diffusion = lambda z, *a, **k: starts.append(z.clone()) or z
    else:
        dec.sample_euler_cfm = lambda z, *a, **k: starts.append(z.clone()) or z
    return starts


def test_g2c_start_state_is_r1spks_and_the_global_rng_is_untouched():
    _, _, g2, _ = build_arm("round3_g2")
    _, _, spk, _ = build_arm("round1_spk")
    g2.eval(), spk.eval()
    b = batch_for("round1_spk")
    torch.manual_seed(77)
    before = torch.get_rng_state()
    _forward(g2, b)  # (iii) the real sampler
    assert torch.equal(before, torch.get_rng_state())
    s_g2, s_spk = _capture_start(g2), _capture_start(spk)
    out_g2, out_spk = _forward(g2, b), _forward(spk, b)
    assert len(s_g2) == 1 and len(s_spk) == 1 and torch.equal(s_g2[0], s_spk[0])  # (ii)
    assert all(torch.equal(x, y) for x, y in zip(out_g2, out_spk, strict=True))


def test_g2c_model_refusals():
    _, _, g2, _ = build_arm("round3_g2")
    g2.eval()
    b = batch_for("round1_spk")
    for solver in G1_SOLVERS:
        with pytest.raises(ValueError, match="objective cfm"):
            _forward(g2, b, solver=solver)
    with pytest.raises(ValueError, match="stoc"):  # without a generator: the decoder refuses it
        g2(b["x"], b["x_lengths"], n_timesteps=4, temperature=TAU, stoc=True, spk=b["spk"])
    with pytest.raises(ValueError, match="stoc"):
        _forward(g2, b, stoc=True)
    dec = g2.decoder
    z = torch.zeros(1, 80, 8)
    mask = torch.ones(1, 1, 8)
    spk = torch.zeros(1, 64)  # a valid call but for the refused argument: a missing refusal would sample
    with pytest.raises(ValueError, match="stoc"):
        dec(z, mask, z, 4, stoc=True, spk=spk)
    for n in (0, -1, 2.0, True, torch.tensor(4.0), np.int64(0)):
        with pytest.raises(ValueError, match="n_timesteps"):
            dec(z, mask, z, n, spk=spk)
    dec(z, mask, z, 2, spk=spk)  # the same call with a valid NFE samples


def test_g2c_nfe_takes_any_integer_type():
    """``operator.index``: a numpy or 0-d torch integer NFE gives exactly the int's samples."""
    dec = ours(16).eval()
    _, mask, mu, spk = g2a_inputs(16, 3)
    z = start_state(mu)
    want = dec(z, mask, mu, 4, spk=spk)
    for n in (np.int64(4), np.int32(4), torch.tensor(4)):
        assert torch.equal(dec(z, mask, mu, n, spk=spk), want), type(n)


def spec(solver: str, nfe: int = 4) -> SamplingSpec:
    """A sampling spec with ``solver`` set past ``SamplingSpec``'s Literal (it doesn't list the G1 solvers)."""
    return SamplingSpec(seed=7, nfe=nfe, temperature=TAU).model_copy(update={"solver": solver})


def test_g2c_backend_solver_check():
    g2, spk = arm_cfg("round3_g2"), arm_cfg("round1_spk")
    for solver in G1_SOLVERS:
        with pytest.raises(ValueError, match="native/euler only"):
            check_objective_solver(g2, spec(solver))
        check_objective_solver(spk, spec(solver))
    for solver in ("native", "euler"):
        check_objective_solver(g2, spec(solver))


@pytest.mark.parametrize(
    "objective",
    [{"name": "ddpm", "sigma_min": 1e-4}, {"name": "cfm", "sigma_min": 0.0}, {"name": "cfm", "sigma_min": 1.0},
     {"name": "cfm"}, {"name": "cfm", "sigma_min": 1e-4, "seed": 1}, "cfm", {"name": "cfm", "sigma_min": "1e-4"}],
)  # fmt: skip
def test_diffusion_refuses_a_malformed_objective(objective):
    with pytest.raises(ValueError, match="objective"):
        Diffusion(80, 16, objective=objective)


# --- G2c(ii) through the backend: a G2 export built from an R1-spk export -------------------------------------------


def make_g2_export(root: Path, *extra: str) -> Path:
    """A genuine round3_g2 ro_tts.export/1 file: train_engine.py, tiny dims, 2 steps on one real round1 row of each of
    N_SPK speakers (tests/test_backend.make_export's recipe for round1_spk), CPU fp32, eager."""
    manifests = root / "manifests"
    manifests.mkdir(parents=True)
    rows = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in train_rows("round1_spk"))
    for split in ("train", "val"):
        (manifests / f"{split}.jsonl").write_text(rows, encoding="utf-8")
    run_dir = root / "run"
    cmd = [
        sys.executable, "train_engine.py", "experiment=round3_g2", "seed=3", f"data.manifest_dir={manifests}", *TINY,
        f"model.n_spks={N_SPK}", "engine.batch_size=2", "engine.max_steps=2", "engine.save_every=2",
        "engine.log_every=1", "engine.num_workers=0", f"engine.run_dir={run_dir}", "engine.deterministic=false",
        "compile=eager", *extra,
    ]  # fmt: skip
    env = dict(os.environ)
    env.pop("MLFLOW_TRACKING_URI", None)
    res = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True, timeout=1800)
    assert res.returncode == 0, res.stdout[-2000:] + res.stderr[-4000:]
    index = json.loads((run_dir / "exports" / "index.json").read_text())
    assert [e["step"] for e in index["exports"]] == [2]
    return run_dir / "exports" / index["exports"][0]["file"]


def export_cfg(config: dict):
    """An export's resolved config as a ``TrainConfig`` (without the speaker state train_engine.py adds)."""
    from gradtts_ro.backend import SPEAKER_STATE_KEYS
    from gradtts_ro.config import TrainConfig

    return TrainConfig.model_validate({k: v for k, v in config.items() if k not in SPEAKER_STATE_KEYS})


def g2_export_from(r1_path: Path, dst: Path) -> Path:
    """The R1-spk export with the round3_g2 config: every weight is R1-spk's (G2 adds no parameter)."""
    raw = torch.load(r1_path, weights_only=True)
    c = copy.deepcopy(raw["config"])
    c["arm"], c["run_name"] = "round3_g2", "gradtts-round3_g2-seed3"
    c["model"]["objective"] = dict(CFM)
    export_cfg(c)
    raw["config"] = c
    torch.save(raw, dst)
    return dst


@pytest.fixture(scope="module")
def exports(tmp_path_factory):
    from test_backend import make_export

    r1 = make_export(tmp_path_factory.mktemp("r1spk"), "round1_spk")
    return {"r1": r1, "g2": g2_export_from(r1, tmp_path_factory.mktemp("g2") / "g2.pt")}


@needs_manifest
def test_g2c_backend_start_state_is_r1spks(exports):
    r1, g2 = GradTTSBackend(), GradTTSBackend()
    r1.load(exports["r1"], device="cpu", dtype="float32")
    g2.load(exports["g2"], device="cpu", dtype="float32")
    assert g2.model.decoder.objective == CFM and r1.model.decoder.objective is None
    code = sorted(r1.export.speaker_ids)[1]
    item = SynthItem("rotts-0001", "Bună ziua, ce mai faci?", speaker=code)
    sampling = SamplingSpec(seed=7, nfe=10, temperature=TAU)
    torch.manual_seed(4321)
    before = torch.get_rng_state()
    (real,) = g2.synthesise([item], sampling)  # (iii) through the backend, the real sampler
    assert torch.equal(before, torch.get_rng_state()) and real.failure is None
    (want,) = r1.synthesise([item], sampling)
    assert not (real.mel.shape == want.mel.shape and (real.mel == want.mel).all())  # a different sampler
    s_g2, s_r1 = _capture_start(g2.model), _capture_start(r1.model)
    (a,), (b,) = g2.synthesise([item], sampling), r1.synthesise([item], sampling)
    assert len(s_g2) == 1 and len(s_r1) == 1 and torch.equal(s_g2[0], s_r1[0])  # (ii)
    assert a.mel.shape == b.mel.shape and (a.mel == b.mel).all()


@pytest.fixture(scope="module")
def g2_run(tmp_path_factory) -> Path:
    """The export of one genuine 2-step round3_g2 engine run (its checkpoints are beside it, in ``run/checkpoints``)."""
    return make_g2_export(tmp_path_factory.mktemp("g2_run"))


@needs_manifest
def test_g2_trains_through_the_engine_and_synthesises(g2_run):
    """round3_g2 end to end on the CPU: 2 engine steps write an export whose config records the block; the decoder
    moved from its init; the logged decoder loss is ``cfm_loss`` (finite), never ``diff``/``diff_loss``;
    check_backend passes at NFE 4 and 10; the backend refuses a G1 solver before calling the model."""
    from accelerate.utils import set_seed

    from ro_tts_infer.export import read_export
    from ro_tts_infer.testing import check_backend

    path = g2_run
    raw = torch.load(path, weights_only=True)
    assert raw["config"]["arm"] == "round3_g2" and raw["config"]["model"]["objective"] == CFM
    c = export_cfg(raw["config"])
    with torch.random.fork_rng(devices=[]):
        set_seed(c.seed)  # as the engine builds
        init = GradTTSAdapter(c, read_export(path).speaker_map).build_model().state_dict()
    assert set(raw["model"]) == set(init)
    k = "decoder.estimator.final_conv.weight"
    assert not torch.equal(raw["model"][k], init[k])
    rows = [json.loads(line) for line in (path.parents[1] / "metrics.jsonl").read_text().splitlines() if line]
    train = [r for r in rows if "loss" in r]
    assert len(train) == 2 and all(math.isfinite(r["cfm_loss"]) for r in train)
    assert not any(key in r for r in rows for key in ("diff", "diff_loss"))
    for nfe in (4, 10):
        summary = check_backend(GradTTSBackend, path, sampling=SamplingSpec(seed=7, nfe=nfe, temperature=TAU))
        assert summary["items"] == 3 and all(n > 0 for n in summary["frames"].values())
    b = GradTTSBackend()
    b.load(path, device="cpu", dtype="float32")
    calls = []
    b.model.forward = lambda *a, **k: calls.append(1)
    item = SynthItem("rotts-0001", "Bună ziua.", speaker=sorted(b.export.speaker_ids)[0])
    for solver in G1_SOLVERS:
        with pytest.raises(ValueError, match="native/euler only"):
            list(b.synthesise([item], spec(solver)))
    assert not calls


# --- adaptation bases (check_init) ----------------------------------------------------------------------------------


def last_checkpoint_path(export_path: Path) -> Path:
    """The newest engine checkpoint of the run that wrote ``export_path``."""
    folder = export_path.parents[1] / "checkpoints"
    return folder / json.loads((folder / "manifest.json").read_text())["generations"][-1]["file"]


def last_checkpoint(export_path: Path) -> dict:
    return torch.load(last_checkpoint_path(export_path), weights_only=True)


@needs_manifest
def test_adaptation_bases_and_the_g2_arm(g2_run, exports):
    from ro_tts_data.speakers import SpeakerMap

    r1_ckpt, g2_ckpt = last_checkpoint(exports["r1"]), last_checkpoint(g2_run)
    assert g2_ckpt["adapter"]["arm"] == "round3_g2" and "arm" not in r1_ckpt["adapter"]  # only G2's records it
    r1_map, g2_map = SpeakerMap.from_checkpoint(r1_ckpt), SpeakerMap.from_checkpoint(g2_ckpt)
    g2_on_r1 = GradTTSAdapter(arm_cfg("round3_g2"), r1_map)
    with pytest.raises(RuntimeError, match="records no arm"):
        g2_on_r1.check_init(r1_ckpt)  # an R1-spk engine checkpoint file
    with pytest.raises(RuntimeError, match="records no arm"):
        g2_on_r1.check_init(dict(r1_ckpt["model"]))  # bare weights
    with pytest.raises(RuntimeError, match="trained for arm round3_g2"):
        GradTTSAdapter(arm_cfg("round1_spk"), g2_map).check_init(g2_ckpt)  # the reverse
    g2 = GradTTSAdapter(arm_cfg("round3_g2"), g2_map)
    g2.check_init(g2_ckpt)  # its own engine checkpoint
    g2.check_init(torch.load(g2_run, weights_only=True))  # its own export
    GradTTSAdapter(arm_cfg("round1_spk"), r1_map).check_init(r1_ckpt)  # unchanged for R1-spk


# --- the legacy pipeline (GradTTSRomanian) -------------------------------------------------------------------------


class _StubVocoder(torch.nn.Module):
    """Stands in for HiFi-GAN (no weights): the pipeline test is about the acoustic model's sampler."""

    def __init__(self, h):
        super().__init__()

    def remove_weight_norm(self):
        pass

    def forward(self, mel):
        return torch.zeros(1, 1, mel.shape[-1] * 256)


def _pipeline(tmp_path, monkeypatch, model_path: Path, **config):
    from gradtts_ro import pipeline

    monkeypatch.setattr(pipeline, "HiFiGAN", _StubVocoder)
    torch.save({"generator": {}}, tmp_path / "vocoder.pt")
    (tmp_path / "vocoder.json").write_text("{}")
    tiny = {k.removeprefix("model."): int(v) for k, v in (o.split("=") for o in TINY)}  # the export's dims
    (tmp_path / "config.json").write_text(json.dumps(pipeline.DEFAULT_CONFIG | tiny | config))
    pipe = pipeline.GradTTSRomanian.from_local(
        model_path, tmp_path / "vocoder.pt", tmp_path / "vocoder.json", tmp_path / "config.json", device="cpu"
    )
    calls = []
    dec = pipe.generator.decoder
    for name in ("sample_euler_cfm", "reverse_diffusion"):
        inner = getattr(dec, name)
        setattr(dec, name, lambda *a, _n=name, _f=inner, **k: calls.append(_n) or _f(*a, **k))
    return pipe, calls


@needs_manifest
def test_pipeline_samples_a_g2_export_with_the_cfm_euler(g2_run, tmp_path, monkeypatch):
    pipe, calls = _pipeline(tmp_path, monkeypatch, g2_run)
    assert pipe.generator.decoder.objective == CFM
    audio = pipe("Bună ziua.", n_timesteps=4, speaker_id=0)
    assert calls == ["sample_euler_cfm"] and audio.dtype == np.int16 and audio.size > 0
    # the same weights under the R1-spk config: the score sampler
    raw = torch.load(g2_run, weights_only=True)
    raw["config"]["arm"] = "round1_spk"
    del raw["config"]["model"]["objective"]
    torch.save(raw, tmp_path / "as_r1spk.pt")
    pipe, calls = _pipeline(tmp_path, monkeypatch, tmp_path / "as_r1spk.pt")
    assert pipe.generator.decoder.objective is None
    pipe("Bună ziua.", n_timesteps=4, speaker_id=0)
    assert calls == ["reverse_diffusion"]
    with pytest.raises(ValueError, match="objective"):  # a config that contradicts the export
        _pipeline(tmp_path, monkeypatch, g2_run, objective=None)
    ckpt = last_checkpoint_path(g2_run)
    with pytest.raises(ValueError, match="round3_g2 engine checkpoint"):  # no config in it: its objective is unknown
        _pipeline(tmp_path, monkeypatch, ckpt)
    pipe, calls = _pipeline(tmp_path, monkeypatch, ckpt, objective=dict(CFM))  # stated explicitly: accepted
    pipe("Bună ziua.", n_timesteps=4, speaker_id=0)
    assert calls == ["sample_euler_cfm"]


def test_inference_script_needs_an_explicit_objective():
    res = subprocess.run(
        [sys.executable, "inference.py", "-f", "texts.txt", "-c", "model.pt"],
        cwd=ROOT, capture_output=True, text=True, timeout=300,
    )  # fmt: skip
    assert res.returncode == 2 and "--objective" in res.stderr, res.stderr[-2000:]


# === Config ========================================================================================================


def _dump(c) -> dict:
    return c.model_dump(mode="json")


def test_config_round3_g2_is_round1_spk_plus_the_block():
    c = arm_cfg("round3_g2")
    a, b = _dump(c), _dump(arm_cfg("round1_spk"))
    assert a["model"].pop("objective") == CFM and "objective" not in b["model"]
    assert {k for k in a if a[k] != b[k]} == {"arm", "run_name", "engine"}
    assert {k for k in a["engine"] if a["engine"][k] != b["engine"][k]} == {"run_dir", "run_uid", "experiment"}
    assert a["arm"] == "round3_g2" and a["engine"]["experiment"] == "round3-gradtts"
    assert c.identity_config()["model"]["objective"] == CFM
    assert c.model.objective.sigma_min == 1e-4


OBJ = "model.objective={name: cfm, sigma_min: 1.0e-4}"


@pytest.mark.parametrize(
    ("arm", "overrides", "match"),
    [
        ("round1_spk", [OBJ], "takes no model.objective"),
        ("round1", [OBJ], "takes no model.objective"),
        ("round3_g2", ["model.objective=null"], "needs model.objective"),
        ("round3_g2", ["model.objective.name=ddpm"], r"objective\.name"),
        ("round3_g2", ["model.objective.sigma_min=0"], r"objective\.sigma_min"),
        ("round3_g2", ["model.objective.sigma_min=1.0"], r"objective\.sigma_min"),
        ("round3_g2", ["model.objective.sigma_min=1.0e-3"], r"sigma_min = 0\.0001 exactly"),
        ("round3_g2", ["+model.objective.seed=1"], r"objective\.seed"),
        ("round3_g2", ["model.dp_stress={n: 4, dim: 64}"], "its own arm"),
        ("round3_g2", ["model.n_stress=4"], "its own arm"),
        ("round2_s5", [OBJ], "its own arm"),
        ("round3_g2", ["model.n_spks=1"], "n_spks"),
    ],
)
def test_config_refusals(arm, overrides, match):
    with pytest.raises(ValidationError, match=match):
        arm_cfg(arm, *overrides)


# === script modes ==================================================================================================


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode == "g2c":
        print(g2c_digest())
    elif mode == "g2a":
        path = matcha_file()
        if path is None:
            sys.exit(f"set G2_MATCHA_CFM to {MATCHA_PATH} of Ro-Matcha-TTS {MATCHA_COMMIT}")
        m = load_matcha(path)
        print(f"matcha {path} blob {MATCHA_BLOB}; torch {torch.__version__}", file=sys.stderr)
        for n_spks, batch in G2A_CASES:
            print(f'    ({n_spks}, {batch}): "{g2a_compare(m, n_spks, batch)}",  # bitwise equal to Matcha')
    else:
        sys.exit(__doc__)
