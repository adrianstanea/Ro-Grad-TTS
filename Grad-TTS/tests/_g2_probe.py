"""G2 gate D0 probe (docs/collab/contract/G2-brief.md §6): what "flag off is bitwise the base commit" compares.

It imports nothing the base commit (Ro-Grad-TTS ``bc88149``, contract/g1) lacks, so the same file run at the base and
at the G2 code gives comparable values. tests/test_g2.py pins the base's values (computed by running this file as a
script in a ``git archive`` of bc88149 with this file added, in bogdan/ro-tts-gradtts:latest on staria, CPU) and
recomputes them.

For each arm (round1, round1_marks, round1_spk, round2_s2, round2_s5; the speaker arms with a 16-speaker map, S2 and
S5 with a dummy sidecar config: the model is built without reading it), after ``accelerate.utils.set_seed(1)`` as the
engine does:

- ``state``: sha256 over (name, dtype, shape, bytes) of every ``state_dict`` entry, in order;
- ``rng``: sha256 of the global CPU RNG state right after the build;
- ``config`` / ``identity``: sha256 of the sorted-key JSON of the resolved config (``model_dump(mode="json")``) and
  of ``identity_config()``, each with the speaker state, as ``train_engine`` writes and hashes them;
- ``step0``: train mode, a fixed ragged batch of 3 (with stress ids 0-3 for S2 and S5), torch and Python seeds 5,
  ``compute_loss(out_size=172)``: the three losses, every parameter gradient after ``backward`` of their sum, and the
  torch RNG state afterwards;
- ``synth``: eval mode, ``GradTTS.forward`` of the same batch for every G1 solver (euler, dpmpp_2m, dpmpp_3m,
  ml_sde; NFE 4, temperature 1.5), each with a generator seeded ``item_seed(7, "g2-d0-item")`` and the global seed
  123 before: the encoder output, the decoder output and the alignment, and the global RNG state afterwards.

    python tests/_g2_probe.py   # prints {arm: {...}} as JSON, and where gradtts_ro was imported from
"""

import hashlib
import json
import random
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

SEED = 1
ARMS = ("round1", "round1_marks", "round1_spk", "round2_s2", "round2_s5")
SPEAKERS = tuple(f"s{i:02d}" for i in range(16))
SPEAKER_ARMS = ("round1_spk", "round2_s2", "round2_s5", "round3_g2")
STRESS_ARMS = ("round2_s2", "round2_s5")
LABELS = "data.stress_labels={sidecar:'/store/stress/labels.jsonl',sha256:'" + "0" * 64 + "'}"
SOLVERS = ("euler", "dpmpp_2m", "dpmpp_3m", "ml_sde")
SYNTH_ITEM = "g2-d0-item"
SYNTH_NFE, SYNTH_TAU, SAMPLING_SEED = 4, 1.5, 7


def _sha(chunks) -> str:
    h = hashlib.sha256()
    for c in chunks:
        h.update(c)
    return h.hexdigest()


def tensor_bytes(name: str, value: torch.Tensor):
    yield f"{name}\0{value.dtype}\0{tuple(value.shape)}\0".encode()
    yield value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()


def fingerprint(named) -> str:
    return _sha(c for name, value in named for c in tensor_bytes(name, value))


def json_sha(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def cfg(arm: str, *extra: str):
    import train_engine

    return train_engine.load_config(
        [f"experiment={arm}", f"seed={SEED}", *([LABELS] if arm in STRESS_ARMS else []), *extra]
    )


def speakers_for(arm: str):
    if arm not in SPEAKER_ARMS:
        return None
    from ro_tts_data.speakers import SpeakerMap

    return SpeakerMap.build(SPEAKERS, n_spks=16, val_speakers=SPEAKERS[:3])


def build(arm: str, *extra: str):
    """(config, speaker map, model, global CPU RNG state right after the build), as the engine builds."""
    from accelerate.utils import set_seed

    from gradtts_ro.adapter import GradTTSAdapter

    c = cfg(arm, *extra)
    speakers = speakers_for(arm)
    set_seed(c.seed)
    model = GradTTSAdapter(c, speakers).build_model()
    return c, speakers, model, torch.get_rng_state()


def batch_for(arm: str) -> dict:
    """A fixed ragged batch of 3 as the collate pads it (x zero-padded, y padded), with speaker ids for the speaker
    arms and per-token stress ids 0-3 for S2 and S5."""
    g = torch.Generator().manual_seed(7)
    x_lengths, y_lengths = torch.tensor([11, 7, 9]), torch.tensor([200, 120, 180])
    x = torch.randint(1, 179, (3, 11), generator=g)
    y = 2.0 * torch.randn(3, 80, 200, generator=g)
    for i in range(3):
        x[i, x_lengths[i] :] = 0
        y[i, :, y_lengths[i] :] = 0.0
    b = {"x": x, "x_lengths": x_lengths, "y": y, "y_lengths": y_lengths}
    if arm in SPEAKER_ARMS:
        b["spk"] = torch.tensor([0, 5, 15])
    if arm in STRESS_ARMS:
        stress = torch.randint(0, 4, x.shape, generator=g)
        for i in range(3):
            stress[i, x_lengths[i] :] = 0
        b["stress"] = stress
    return b


def step0_outputs(model, b: dict) -> dict:
    model.train()
    torch.manual_seed(5)
    random.seed(5)  # the decoder crop offsets (random.choice)
    dur, prior, diff = model.compute_loss(
        b["x"], b["x_lengths"], b["y"], b["y_lengths"], spk=b.get("spk"), out_size=172, stress=b.get("stress")
    )
    (dur + prior + diff).backward()
    named = [("dur", dur), ("prior", prior), ("diff", diff)]
    named += sorted((n, p.grad) for n, p in model.named_parameters() if p.grad is not None)
    return {"named": named, "rng": torch.get_rng_state()}


def step0(model, b: dict) -> str:
    out = step0_outputs(model, b)
    return _sha([fingerprint(out["named"]).encode(), out["rng"].numpy().tobytes()])


def synth(model, b: dict) -> str:
    from ro_tts_infer.backend import item_seed

    model.eval()
    chunks = []
    for solver in SOLVERS:
        torch.manual_seed(123)
        enc, dec, attn = model(
            b["x"], b["x_lengths"], n_timesteps=SYNTH_NFE, temperature=SYNTH_TAU, spk=b.get("spk"),
            stress=b.get("stress"), generator=torch.Generator().manual_seed(item_seed(SAMPLING_SEED, SYNTH_ITEM)),
            solver=solver,
        )  # fmt: skip
        chunks.append(fingerprint([(f"{solver}/enc", enc), (f"{solver}/dec", dec), (f"{solver}/attn", attn)]).encode())
        chunks.append(torch.get_rng_state().numpy().tobytes())
    return _sha(chunks)


def probe(arm: str) -> dict:
    c, speakers, model, rng = build(arm)
    spk_state = speakers.state() if speakers else {}
    b = batch_for(arm)
    return {
        "state": fingerprint(model.state_dict().items()),
        "rng": hashlib.sha256(rng.numpy().tobytes()).hexdigest(),
        "config": json_sha(c.model_dump(mode="json") | spk_state),
        "identity": json_sha(c.identity_config() | spk_state),
        "step0": step0(model, b),
        "synth": synth(model, b),
    }


if __name__ == "__main__":
    import gradtts_ro

    print(f"# gradtts_ro imported from {gradtts_ro.__file__}; torch {torch.__version__}", file=sys.stderr)
    print(json.dumps({arm: probe(arm) for arm in ARMS}, indent=1))
