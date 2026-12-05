"""S5c pre-registered gate: adding the R1-spk arm leaves the default arms untouched.

CRITERION (fixed before the speaker code was written; the expected values were computed from the
pre-change code, Ro-Grad-TTS ``round1`` ``0e03e7b``, in the ``bogdan/ro-tts-gradtts`` image): for
every default arm, the model the adapter builds after ``accelerate.utils.set_seed(seed)`` (what the
engine does before ``build_model``) has exactly the same ``state_dict``: the same keys in the same
order, the same dtypes and shapes, and bit-identical initial values. The fingerprint is a sha256 over
(name, dtype, shape, raw bytes) of every entry. The values are specific to the image's torch build
(CPU RNG); run this in that image.

    python tests/test_default_arms_unchanged.py   # prints the fingerprints of the current code

round2_s2 RE-CAPTURED (research/26 §3.1, contract/exit-codes): S2 is the H2.1 treatment "R1-spk plus a
stress-id embedding table", so round2_s2 now builds the 16-row speaker embedding of round1_spk plus the stress
table. Its fingerprint changes by design; it was re-captured from this code in the bogdan/ro-tts-gradtts image.
The round1 and round1_marks values are unchanged; round1_spk (built with a 16-speaker map) is pinned here too,
with the value computed at the previous pin (Ro-Grad-TTS cf722d2), where round2_s2 was single-speaker.

round2_s2 RE-CAPTURED again (research/26 A15 b, contract/a4prime): the stress table has 4 rows (0 unstressed,
1 primary, 2 secondary, 3 unknown), so round2_s2's fingerprint changes by design (the zero-initialised table still
draws its default normal init first, so later parameters move too). Re-captured from this code in
bogdan/ro-tts-gradtts:latest (8d419e24a935) on staria, CPU; round1, round1_marks and round1_spk are unchanged.
"""

import hashlib
import json
import os
import sys
from pathlib import Path

import pytest
import torch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
os.environ.pop("GRADTTS_ARM", None)

import train_engine  # noqa: E402
from gradtts_ro.adapter import GradTTSAdapter  # noqa: E402
from ro_tts_data.speakers import SpeakerMap  # noqa: E402

SEED = 1
EXPECTED = {  # computed from the pre-change code (see the module docstring)
    "round1": "b4423929a396f040ae6ad6b7807f3d366a6f500db0c6f46b50db2ccedd3e5038",
    "round1_marks": "b4423929a396f040ae6ad6b7807f3d366a6f500db0c6f46b50db2ccedd3e5038",
    # re-captured for A15 (4 stress rows); 6d056b1b... with 3 rows, 128c6281... while S2 was single-speaker
    "round2_s2": "408c7e33e41888bfe73ee500140daee2ee7ebf1fc9d098fe49e8cfc1c5ef8a07",
    "round1_spk": "ecdec13d6aab0900037be3bf82357e7eb61b3f63e8a286841a3825d0fcb239bb",  # computed at cf722d2
}
ARMS = tuple(EXPECTED)
SPEAKERS = tuple(f"s{i:02d}" for i in range(16))  # the speaker arms build with a 16-speaker map


def fingerprint(model: torch.nn.Module) -> str:
    h = hashlib.sha256()
    for name, value in model.state_dict().items():
        h.update(f"{name}\0{value.dtype}\0{tuple(value.shape)}\0".encode())
        h.update(value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


# A4 and A15 (research/26): round2_s2 must name its A4′ stress-label sidecar. The model is built without reading
# it, so any sidecar config gives the same initial weights.
S2_LABELS = {"round2_s2": ["data.stress_labels={sidecar:'/store/stress/labels.jsonl',sha256:'" + "0" * 64 + "'}"]}


def build(arm: str) -> torch.nn.Module:
    from accelerate.utils import set_seed

    cfg = train_engine.load_config([f"experiment={arm}", f"seed={SEED}", *S2_LABELS.get(arm, [])])
    speakers = SpeakerMap.build(SPEAKERS, n_spks=cfg.model.n_spks) if cfg.model.n_spks > 1 else None
    set_seed(cfg.seed)
    return GradTTSAdapter(cfg, speakers).build_model()


@pytest.mark.parametrize("arm", ARMS)
def test_default_arm_state_dict_unchanged(arm):
    assert fingerprint(build(arm)) == EXPECTED[arm]


if __name__ == "__main__":
    print(json.dumps({arm: fingerprint(build(arm)) for arm in ARMS}, indent=1))
