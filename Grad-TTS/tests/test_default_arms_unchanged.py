"""S5c pre-registered gate: adding the R1-spk arm leaves the default arms untouched.

CRITERION (fixed before the speaker code was written; the expected values were computed from the
pre-change code, Ro-Grad-TTS ``round1`` ``0e03e7b``, in the ``bogdan/ro-tts-gradtts`` image): for
every default arm, the model the adapter builds after ``accelerate.utils.set_seed(seed)`` (what the
engine does before ``build_model``) has exactly the same ``state_dict``: the same keys in the same
order, the same dtypes and shapes, and bit-identical initial values. The fingerprint is a sha256 over
(name, dtype, shape, raw bytes) of every entry. The values are specific to the image's torch build
(CPU RNG); run this in that image.

    python tests/test_default_arms_unchanged.py   # prints the fingerprints of the current code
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

SEED = 1
EXPECTED = {  # computed from the pre-change code (see the module docstring)
    "round1": "b4423929a396f040ae6ad6b7807f3d366a6f500db0c6f46b50db2ccedd3e5038",
    "round1_marks": "b4423929a396f040ae6ad6b7807f3d366a6f500db0c6f46b50db2ccedd3e5038",
    "round2_s2": "128c62811742759846b79e0bfde14362027caf346e57c7732e86779dfa7a7fe3",
}


def fingerprint(model: torch.nn.Module) -> str:
    h = hashlib.sha256()
    for name, value in model.state_dict().items():
        h.update(f"{name}\0{value.dtype}\0{tuple(value.shape)}\0".encode())
        h.update(value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


# A4 (research/26): round2_s2 must name its stress-label sidecar. The model is built without reading it, so any
# sidecar config gives the same initial weights (the expected values are unchanged).
S2_LABELS = {"round2_s2": ["data.stress_labels={sidecar:'/store/stress/labels.jsonl',sha256:'" + "0" * 64 + "'}"]}


def build(arm: str) -> torch.nn.Module:
    from accelerate.utils import set_seed

    cfg = train_engine.load_config([f"experiment={arm}", f"seed={SEED}", *S2_LABELS.get(arm, [])])
    set_seed(cfg.seed)
    return GradTTSAdapter(cfg).build_model()


@pytest.mark.parametrize("arm", ["round1", "round1_marks", "round2_s2"])
def test_default_arm_state_dict_unchanged(arm):
    assert fingerprint(build(arm)) == EXPECTED[arm]


if __name__ == "__main__":
    print(json.dumps({arm: fingerprint(build(arm)) for arm in ("round1", "round1_marks", "round2_s2")}, indent=1))
