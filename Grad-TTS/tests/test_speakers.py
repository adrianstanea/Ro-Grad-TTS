"""S5c pre-registered gate, CPU and data-free part: the R1-spk speaker map, its config rules and the
mean-row adaptation init (research/collab/orch-a/10, "Adaptation protocol").

CRITERIA (fixed before the speaker code was written):

- Speaker map: the ids are the positions of the sorted unique training speakers; an unknown
  validation speaker, an ``n_spks`` that differs from the map length, an unsorted or duplicated
  speaker list, or an adaptation speaker already in the base map is refused. The map's sha256 changes
  whenever any speaker or id changes. A resume whose adapter state holds another map is refused.
- Config: ``experiment=round1_spk`` composes to n_spks 16, spk_emb_dim 64 (the upstream default),
  stress none, and everything else equal to round1 (500k steps included). Every other arm refuses
  n_spks > 1 and round1_spk refuses n_spks = 1.
- Mean-row adaptation, at step 0 (before any optimizer step): the speaker embedding has 17 rows;
  rows 0-15 and every other tensor equal the base checkpoint bit for bit; row 16 equals the mean of
  base rows 0-15 bit for bit (``torch.equal`` with ``base.mean(0)``).
- ``init_from`` refuses a base from the wrong arm in both directions (no speaker map for a speaker
  arm; a speaker map for a non-speaker arm).
"""

import os
import sys
from pathlib import Path

import pytest
import torch
from pydantic import ValidationError

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
os.environ.pop("GRADTTS_ARM", None)

import train_engine  # noqa: E402
from gradtts_ro.adapter import GradTTSAdapter  # noqa: E402
from gradtts_ro.speakers import SpeakerMap  # noqa: E402

SPEAKERS = tuple(f"s{i:02d}" for i in range(16))


def smap(speakers=SPEAKERS, n_spks=16, val=SPEAKERS[:3], adapt=None):
    return SpeakerMap.build(speakers, n_spks=n_spks, val_speakers=val, adapt_speaker=adapt)


def test_ids_are_sorted_positions():
    m = SpeakerMap.build(reversed(SPEAKERS + SPEAKERS), n_spks=16, val_speakers=SPEAKERS)  # from rows
    assert m.speakers == SPEAKERS and m.index == {s: i for i, s in enumerate(SPEAKERS)}
    assert m.n_rows == 16 and len(m.sha256) == 64


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"val": ("s00", "zz")}, "not in the speaker map"),
        ({"n_spks": 15}, "n_spks"),
        ({"n_spks": 17}, "n_spks"),
        ({"adapt": "s03"}, "already in the base map"),
    ],
)
def test_bad_maps_are_refused(kwargs, message):
    with pytest.raises(ValidationError, match=message):
        smap(**kwargs)


def test_stored_maps_must_be_sorted_and_unique():
    with pytest.raises(ValidationError, match="sorted and unique"):
        SpeakerMap(speakers=("b", "a"))
    with pytest.raises(ValidationError, match="sorted and unique"):
        SpeakerMap(speakers=("a", "a"))


def test_sha_changes_with_the_map():
    shas = {
        smap().sha256,
        smap(speakers=(*SPEAKERS[:15], "t15")).sha256,
        smap(adapt="bas").sha256,
        smap(adapt="sgs").sha256,
    }
    assert len(shas) == 4
    assert smap().sha256 == smap().sha256
    assert smap(adapt="bas").index["bas"] == 16 and smap(adapt="bas").n_rows == 17


def test_round1_spk_config():
    spk = train_engine.load_config(["experiment=round1_spk", "seed=2"])
    ref = train_engine.load_config(["experiment=round1", "seed=2"])
    assert spk.arm == "round1_spk" and spk.model.n_spks == 16 and spk.model.spk_emb_dim == 64
    assert spk.data == ref.data and spk.optim == ref.optim
    assert spk.model.model_dump(exclude={"n_spks"}) == ref.model.model_dump(exclude={"n_spks"})
    assert ref.model.n_spks == 1
    se, re_ = spk.engine.model_dump(), ref.engine.model_dump()
    assert se.pop("run_dir") == "/store/runs/gradtts/round1_spk/seed-2"
    assert se.pop("run_uid") == "gradtts-round1_spk-seed2"
    re_.pop("run_dir"), re_.pop("run_uid")
    assert se == re_ and spk.engine.max_steps == 500_000 and spk.engine.experiment == "round1-gradtts"


@pytest.mark.parametrize(
    "overrides, message",
    [
        (["experiment=round1", "model.n_spks=16"], "n_spks"),
        (["experiment=round2_s2", "model.n_spks=16"], "n_spks"),
        (["experiment=round1_spk", "model.n_spks=1"], "n_spks"),
        (["experiment=round1_spk", "data.stress_mode=marks"], "arm round1_spk needs"),
    ],
)
def test_arm_and_n_spks_must_agree(overrides, message):
    with pytest.raises(ValidationError, match=message):
        train_engine.load_config(overrides)


def _base_checkpoint(tmp_path):
    cfg = train_engine.load_config(["experiment=round1_spk"])
    torch.manual_seed(0)
    adapter = GradTTSAdapter(cfg, speakers=smap())
    model = adapter.build_model()
    path = tmp_path / "base.pt"
    torch.save({"model": model.state_dict(), "adapter": adapter.state_dict()}, path)
    return path, model.state_dict()


def test_mean_row_adaptation_init(tmp_path):
    path, base = _base_checkpoint(tmp_path)
    cfg = train_engine.load_config(["experiment=round1_spk", "adapt=bas_10", f"adapt.init_from={path}"])
    model = GradTTSAdapter(cfg, init_from=str(path), speakers=smap(adapt="bas")).build_model()
    state = model.state_dict()
    assert state.keys() == base.keys()
    rows, base_rows = state["spk_emb.weight"], base["spk_emb.weight"]
    assert rows.shape == (17, 64) and base_rows.shape == (16, 64)
    assert torch.equal(rows[:16], base_rows)
    assert torch.equal(rows[16], base_rows.mean(0))
    assert all(torch.equal(state[k], base[k]) for k in base if k != "spk_emb.weight")


def test_resume_refuses_another_map():
    adapter = GradTTSAdapter(train_engine.load_config(["experiment=round1_spk"]), speakers=smap())
    adapter.load_state_dict(adapter.state_dict())  # same map: accepted
    other = GradTTSAdapter(
        train_engine.load_config(["experiment=round1_spk"]), speakers=smap(speakers=(*SPEAKERS[:15], "t15"))
    )
    with pytest.raises(RuntimeError, match="speaker map changed"):
        adapter.load_state_dict(other.state_dict())
    plain = GradTTSAdapter(train_engine.load_config(["experiment=round1"]))
    assert plain.state_dict() == {}  # the default arms' checkpoints are unchanged


def test_init_from_refuses_the_wrong_arm(tmp_path):
    path, base = _base_checkpoint(tmp_path)
    with pytest.raises(RuntimeError, match="speaker map"):
        train_engine.pin_base_weights(str(path), tmp_path / "a", "round1")
    plain = tmp_path / "plain.pt"
    torch.save({"model": {k: v for k, v in base.items() if k != "spk_emb.weight"}}, plain)
    with pytest.raises(RuntimeError, match="no speaker map"):
        train_engine.pin_base_weights(str(plain), tmp_path / "b", "round1_spk")
    local, sha, base_map = train_engine.pin_base_weights(str(path), tmp_path / "c", "round1_spk")
    assert base_map == smap()
    assert torch.equal(torch.load(local, weights_only=True)["model"]["spk_emb.weight"], base["spk_emb.weight"])
    # a resume reads the map back from the pinned copy, even after the base is gone
    path.unlink()
    assert train_engine.pin_base_weights(str(path), tmp_path / "c", "round1_spk") == (local, sha, base_map)


def test_adaptation_may_validate_on_its_own_speaker():  # added after code review (S5c)
    assert smap(val=(*SPEAKERS, "bas"), adapt="bas").index["bas"] == 16
    with pytest.raises(ValidationError, match="not in the speaker map"):
        smap(val=("bas",))


def test_a_refused_adaptation_pins_nothing(tmp_path):  # added after code review (S5c)
    path, _ = _base_checkpoint(tmp_path)

    def refuse(base_map):
        raise ValueError("adaptation set refused")

    with pytest.raises(ValueError, match="refused"):
        train_engine.pin_base_weights(str(path), tmp_path / "run", "round1_spk", refuse)
    assert not (tmp_path / "run" / "init_from.json").exists() and not (tmp_path / "run" / "init_from.pt").exists()
