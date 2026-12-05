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
- S2 (research/26 §3.1, added with contract/exit-codes): ``experiment=round2_s2`` is R1-spk plus factorised
  stress ids, so it composes to n_spks 16 and spk_emb_dim 64 and differs from round1_spk only in the stress keys
  (stress_mode factorised, n_stress 4, the A4′ sidecar), the arm and what derives from it (run_dir, run_uid) and the
  MLflow experiment (round2-gradtts); it refuses n_spks = 1. This replaces the earlier rule "round2_s2 refuses
  n_spks > 1" (S2 was single-speaker, which contradicted research/26 §3.1). An S2 adaptation is an R1-spk
  adaptation: 17 rows, the mean row, the base's map.
- Mean-row adaptation, at step 0 (before any optimizer step): the speaker embedding has 17 rows;
  rows 0-15 and every other tensor equal the base checkpoint bit for bit; row 16 equals the mean of
  base rows 0-15 bit for bit (``torch.equal`` with ``base.mean(0)``).
- ``init_from`` refuses a base from the wrong arm in both directions (no speaker map for a speaker
  arm; a speaker map for a non-speaker arm).

Part C (M0-M1): the base goes through the engine (``engine.init_from``, pinned by
``ro_tts_train.init_from.pin_init``), refused by ``GradTTSAdapter.check_init`` and loaded by
``GradTTSAdapter.init_weights``; the tests that called the removed ``pin_base_weights`` use those now.
"""

import json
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

from ro_tts_data.speakers import SpeakerMap  # noqa: E402
from ro_tts_train.init_from import pin_init  # noqa: E402

SPEAKERS = tuple(f"s{i:02d}" for i in range(16))
# A4 and A15 (research/26): round2_s2 must name its A4′ stress-label sidecar; the model is built without reading it
S2_LABELS = "data.stress_labels={sidecar:'/store/stress/labels.jsonl',sha256:'" + "0" * 64 + "'}"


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


def test_round2_s2_is_round1_spk_plus_stress_ids():  # research/26 §3.1
    s2 = train_engine.load_config(["experiment=round2_s2", "seed=2", S2_LABELS])
    spk = train_engine.load_config(["experiment=round1_spk", "seed=2"])
    assert s2.arm == "round2_s2" and s2.model.n_spks == 16 and s2.model.spk_emb_dim == 64
    assert (s2.data.stress_mode, s2.model.n_stress) == ("factorised", 4)
    assert s2.data.stress_labels.sha256 == "0" * 64
    a, b = s2.model_dump(mode="json"), spk.model_dump(mode="json")
    assert a["data"].pop("stress_labels") == {"sidecar": "/store/stress/labels.jsonl", "sha256": "0" * 64}
    assert (a["data"].pop("stress_mode"), b["data"].pop("stress_mode")) == ("factorised", "none")
    assert (a["model"].pop("n_stress"), b["model"].pop("n_stress")) == (4, 0)
    assert (a.pop("arm"), b.pop("arm")) == ("round2_s2", "round1_spk")
    assert (a.pop("run_name"), b.pop("run_name")) == ("gradtts-round2_s2-seed2", "gradtts-round1_spk-seed2")
    ae, be = a.pop("engine"), b.pop("engine")
    assert (ae.pop("run_dir"), be.pop("run_dir")) == ("/store/runs/gradtts/round2_s2/seed-2",
                                                      "/store/runs/gradtts/round1_spk/seed-2")
    assert (ae.pop("run_uid"), be.pop("run_uid")) == ("gradtts-round2_s2-seed2", "gradtts-round1_spk-seed2")
    assert (ae.pop("experiment"), be.pop("experiment")) == ("round2-gradtts", "round1-gradtts")
    assert a == b and ae == be  # nothing else differs: speakers, model, data, optimiser, engine


@pytest.mark.parametrize(
    "overrides, message",
    [
        (["experiment=round1", "model.n_spks=16"], "n_spks"),
        (["experiment=round2_s2", "model.n_spks=1", S2_LABELS], "n_spks"),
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
    cfg = train_engine.load_config(["experiment=round1_spk", "adapt=bas_10", f"engine.init_from={path}"])
    adapter = GradTTSAdapter(cfg, speakers=smap(adapt="bas"))
    model = adapter.build_model()
    adapter.init_weights(model, torch.load(path, weights_only=True))
    state = model.state_dict()
    assert state.keys() == base.keys()
    rows, base_rows = state["spk_emb.weight"], base["spk_emb.weight"]
    assert rows.shape == (17, 64) and base_rows.shape == (16, 64)
    assert torch.equal(rows[:16], base_rows)
    assert torch.equal(rows[16], base_rows.mean(0))
    assert all(torch.equal(state[k], base[k]) for k in base if k != "spk_emb.weight")


def test_s2_mean_row_adaptation_from_an_s2_base(tmp_path):  # research/26 §3.1: S2 adapts as R1-spk does
    cfg = train_engine.load_config(["experiment=round2_s2", S2_LABELS])
    torch.manual_seed(0)
    base_adapter = GradTTSAdapter(cfg, speakers=smap())
    base_model = base_adapter.build_model()
    base = base_model.state_dict()
    assert base["encoder.stress_emb.weight"].shape == (4, 192) and base["spk_emb.weight"].shape == (16, 64)
    path = tmp_path / "base.pt"
    torch.save({"model": base, "adapter": base_adapter.state_dict()}, path)
    acfg = train_engine.load_config(
        ["experiment=round2_s2", S2_LABELS, "adapt=bas_10", f"engine.init_from={path}",
         f"engine.run_dir={tmp_path / 'run'}"]
    )  # fmt: skip
    assert train_engine.base_speaker_map(acfg) == smap()  # the base's map, read from init_from
    adapter = GradTTSAdapter(acfg, speakers=smap(adapt="bas"))
    model = adapter.build_model()
    adapter.init_weights(model, torch.load(path, weights_only=True))
    state = model.state_dict()
    assert state.keys() == base.keys()
    rows = state["spk_emb.weight"]
    assert rows.shape == (17, 64) and torch.equal(rows[:16], base["spk_emb.weight"])
    assert torch.equal(rows[16], base["spk_emb.weight"].mean(0))
    assert all(torch.equal(state[k], base[k]) for k in base if k != "spk_emb.weight")  # stress table included
    with pytest.raises(RuntimeError, match="no speaker map"):  # a single-speaker base is not an S2 base
        adapter.check_init({"model": {k: v for k, v in base.items() if k != "spk_emb.weight"}})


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


def _adapt_config(tmp_path, base, *extra):
    return train_engine.load_config(
        ["experiment=round1_spk", "adapt=bas_10", f"engine.init_from={base}", f"engine.run_dir={tmp_path / 'run'}",
         *extra]
    )  # fmt: skip


def test_init_from_refuses_the_wrong_arm(tmp_path):
    path, base = _base_checkpoint(tmp_path)
    state = torch.load(path, weights_only=True)
    with pytest.raises(RuntimeError, match="speaker map"):
        GradTTSAdapter(train_engine.load_config(["experiment=round1"])).check_init(state)
    plain = tmp_path / "plain.pt"
    torch.save({"model": {k: v for k, v in base.items() if k != "spk_emb.weight"}}, plain)
    adapter = GradTTSAdapter(_adapt_config(tmp_path, path), speakers=smap(adapt="bas"))
    with pytest.raises(RuntimeError, match="no speaker map"):
        adapter.check_init(torch.load(plain, weights_only=True))
    with pytest.raises(RuntimeError, match="no speaker map"):
        train_engine.base_speaker_map(_adapt_config(tmp_path, plain))
    cfg = _adapt_config(tmp_path, path)
    assert train_engine.base_speaker_map(cfg) == smap()
    pinned, _ = pin_init(str(path), tmp_path / "run", fresh=True, check=adapter.check_init)  # what the engine does
    assert torch.equal(pinned["model"]["spk_emb.weight"], base["spk_emb.weight"])
    # a resume reads the map back from the pinned copy, even after the base is gone
    path.unlink()
    assert train_engine.base_speaker_map(cfg) == smap()


def test_init_from_refuses_an_adaptation_another_map_or_arm(tmp_path):  # added with Part C (M0-M1)
    path, _ = _base_checkpoint(tmp_path)
    state = torch.load(path, weights_only=True)
    adapter = GradTTSAdapter(_adapt_config(tmp_path, path), speakers=smap(adapt="bas"))
    adapter.check_init(state)  # the base itself: accepted
    with pytest.raises(RuntimeError, match="is an adaptation of 'sgs'"):
        adapter.check_init(state | {"adapter": smap(adapt="sgs").state()})
    with pytest.raises(RuntimeError, match="itself started from init_from"):
        adapter.check_init(state | {"identity": {"init_from_sha256": "0" * 64}})
    with pytest.raises(RuntimeError, match="trained for arm round1_marks, not round1_spk"):
        adapter.check_init(state | {"config": {"arm": "round1_marks"}})
    other = GradTTSAdapter(_adapt_config(tmp_path, path), speakers=smap(speakers=(*SPEAKERS[:15], "t15"), adapt="bas"))
    with pytest.raises(RuntimeError, match="speakers differ"):
        other.check_init(state)


def test_adaptation_may_validate_on_its_own_speaker():  # added after code review (S5c)
    assert smap(val=(*SPEAKERS, "bas"), adapt="bas").index["bas"] == 16
    with pytest.raises(ValidationError, match="not in the speaker map"):
        smap(val=("bas",))


def test_a_refused_adaptation_pins_nothing(tmp_path):  # added after code review (S5c); Part C: engine pinning
    path, _ = _base_checkpoint(tmp_path)
    # an adaptation set with two speakers is refused by build_engine, before the engine pins the base
    manifests = tmp_path / "manifests"
    manifests.mkdir()
    rows = [
        {"id": f"{spk}-0", "speaker": spk, "audio": f"/nonexistent/{spk}.wav", "audio_source": "original",
         "text": "a", "text_seen_in_train": False}
        for spk in ("bas", "sgs")
    ]  # fmt: skip
    (manifests / "adapt_bas_10.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    cfg = _adapt_config(tmp_path, path, f"data.manifest_dir={manifests}", "engine.experiment=null")
    with pytest.raises(ValueError, match="an adaptation set must hold one speaker"):
        train_engine.build_engine(cfg)
    assert not (tmp_path / "run").exists()
    # a base refused by check_init: the engine's init_from pins nothing
    plain_arm = GradTTSAdapter(train_engine.load_config(["experiment=round1"]))
    with pytest.raises(RuntimeError, match="speaker map"):
        pin_init(str(path), tmp_path / "run2", fresh=True, check=plain_arm.check_init)
    assert not (tmp_path / "run2" / "init_from.json").exists() and not (tmp_path / "run2" / "init_from.pt").exists()
