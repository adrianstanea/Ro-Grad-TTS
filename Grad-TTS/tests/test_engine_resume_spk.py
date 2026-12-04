"""S5c pre-registered gate: ADR 0013 A/A and resume for the R1-spk arm through the engine, on CPU
(fp32, as Grad-TTS trains), plus the speaker-map refusals, the mean-row adaptation and an overfit check.

CRITERIA (fixed before the speaker code was run):

- Data: real Round 1 validation rows. The base trains on the first row of each of 10 speakers
  (10 rows, batch 2 -> 5 batches per epoch), so n_spks = 10 here; ``val.jsonl`` holds the same rows.
  A further speaker, absent from that map, provides the adaptation set (4 rows).
- A/A: two uninterrupted 8-step runs match bit for bit in every logged value and in the final
  weights. Resume: runs stopped after step 3 (mid-epoch) and step 5 (epoch boundary), then resumed,
  match control A bit for bit in every logged value, the final weights and Adam's state.
- Refusals before training: a validation speaker absent from the map; ``model.n_spks`` different
  from the map length. On resume: a changed map (the same speakers relabelled) is refused as a changed
  run identity.
- Mean-row adaptation from the base's final checkpoint: the adapter's model at step 0 has 11 rows,
  rows 0-9 equal the base's bit for bit and row 10 is their mean; every adaptation batch carries id 10;
  the export records the map with the adaptation speaker. A base from another arm is refused in
  both directions.
- Overfit: on 4 utterances (one batch of 4, 60 steps, the arm's own lr), the mean total loss and the
  mean prior loss of the last 5 steps are below those of the first 5.

``deterministic=false`` as in tests/test_engine_resume.py (CPU kernels are deterministic anyway).
"""

import json
import os
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import pytest
import torch

from ro_tts_train import read_status

HERE = Path(__file__).resolve().parents[1]
VAL = Path(os.environ.get("ROUND1_MANIFEST", "/store/manifests/swara1-round1-f30751f/val.jsonl"))
pytestmark = pytest.mark.skipif(not VAL.exists(), reason="round1 manifest not mounted")
STEPS = 8
N_TRAIN_SPK = 10


def _write(path, rows):
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


@pytest.fixture(scope="module")
def manifests(tmp_path_factory):
    by_spk = defaultdict(list)
    for line in VAL.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            by_spk[row["speaker"]].append(row)
    speakers = sorted(by_spk)
    assert len(speakers) > N_TRAIN_SPK + 1 and len(by_spk[speakers[0]]) >= 4
    d = tmp_path_factory.mktemp("manifests")
    train = [by_spk[s][0] for s in speakers[1 : N_TRAIN_SPK + 1]]
    _write(d / "train.jsonl", train)
    _write(d / "val.jsonl", train)
    _write(d / "adapt_bas_10.jsonl", by_spk[speakers[0]][:4])  # one speaker outside the base map
    _write(d / "overfit.jsonl", train[:4])
    _write(d / "val_unknown.jsonl", [*train, by_spk[speakers[-1]][0]])  # speakers[-1] is not trained on
    relabelled = [(r | {"speaker": "zz" + r["speaker"]}) if r is train[0] else r for r in train]
    _write(d / "train_relabelled.jsonl", relabelled)
    return d


def _run(manifests, run_dir, *overrides, check=True, experiment="round1_spk"):
    env = os.environ.copy()
    env.pop("MLFLOW_TRACKING_URI", None)
    cmd = [
        sys.executable,
        "train_engine.py",
        f"experiment={experiment}",
        "seed=3",
        f"data.manifest_dir={manifests}",
        f"model.n_spks={N_TRAIN_SPK}",
        "engine.batch_size=2",
        f"engine.max_steps={STEPS}",
        "engine.save_every=4",
        "engine.log_every=1",
        "engine.num_workers=2",
        f"engine.run_dir={run_dir}",
        "engine.deterministic=false",
        "compile=eager",  # the eager default these gates were fixed on (train.yaml now: inductor)
        *overrides,
    ]
    res = subprocess.run(cmd, cwd=HERE, env=env, capture_output=True, text=True, timeout=1800)
    if check:
        # research/30 CR3 (exit-codes pin): a stop_after_step stop exits 4 ("stopped"), a finished run 0
        stopped = any(o.startswith("engine.stop_after_step=") and o != "engine.stop_after_step=0" for o in overrides)
        assert res.returncode == (4 if stopped else 0), res.stdout[-2000:] + res.stderr[-4000:]
    return res


def _rows(run_dir):
    rows = [json.loads(line) for line in (run_dir / "metrics.jsonl").read_text().splitlines()]
    return [{k: v for k, v in r.items() if k not in ("time", "elapsed")} for r in rows]


def _final_path(run_dir):
    man = json.loads((run_dir / "checkpoints" / "manifest.json").read_text())
    return run_dir / "checkpoints" / man["generations"][-1]["file"]


def _final(run_dir, step=STEPS):
    state = torch.load(_final_path(run_dir), weights_only=True)
    assert state["step"] == step
    return state


def _same(a, b):
    if isinstance(a, torch.Tensor):
        return isinstance(b, torch.Tensor) and torch.equal(a, b)
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(map(_same, a, b))
    return a == b


@pytest.fixture(scope="module")
def controls(manifests, tmp_path_factory):
    dirs = [tmp_path_factory.mktemp(name) / "run" for name in ("spk_control_a", "spk_control_b")]
    for d in dirs:
        _run(manifests, d)
    return dirs


def test_aa_controls_match_bitwise(controls):
    a, b = controls
    rows = _rows(a)
    assert [r["step"] for r in rows] == list(range(1, STEPS + 1))
    assert rows == _rows(b)
    fa, fb = _final(a), _final(b)
    assert _same(fa["model"], fb["model"]) and _same(fa["optimizer"], fb["optimizer"])
    assert fa["model"]["spk_emb.weight"].shape == (N_TRAIN_SPK, 64)
    assert len(fa["adapter"]["speaker_map"]["speakers"]) == N_TRAIN_SPK
    assert read_status(a).state == "finished"
    cfg = json.loads((a / "config.json").read_text())
    assert cfg["arm"] == "round1_spk" and cfg["model"]["n_spks"] == N_TRAIN_SPK


@pytest.mark.parametrize("stop_at", [3, 5], ids=["mid-epoch", "epoch-boundary"])
def test_resume_matches_uninterrupted(manifests, controls, tmp_path, stop_at):
    run_dir = tmp_path / "run"
    first = _run(manifests, run_dir, f"engine.stop_after_step={stop_at}")
    assert "stopped at step" in first.stdout and read_status(run_dir).state == "stopped"
    second = _run(manifests, run_dir)
    assert f"resumed step-{stop_at:09d}.pt at step {stop_at}" in second.stdout
    assert _rows(run_dir) == _rows(controls[0])
    final, ctrl = _final(run_dir), _final(controls[0])
    assert _same(final["model"], ctrl["model"]) and _same(final["optimizer"], ctrl["optimizer"])
    assert final["adapter"] == ctrl["adapter"]


def test_unknown_validation_speaker_and_wrong_n_spks_are_refused(manifests, tmp_path):
    res = _run(manifests, tmp_path / "a", "data.val_split=val_unknown", check=False)
    assert res.returncode != 0 and "not in the speaker map" in res.stderr
    res = _run(manifests, tmp_path / "b", f"model.n_spks={N_TRAIN_SPK + 1}", check=False)
    assert res.returncode != 0 and "n_spks" in res.stderr
    assert not (tmp_path / "a" / "checkpoints").exists() and not (tmp_path / "b" / "checkpoints").exists()


def test_resume_refuses_a_changed_map(manifests, tmp_path):
    run_dir = tmp_path / "run"
    _run(manifests, run_dir, "engine.stop_after_step=2")
    res = _run(manifests, run_dir, "data.train_split=train_relabelled", "data.val_split=train_relabelled", check=False)
    assert res.returncode != 0 and "run identity changed" in res.stderr and "config_sha256" in res.stderr


def test_mean_row_adaptation(manifests, controls, tmp_path):
    base = _final_path(controls[0])
    base_rows = _final(controls[0])["model"]["spk_emb.weight"]
    run_dir = tmp_path / "adapt"
    args = ("adapt=bas_10", f"engine.init_from={base}", "engine.export_steps=[2]", "engine.max_steps=3",
            "engine.batch_size=4")  # fmt: skip
    _run(manifests, run_dir, *args)
    assert read_status(run_dir).state == "finished"
    kept = torch.load(run_dir / "exports" / "step-000000002.pt", weights_only=True)
    assert kept["speaker_map"]["adapt_speaker"] is not None
    assert kept["model"]["spk_emb.weight"].shape == (N_TRAIN_SPK + 1, 64)
    # export metadata (M0-M1, added with Part C): ids -> rows, the mean row included
    adapt_spk = kept["speaker_map"]["adapt_speaker"]
    assert kept["n_spks"] == N_TRAIN_SPK + 1 and kept["speaker_ids"][adapt_spk] == N_TRAIN_SPK
    assert kept["speaker_map_sha256"] == _final(run_dir, step=3)["adapter"]["speaker_map_sha256"]
    # step 0: what the adapter builds from the pinned base, before any optimizer step
    sys.path.insert(0, str(HERE))
    import train_engine
    from gradtts_ro.adapter import GradTTSAdapter

    cfg = train_engine.load_config(
        ["experiment=round1_spk", *args[:2], f"data.manifest_dir={manifests}", f"model.n_spks={N_TRAIN_SPK}",
         f"engine.run_dir={tmp_path / 'pin'}"]
    )  # fmt: skip
    speakers = train_engine.speaker_map(cfg, train_engine.base_speaker_map(cfg))
    assert speakers.n_rows == N_TRAIN_SPK + 1
    adapter = GradTTSAdapter(cfg, speakers=speakers)
    model = adapter.build_model()
    adapter.init_weights(model, torch.load(base, weights_only=True))
    rows = model.state_dict()["spk_emb.weight"]
    assert torch.equal(rows[:N_TRAIN_SPK], base_rows) and torch.equal(rows[N_TRAIN_SPK], base_rows.mean(0))
    # every adaptation batch is conditioned on the appended row
    ds = train_engine.build_dataset(cfg, speakers)
    assert {int(ds[i]["spk"]) for i in range(len(ds))} == {N_TRAIN_SPK}
    # a base from another arm is refused, in both directions
    res = _run(manifests, tmp_path / "wrong", "model.n_spks=1", *args, check=False, experiment="round1")
    assert res.returncode != 0 and "speaker map" in res.stderr
    plain = tmp_path / "plain.pt"
    torch.save({"model": {k: v for k, v in _final(controls[0])["model"].items() if k != "spk_emb.weight"}}, plain)
    res = _run(manifests, tmp_path / "wrong2", "adapt=bas_10", f"engine.init_from={plain}", *args[2:], check=False)
    assert res.returncode != 0 and "no speaker map" in res.stderr


def test_overfit_four_utterances(manifests, tmp_path):
    run_dir = tmp_path / "overfit"
    _run(manifests, run_dir, "data.train_split=overfit", "model.n_spks=4", "data.val_split=overfit",
         "engine.batch_size=4", "engine.max_steps=60", "engine.save_every=1000")  # fmt: skip
    rows = _rows(run_dir)
    assert len(rows) == 60 and all(torch.isfinite(torch.tensor(r["loss"])) for r in rows)

    def mean(key, part):
        return sum(r[key] for r in part) / len(part)

    assert mean("loss", rows[-5:]) < mean("loss", rows[:5])
    assert mean("prior", rows[-5:]) < mean("prior", rows[:5])
