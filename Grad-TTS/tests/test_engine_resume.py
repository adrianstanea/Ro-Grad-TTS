"""ADR 0013 A0-A3 for Grad-TTS through the shared engine (train_engine.py), on CPU.

As tests/test_resume.py for the legacy loop: 10 utterances, batch 2 -> 5 batches per epoch, so a
stop after step 3 is mid-epoch and after step 5 the epoch boundary. Two uninterrupted A/A controls
must match bit for bit; each resumed run must match them bit for bit in every logged quantity and
in the final weights. Two DataLoader workers exercise prefetching. Also: a changed identity is
refused (A0), one MLflow run per run directory, adaptation from a base checkpoint (engine.init_from)
with weights exported at fixed steps (engine.export_steps). The S2 arm trains on A4′ labels (research/26 A4 and
A15): a synthetic sidecar (``ro_tts_frontend.testing``) labels the 10 utterances. Its RoLEX covers only the words of
the first 5, so the other utterances' new words are OOV and train on the unknown stress id 3 (4-row embedding).

S2 is R1-spk plus stress ids (research/26 §3.1; changed with contract/exit-codes, these runs were single-speaker
before): the 10 utterances hold 3 speakers, so ``model.n_spks=3`` and the training manifest is also the validation
set; the adaptation set is 4 utterances of a further speaker (the mean row, the base's map), which the sidecar
labels too. The exports carry the speaker map.
"""

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from ro_tts_train import read_status

HERE = Path(__file__).resolve().parents[1]
VAL = Path(os.environ.get("ROUND1_MANIFEST", "/store/manifests/swara1-round1-f30751f/val.jsonl"))
pytestmark = pytest.mark.skipif(not VAL.exists(), reason="round1 manifest not mounted")
STEPS = 8
N_SPK = 3  # speakers of the first 10 validation rows (bea, cau, dcs); asserted by the manifests fixture


@pytest.fixture(scope="module")
def manifests(tmp_path_factory):
    d = tmp_path_factory.mktemp("manifests")
    lines = [line for line in VAL.read_text(encoding="utf-8").splitlines() if line.strip()]
    rows = lines[:10]
    train_speakers = {json.loads(r)["speaker"] for r in rows}
    assert len(train_speakers) == N_SPK
    other = next(json.loads(r)["speaker"] for r in lines if json.loads(r)["speaker"] not in train_speakers)
    adapt = [r for r in lines if json.loads(r)["speaker"] == other][:4]  # one speaker outside the base map
    (d / "train.jsonl").write_text("\n".join(rows) + "\n", encoding="utf-8")
    (d / "adapt_bas_10.jsonl").write_text("\n".join(adapt) + "\n", encoding="utf-8")
    from ro_tts_frontend.testing import first_vowel_rolex, write_test_sidecar

    parsed = [json.loads(r) for r in rows + adapt]
    # RoLEX of the first 5 rows only: words new in the others are OOV -> stress id 3 (A15 b) in the runs below
    lex = first_vowel_rolex([r["text"] for r in parsed[:5]], d / "rolex")
    write_test_sidecar(parsed, d / "stress_labels.jsonl", lex)
    from ro_tts_frontend.stress_labels import read_stress_sidecar

    assert any(w.reason == "oov" for r in read_stress_sidecar(d / "stress_labels.jsonl")[1] for w in r.words)
    return d


def _labels(manifests):
    """The S2 sidecar override (research/26 A4 and A15) for the manifests' synthetic sidecar."""
    path = manifests / "stress_labels.jsonl"
    return f"data.stress_labels={{sidecar:'{path}',sha256:'{hashlib.sha256(path.read_bytes()).hexdigest()}'}}"


def _run(manifests, run_dir, *overrides, env_extra=None, check=True):
    env = os.environ | (env_extra or {})
    if not env_extra:
        env.pop("MLFLOW_TRACKING_URI", None)
    cmd = [
        sys.executable,
        "train_engine.py",
        "experiment=round2_s2",
        "seed=3",
        f"data.manifest_dir={manifests}",
        "engine.batch_size=2",
        f"engine.max_steps={STEPS}",
        "engine.save_every=4",
        "engine.log_every=1",
        "engine.num_workers=2",
        f"engine.run_dir={run_dir}",
        "engine.deterministic=false",
        "compile=eager",  # the eager default these gates were fixed on (train.yaml now: inductor)
        _labels(manifests),
        f"model.n_spks={N_SPK}",
        "data.val_split=train",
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
    return [{k: v for k, v in r.items() if k not in ("time", "elapsed")} for r in rows]  # wall clock differs


def _final(run_dir, step=STEPS):
    man = json.loads((run_dir / "checkpoints" / "manifest.json").read_text())
    last = man["generations"][-1]
    assert last["step"] == step
    return torch.load(run_dir / "checkpoints" / last["file"], weights_only=True)


def _final_export(run_dir, step=STEPS):
    """The export the engine wrote at the final step (``frontend.stress_labeller`` included for S2)."""
    index = json.loads((run_dir / "exports" / "index.json").read_text())["exports"]
    assert index[-1]["step"] == step
    return run_dir / "exports" / index[-1]["file"]


def _same_weights(a, b):
    return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


@pytest.fixture(scope="module")
def controls(manifests, tmp_path_factory):
    dirs = [tmp_path_factory.mktemp(name) / "run" for name in ("control_a", "control_b")]
    for d in dirs:
        _run(manifests, d)
    return dirs


def test_aa_controls_match_bitwise(controls):
    a, b = controls
    rows = _rows(a)
    assert [r["step"] for r in rows] == list(range(1, STEPS + 1))
    assert {"loss", "dur", "prior", "diff", "grad_norm/encoder", "grad_norm/decoder", "lr"} <= rows[0].keys()
    assert rows == _rows(b)
    assert _same_weights(_final(a)["model"], _final(b)["model"])
    assert read_status(a).state == "finished"
    cfg = json.loads((a / "config.json").read_text())
    assert cfg["arm"] == "round2_s2" and cfg["model"]["n_stress"] == 4 and cfg["engine"]["batch_size"] == 2
    assert cfg["model"]["n_spks"] == N_SPK and len(cfg["speaker_map"]["speakers"]) == N_SPK
    table = _final(a)["model"]["encoder.stress_emb.weight"]  # zero-initialised, 4 rows (A15 b)
    assert table.shape[0] == 4 and table[3].abs().sum() > 0  # the unknown id was trained on, without an error


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_exports_carry_the_metadata(manifests, controls):  # M0-M1 brief, "Export metadata" (added with Part C)
    from ro_tts_data.mel_contract import CONTRACT_V1
    from ro_tts_frontend import FRONTEND_VERSION
    from ro_tts_frontend.s2_labels import StressLabelStore

    a = controls[0]
    index = json.loads((a / "exports" / "index.json").read_text())
    assert [e["step"] for e in index["exports"]] == [STEPS]  # no export_steps: the final step only
    export = torch.load(a / "exports" / index["exports"][0]["file"], weights_only=True)
    assert export["format"] == "ro_tts.export/1" and export["step"] == STEPS
    labels = StressLabelStore.load(manifests / "stress_labels.jsonl", _sha(manifests / "stress_labels.jsonl"))
    assert export["frontend"] == {
        "name": "ro_tts_frontend",
        "version": FRONTEND_VERSION,
        "stress_mode": "factorised",
        "stress_labeller": labels.export_state(),  # S2 on A4′ labels: {id, sha256, header}
    }
    assert export["mel_contract_sha256"] == CONTRACT_V1.sha256
    assert export["mel_normalisation"] == {"kind": "none", "mean": None, "std": None}
    # S2 is a speaker arm (research/26 §3.1): the map of the 3 training speakers, ids 0-2, no adaptation speaker
    assert export["n_spks"] == N_SPK and sorted(export["speaker_ids"].values()) == list(range(N_SPK))
    assert export["speaker_map"]["adapt_speaker"] is None and export["model"]["spk_emb.weight"].shape == (N_SPK, 64)
    assert export["config"] == json.loads((a / "config.json").read_text())
    assert "init_from_sha256" not in export["identity"]  # RunIdentity omits its optional fields while unset
    assert _same_weights(export["model"], _final(a)["model"])


@pytest.mark.parametrize("stop_at", [3, 5], ids=["mid-epoch", "epoch-boundary"])
def test_resume_matches_uninterrupted(manifests, controls, tmp_path, stop_at):
    run_dir = tmp_path / "run"
    first = _run(manifests, run_dir, f"engine.stop_after_step={stop_at}")
    assert "stopped at step" in first.stdout
    assert read_status(run_dir).state == "stopped"
    second = _run(manifests, run_dir)
    assert f"resumed step-{stop_at:09d}.pt at step {stop_at}" in second.stdout
    assert _rows(run_dir) == _rows(controls[0])
    final = _final(run_dir)
    ctrl = _final(controls[0])
    assert _same_weights(final["model"], ctrl["model"])
    assert torch.equal(final["optimizer"]["state"][0]["exp_avg"], ctrl["optimizer"]["state"][0]["exp_avg"])


def test_resume_refuses_changed_identity(manifests, tmp_path):
    run_dir = tmp_path / "run"
    _run(manifests, run_dir, "engine.stop_after_step=2")
    res = _run(manifests, run_dir, "optim.lr=2e-4", check=False)  # trajectory config changed
    assert res.returncode != 0 and "run identity changed" in res.stderr


def test_invalid_config_is_refused_before_training(manifests, tmp_path):
    res = _run(manifests, tmp_path / "run", "model.n_stress=0", check=False)  # round2_s2 needs 4
    assert res.returncode != 0 and "arm round2_s2 needs" in res.stderr
    res = _run(manifests, tmp_path / "run", "+engine.typo=1", check=False)
    assert res.returncode != 0 and "Extra inputs are not permitted" in res.stderr
    assert not (tmp_path / "run").exists()


def test_mlflow_one_run_across_resume(manifests, tmp_path, monkeypatch):
    mlflow = pytest.importorskip("mlflow")
    monkeypatch.setenv("MLFLOW_ALLOW_FILE_STORE", "true")  # this process reads the file store too
    uri = f"file://{tmp_path / 'mlruns'}"
    env = {"MLFLOW_TRACKING_URI": uri, "MLFLOW_ALLOW_FILE_STORE": "true"}  # file store for tests only
    run_dir = tmp_path / "run"
    _run(manifests, run_dir, "engine.stop_after_step=3", env_extra=env)
    run_id = json.loads((run_dir / "run.json").read_text())["mlflow_run_id"]
    _run(manifests, run_dir, env_extra=env)
    assert json.loads((run_dir / "run.json").read_text())["mlflow_run_id"] == run_id
    assert _final(run_dir)["identity"]["mlflow_run_id"] == run_id
    client = mlflow.tracking.MlflowClient(tracking_uri=uri)
    run = client.get_run(run_id)
    assert run.info.status == "FINISHED" and run.data.tags["arm"] == "round2_s2"
    assert run.data.params["model.n_stress"] == "4" and run.data.params["engine.batch_size"] == "2"
    exp = client.get_experiment(run.info.experiment_id)
    assert exp.name == "round2-gradtts" and run.info.run_name == "gradtts-round2_s2-seed3"
    assert [m.step for m in client.get_metric_history(run_id, "train/dur")] == list(range(1, STEPS + 1))
    arts = {a.path for a in client.list_artifacts(run_id, "config")}
    assert {"config/resolved.json", "config/identity.json", "config/engine.json"} <= arts
    assert len(client.search_runs([run.info.experiment_id])) == 1


def test_adaptation_starts_from_base_weights_and_keeps_steps(manifests, controls, tmp_path):
    base = _final_export(controls[0])  # an S2 base must be an export: it records its labeller (S2 review I1)
    run_dir = tmp_path / "adapt"
    _run(
        manifests,
        run_dir,
        "adapt=bas_10",
        f"engine.init_from={base}",
        "engine.export_steps=[2,5]",
        "engine.max_steps=5",
        "engine.batch_size=4",
    )
    kept = sorted(p.name for p in (run_dir / "exports").glob("step-*.pt"))
    assert kept == ["step-000000002.pt", "step-000000005.pt"]
    final = _final(run_dir, step=5)
    assert final["identity"]["config_sha256"] != _final(controls[0])["identity"]["config_sha256"]
    # the engine records the base it pinned (M0-M1 item d)
    assert final["identity"]["init_from_sha256"] == hashlib.sha256(base.read_bytes()).hexdigest()
    assert (run_dir / "init_from.pt").read_bytes() == base.read_bytes()
    assert torch.equal(
        torch.load(run_dir / "exports" / kept[1], weights_only=True)["model"]["encoder.emb.weight"],
        final["model"]["encoder.emb.weight"],
    )
    # fresh optimizer: Adam's step count restarts at 0 (5 steps here), not 8 + 5
    assert int(final["optimizer"]["state"][0]["step"]) == 5
    # the base weights are what the adaptation starts from (and a random init is not)
    sys.path.insert(0, str(HERE))
    import train_engine

    cfg = train_engine.load_config(
        [
            "experiment=round2_s2",
            "adapt=bas_10",
            f"engine.init_from={base}",
            f"data.manifest_dir={manifests}",
            _labels(manifests),
            f"model.n_spks={N_SPK}",
            "data.val_split=train",
            f"engine.run_dir={tmp_path / 'pin'}",
        ]
    )
    from gradtts_ro.adapter import GradTTSAdapter

    # an S2 adaptation is an R1-spk adaptation (research/26 §3.1): the base's map plus the adaptation speaker
    speakers = train_engine.speaker_map(cfg, train_engine.base_speaker_map(cfg))
    assert speakers.speakers == tuple(sorted(_final(controls[0])["adapter"]["speaker_map"]["speakers"]))
    assert speakers.adapt_speaker is not None and speakers.n_rows == N_SPK + 1
    assert final["adapter"]["speaker_map"]["adapt_speaker"] == speakers.adapt_speaker
    adapter = GradTTSAdapter(cfg, speakers=speakers)
    model = adapter.build_model()
    adapter.init_weights(model, torch.load(cfg.engine.init_from, weights_only=True))
    got, want = model.state_dict(), _final(controls[0])["model"]
    rows = got.pop("spk_emb.weight")
    base_rows = want.pop("spk_emb.weight")
    assert torch.equal(rows[:N_SPK], base_rows) and torch.equal(rows[N_SPK], base_rows.mean(0))  # the mean row
    assert _same_weights(got, want)  # every other tensor, the stress table included
    ds = train_engine.build_dataset(cfg, speakers)
    assert {int(ds[i]["spk"]) for i in range(len(ds))} == {N_SPK}  # every adaptation utterance gets the mean row
    # The run itself started from the base (audit nit N5; the checks above call init_weights directly). Two Adam
    # steps at lr 1e-4 move a weight by about 2e-4, so the step-2 export stays within 1e-2 of the base everywhere,
    # while a random init is further than that from it: a run that skipped init_from fails here.
    trained = torch.load(run_dir / "exports" / kept[0], weights_only=True)["model"]
    assert cfg.optim.lr == 1e-4 and trained.keys() == got.keys() | {"spk_emb.weight"}
    drift = {k: (trained[k].float() - got[k].float()).abs().max().item() for k in got if got[k].is_floating_point()}
    assert max(drift.values()) < 1e-2, max(drift.items(), key=lambda kv: kv[1])
    fresh = GradTTSAdapter(cfg, speakers=speakers).build_model().state_dict()  # a random init is not the base
    assert (fresh["encoder.emb.weight"] - got["encoder.emb.weight"]).abs().max().item() > 1e-2
    assert cfg.engine.batch_size == 4 and cfg.engine.export_steps == (120, 400, 1000, 4000)


def test_adaptation_resumes_after_the_base_is_gone_and_refuses_another_base(manifests, controls, tmp_path):
    import shutil

    src = _final_export(controls[0])  # an S2 base must be an export: it records its labeller (S2 review I1)
    base = tmp_path / "base.pt"
    shutil.copyfile(src, base)
    run_dir = tmp_path / "adapt"
    args = (
        "adapt=bas_10",
        f"engine.init_from={base}",
        "engine.export_steps=[4]",
        "engine.max_steps=5",
        "engine.batch_size=4",
    )
    _run(manifests, run_dir, *args, "engine.stop_after_step=2")
    other = tmp_path / "other.pt"
    torch.save({"model": {k: v + 1 for k, v in _final(controls[0])["model"].items()}}, other)
    res = _run(manifests, run_dir, *args[:1], f"engine.init_from={other}", *args[2:], check=False)
    assert res.returncode != 0 and "differs from the weights this run started from" in res.stderr
    base.unlink()  # e.g. rotated away by the still-running base run
    second = _run(manifests, run_dir, *args)
    assert "resumed step-000000002.pt at step 2" in second.stdout
    assert read_status(run_dir).state == "finished"
    assert (run_dir / "exports" / "step-000000004.pt").exists()
    wrong_arm = tmp_path / "marks.pt"
    # with the S2 base's speaker map (S2 is a speaker arm), so the arm check is what refuses it
    torch.save({"model": _final(controls[0])["model"], "arm": "round1_marks", "adapter": _final(controls[0])["adapter"]},
               wrong_arm)  # fmt: skip
    res = _run(manifests, tmp_path / "adapt2", "adapt=bas_10", f"engine.init_from={wrong_arm}", *args[2:], check=False)
    assert res.returncode != 0 and "trained for arm round1_marks, not round2_s2" in res.stderr


def test_s2_adaptation_refuses_a_checkpoint_base(manifests, controls, tmp_path):
    """S2 review I1: an engine checkpoint records no frontend, so it can't prove which stress labeller its weights
    were trained on; an S2 adaptation refuses it before anything is pinned."""
    man = json.loads((controls[0] / "checkpoints" / "manifest.json").read_text())
    ckpt = controls[0] / "checkpoints" / man["generations"][-1]["file"]
    run_dir = tmp_path / "adapt"
    steps = ("engine.export_steps=[2]", "engine.max_steps=2")  # the adaptation sets export at 120+ steps
    res = _run(manifests, run_dir, "adapt=bas_10", f"engine.init_from={ckpt}", *steps, check=False)
    assert res.returncode != 0 and "can't prove which stress labeller" in res.stderr
    assert not (run_dir / "init_from.pt").exists()
