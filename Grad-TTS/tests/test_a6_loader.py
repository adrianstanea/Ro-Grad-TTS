"""A6 gates-first tests (umbrella docs/collab/contract/A6-brief.md §3 and §5, signed by THESIS 2026-12-07), Grad-TTS.

Written and run at the pre-change commit (fork main 103aa72) before the loader is edited. The change (option A):
``TextMelDataset`` reads its manifest through ``ro_tts_data.contracts.read_manifest_rows`` (``model_dump(exclude_unset=
True)``), ``from params import seed`` becomes the module constant ``MANIFEST_SHUFFLE_SEED = 37``, and
``random.seed(37); random.shuffle(rows)`` becomes ``random.Random(MANIFEST_SHUFFLE_SEED).shuffle(rows)`` (§5 ruling 4:
the key stays the constant 37, not the run seed).

CRITERIA (fixed before the change):

- T1, global-RNG invariance: from sentinel states of Python's, NumPy's and torch's global RNGs, building the training
  set (the engine path, ``train_engine.build_dataset``) and a validation set (the same arguments on the val
  manifest; the Grad-TTS engine path builds no val dataset) and iterating one epoch of each through the engine's
  DataLoader (num workers 0 and 2) leaves all three states unchanged. RED before the change (``random.seed(37)`` in
  ``__init__``), green after. ``test_t1_iteration_alone`` (diagnostic) isolates the iteration: green before and after.
- T2, order pin (differential, no constant): the ids of the training set built through the engine path
  (``load_config`` + ``build_dataset``) equal the frozen pre-change dataset's, for run seeds 1 and 3, and are the same
  for both seeds (the constant-37 key); the val manifest's order likewise. The order is never the file order (a
  no-shuffle mutant is visible). Green before (old == old); after, it compares old against new.
- T3b, stricter reader (synthetic): building a dataset from a manifest with an unknown key, or with an empty ``text``,
  raises ``ValueError`` naming ``<path>:<line>:``. RED before (``json.loads`` accepts both): the intended behaviour
  change. ``test_t3_rows_key_identical`` (synthetic): a dataset's rows equal ``json.loads``'s rows key for key and type
  for type (rows without the optional keys included), green before and after; a ``model_dump()`` without
  ``exclude_unset`` turns it red.

The real-manifest part of T3 is tests/test_a6_manifests.py. Fixtures are synthetic ASCII (tests/a6_support.py).
"""

import os
import re
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "tests"))
os.environ.pop("GRADTTS_ARM", None)

import ro_tts_frontend  # noqa: E402,F401  imported before any sentinel: get_pair imports it lazily

import train_engine  # noqa: E402
from a6_support import (  # noqa: E402
    engine_loader,
    file_ids,
    ids,
    load_frozen,
    make_rows,
    rng_snapshot,
    set_sentinels,
    typed,
    write_manifest,
)
from data import TextMelBatchCollate, TextMelDataset  # noqa: E402
from ro_tts_data.contracts import read_manifest_rows  # noqa: E402

N_TRAIN, N_VAL = 72, 66  # >= 64 rows (brief §3 T1); different sizes so a train/val mix-up shows
BATCH = 8


@pytest.fixture(scope="module")
def manifests(tmp_path_factory):
    d = tmp_path_factory.mktemp("a6g")
    write_manifest(d / "train.jsonl", make_rows("tr", N_TRAIN, d / "wavs"))
    write_manifest(d / "val.jsonl", make_rows("va", N_VAL, d / "wavs"))
    return d


def load(manifests, seed):
    return train_engine.load_config(
        [
            "experiment=round1",
            f"seed={seed}",
            f"data.manifest_dir={manifests}",
            f"engine.batch_size={BATCH}",
            "engine.num_workers=0",
            "compile=eager",
        ]
    )


def _args(d):
    """``build_dataset``'s positional and keyword arguments at the pin, for another manifest of the config."""
    return (None, d.add_blank, d.n_fft, d.n_feats, d.sample_rate, d.hop_length, d.win_length, d.f_min, d.f_max), {
        "stress_mode": d.stress_mode
    }


def old_dataset(cfg, path):
    args, kwargs = _args(cfg.data)
    return load_frozen().TextMelDataset(path, *args, **kwargs)


def val_dataset(cfg):
    args, kwargs = _args(cfg.data)
    return TextMelDataset(cfg.data.val_manifest, *args, **kwargs)


# --- T1 ------------------------------------------------------------------------------------------------------------


def _iterate_epoch(datasets, cfg, num_workers):
    seen = 0
    for ds in datasets:
        loader = engine_loader(
            ds, TextMelBatchCollate(), seed=cfg.engine.effective_data_seed, batch_size=BATCH, num_workers=num_workers
        )
        for batch in loader:
            seen += batch["x"].shape[0]
    return seen


@pytest.mark.parametrize("num_workers", [0, 2])
def test_t1_global_rng_invariance(manifests, num_workers):
    cfg = load(manifests, 1)
    before = set_sentinels()
    datasets = (train_engine.build_dataset(cfg, None), val_dataset(cfg))
    after_build = rng_snapshot()
    seen = _iterate_epoch(datasets, cfg, num_workers)
    after_epoch = rng_snapshot()
    assert seen == (N_TRAIN // BATCH + N_VAL // BATCH) * BATCH  # one full epoch of each set went through
    changed = [n for n, a, b in zip(("python", "numpy", "torch"), before, after_build) if a != b]
    assert changed == [], f"building the datasets moved the global RNG(s) {changed}"
    changed = [n for n, a, b in zip(("python", "numpy", "torch"), before, after_epoch) if a != b]
    assert changed == [], f"iterating one epoch moved the global RNG(s) {changed}"


@pytest.mark.parametrize("num_workers", [0, 2])
def test_t1_iteration_alone_leaves_global_rng(manifests, num_workers):
    """Diagnostic: the datasets are built before the sentinels, so only the engine DataLoader's epoch is measured."""
    cfg = load(manifests, 1)
    datasets = (train_engine.build_dataset(cfg, None), val_dataset(cfg))
    before = set_sentinels()
    _iterate_epoch(datasets, cfg, num_workers)
    changed = [n for n, a, b in zip(("python", "numpy", "torch"), before, rng_snapshot()) if a != b]
    assert changed == []


# --- T2 ------------------------------------------------------------------------------------------------------------


def test_t2_order_pinned_to_the_pre_change_loader(manifests):
    orders = {}
    for seed in (1, 3):
        cfg = load(manifests, seed)
        assert cfg.seed == seed
        new_train, new_val = ids(train_engine.build_dataset(cfg, None)), ids(val_dataset(cfg))
        assert new_train == ids(old_dataset(cfg, cfg.data.train_manifest)), seed
        assert new_val == ids(old_dataset(cfg, cfg.data.val_manifest)), seed
        orders[seed] = (new_train, new_val)
    assert orders[1] == orders[3]  # the constant-37 key: the run seed does not enter the pre-shuffle
    # the fixture separates a no-shuffle mutant
    assert orders[1][0] != file_ids(manifests / "train.jsonl")
    assert orders[1][1] != file_ids(manifests / "val.jsonl")


# --- T3b and synthetic T3 ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("defect", ["extra_key", "empty_text"])
def test_t3b_dataset_refuses_an_invalid_row(tmp_path, defect):
    rows = make_rows("bad", 4)
    if defect == "extra_key":
        rows[2]["unexpected"] = "x"
    else:
        rows[2]["text"] = ""
    path = write_manifest(tmp_path / f"{defect}.jsonl", rows)
    with pytest.raises(ValueError, match=re.escape(f"{path}:3:")):
        read_manifest_rows(path)  # the contract refuses the fixture (control)
    with pytest.raises(ValueError, match=re.escape(f"{path}:3:")):
        TextMelDataset(path, None)


def test_t3_rows_key_identical(tmp_path):
    rows = make_rows("ok", 12, tmp_path / "wavs")
    assert any("duration" not in r for r in rows) and any("duration" in r for r in rows)
    path = write_manifest(tmp_path / "ok.jsonl", rows)
    got = sorted(TextMelDataset(path, None).filepaths_and_text, key=lambda r: r["id"])
    assert typed(got) == typed(sorted(rows, key=lambda r: r["id"]))
