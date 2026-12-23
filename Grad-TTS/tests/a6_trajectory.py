"""A6 T4 per-arm trajectory driver (umbrella docs/collab/contract/A6-brief.md §3 T4), Grad-TTS. Not collected by pytest.

Trains one arm for ``STEPS`` steps through the engine path exactly as ``python train_engine.py`` does
(``train_engine.load_config`` + ``build_engine`` + ``Engine.fit``), CPU fp32, deterministic and eager
(``compile=eager``: a bare arm trains compiled, configs/train.yaml; the data path is the same), and writes its records
as JSON:

- ``init``: sha256 of the model ``state_dict`` before step 1 (after ``init_from`` for an adaptation);
- ``steps``: per step, the sha256 of the batch's utterance ids (the engine sampler's indices into the dataset's rows;
  Grad-TTS batches carry no ids, so the batch size is cross-checked), the batch size, the ``metrics.jsonl`` train row
  (loss terms, grad norms, lr, epoch; floats as ``float.hex``) and the sha256 of the ``state_dict`` after the step;
- ``val``: the ``metrics.jsonl`` ``val/*`` rows by step: none for Grad-TTS (``GradTTSAdapter`` has no ``validate``),
  kept so the record format is the Matcha one;
- ``exports``: per export (``export_steps`` and the final step), the sha256 of its ``model`` tensors and of the whole
  export in a canonical form. The canonical form leaves out the identity fields that change by design or depend on the
  host (``code_commit``, ``train_package_sha256``, ``image``, ``config_sha256``, ``init_from_sha256``, ``mlflow_run_id``;
  brief §2 "What does change") and writes the parent of the run root (the directory every T4 run of a session
  lives in, so a base's export path in an adaptation's ``init_from`` too) as ``<WORK>`` in the resolved config. The
  export file's own sha256 is therefore not pinned: it holds that path, the fork commit and the image id.

``--compile-encoder`` (the compiled-encoder trajectory, tests/test_a6_compiled_trajectory.py; OPEN_QUESTIONS #7,
2026-12-23): the same run with ``compile=eager`` replaced by ``engine.compile_targets=[encoder]`` (the round's inductor
backend on the encoder only, the target CPU inductor can compile; the bare arms compile ``[encoder, decoder.estimator]``,
configs/compile/inductor.yaml), ``--steps`` steps and only the final export. Its records add ``dynamo``: dynamo's
``unique_graphs`` and ``calls_captured`` counts (a graph break splits a compiled target into more graphs; in this torch
build dynamo's ``graph_break`` counter stays empty for the breaks seen, so the graph counts are pinned). An eager run misses changes that act only under compile: a graph break in a compiled
target changes how the compiled graphs draw dropout random numbers, and so the trajectory, without changing any eager
value.

Only digests and floats are written: no utterance id, text or path. Usage (inside the arm's container, CPU):

    python tests/a6_trajectory.py <arm> <run root> <out.json> [--train <split>] [--adapt <set> --init-from <export>]
        [--manifest-dir <dir>] [--compile-encoder --steps <n>]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]  # Grad-TTS/
sys.path.insert(0, str(ROOT))
os.environ.pop("GRADTTS_ARM", None)

STEPS = 5
EXPORT_STEPS = (3,)  # plus the final step, which the engine always exports
SEED = 1
THREADS = 4  # pinned: CPU reductions may split work by thread count (4: the shared-server CPU limit)
MANIFESTS = Path("/store/manifests/swara1-round1-f30751f")
VAL = MANIFESTS / "val.jsonl"  # 64 rows, 16 speakers x 4: the train set of every base arm here (brief §3 T4)
VAL_SPLIT = "val"
VOLATILE_IDENTITY = (
    "code_commit",
    "train_package_sha256",
    "image",
    "config_sha256",
    "init_from_sha256",
    "mlflow_run_id",
)
VOLATILE_ROW = ("time", "elapsed")

# Arm inputs (read-only, /store): the A4′ sidecar (docs/collab/contract/S2-sidecar-f67bc867.md) for the factorised arms.
S2_LABELS = (
    "data.stress_labels={sidecar:'/store/stress/a4prime-f67bc867/swara1-round1-f30751f/stress_labels.jsonl',"
    "sha256:'d5390e4d725da01018a91ecbe9d04dfb92a04c03fbe22b23599efd76cb0ee92d'}"
)
ARM_INPUTS = {
    "round1": [],
    "round1_marks": [],
    "round1_spk": [],
    "round2_s2": [S2_LABELS],
    "round2_s5": [S2_LABELS],
    "round3_g2": [],
}
ADAPTATION = ("round1", "bas_10")  # (base arm, adaptation set): init_from the base's final T4 export


def sha256_json(obj) -> str:
    return hashlib.sha256(json.dumps(obj, separators=(",", ":"), sort_keys=True).encode()).hexdigest()


def fingerprint(state: dict) -> str:
    """sha256 over (name, dtype, shape, raw bytes) of every entry, in order (tests/test_default_arms_unchanged.py)."""
    import torch

    h = hashlib.sha256()
    for name, value in state.items():
        h.update(f"{name}\0{value.dtype}\0{tuple(value.shape)}\0".encode())
        h.update(value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def _canon(h, obj) -> None:
    import torch

    if isinstance(obj, torch.Tensor):
        t = obj.detach().cpu().contiguous()
        h.update(f"T{t.dtype}{tuple(t.shape)}\0".encode())
        h.update(t.reshape(-1).view(torch.uint8).numpy().tobytes())
    elif isinstance(obj, dict):
        h.update(f"D{len(obj)}\0".encode())
        for k in sorted(obj, key=str):
            _canon(h, str(k))
            _canon(h, obj[k])
    elif isinstance(obj, (list, tuple)):
        h.update(f"L{len(obj)}\0".encode())
        for v in obj:
            _canon(h, v)
    elif isinstance(obj, float):
        h.update(f"F{obj.hex()}\0".encode())
    elif obj is None or isinstance(obj, (bool, int, str)):
        h.update(f"{type(obj).__name__}:{obj!r}\0".encode())
    else:
        raise TypeError(f"no canonical form for {type(obj).__name__}")


def export_digest(payload: dict, work: str) -> str:
    payload = dict(payload)
    payload["identity"] = {k: v for k, v in payload["identity"].items() if k not in VOLATILE_IDENTITY}
    payload["config"] = json.loads(json.dumps(payload["config"]).replace(work, "<WORK>"))
    h = hashlib.sha256()
    _canon(h, payload)
    return h.hexdigest()


def hexed(row: dict) -> dict:
    return {k: (v.hex() if isinstance(v, float) else v) for k, v in row.items() if k not in VOLATILE_ROW}


def overrides(arm: str, run_root: Path, train: str | None, init_from: Path | None, adapt: str | None,
              manifest_dir: Path | None = None, *, steps: int = STEPS, export_steps: tuple[int, ...] = EXPORT_STEPS,
              compile_encoder: bool = False) -> list[str]:  # fmt: skip
    out = [
        f"experiment={arm}",
        f"seed={SEED}",
        f"run_root={run_root}",
        f"engine.max_steps={steps}",
        "engine.log_every=1",
        f"engine.export_steps=[{','.join(map(str, export_steps))}]",
        f"engine.save_every={steps}",
        "engine.mixed_precision=no",
        "engine.experiment=null",
        "engine.compile_targets=[encoder]" if compile_encoder else "compile=eager",
        *ARM_INPUTS[arm],
    ]
    if adapt is not None:
        out += [f"adapt={adapt}", f"engine.init_from={init_from}"]
    if train is not None:
        out.append(f"data.train_split={train}")
    if manifest_dir is not None:  # the negative control only (a scratch copy with two rows swapped)
        out.append(f"data.manifest_dir={manifest_dir}")
    return out


def trajectory(arm: str, run_root: Path, *, train: str | None = VAL_SPLIT, init_from: Path | None = None,
               adapt: str | None = None, manifest_dir: Path | None = None, n_steps: int = STEPS,
               compile_encoder: bool = False) -> dict:  # fmt: skip
    """Train ``arm`` (or its ``adapt`` adaptation from ``init_from``) in this process and return its records."""
    import torch

    from train_engine import build_engine, load_config

    torch.set_num_threads(THREADS)
    os.environ.pop("MLFLOW_TRACKING_URI", None)
    assert not torch.cuda.is_available(), "T4 runs on the CPU (run_cpu.sh masks the GPUs)"
    run_root = Path(run_root)
    export_steps = () if compile_encoder else EXPORT_STEPS
    cfg = load_config(overrides(arm, run_root, train, init_from, adapt, manifest_dir, steps=n_steps,
                                export_steps=export_steps, compile_encoder=compile_encoder))  # fmt: skip
    assert cfg.engine.deterministic and cfg.engine.mixed_precision == "no"
    assert list(cfg.engine.compile_targets) == (["encoder"] if compile_encoder else [])
    engine = build_engine(cfg)
    rows = engine.dataset.filepaths_and_text
    assert len({r["id"] for r in rows}) == len(rows)

    order: list[list[int]] = []  # every batch the engine's sampler hands the DataLoader, in order
    batches = engine.sampler.batches

    def logged_batches(epoch):
        out = batches(epoch)
        order.extend(out)
        return out

    engine.sampler.batches = logged_batches
    steps: list[dict] = []
    train_step = engine._train_step  # pylint: disable=protected-access

    def recorded_step(batch):
        ids = [rows[i]["id"] for i in order[len(steps)]]
        assert batch["x"].shape[0] == len(ids), "the batch is not the sampler's"
        out = train_step(batch)
        steps.append({"batch": sha256_json(ids), "n": len(ids), "params": fingerprint(engine.unwrapped.state_dict())})
        return out

    engine._train_step = recorded_step  # pylint: disable=protected-access
    init = fingerprint(engine.unwrapped.state_dict())
    assert engine.fit() == "finished"
    run_dir = Path(cfg.engine.run_dir)
    metrics = [json.loads(line) for line in (run_dir / "metrics.jsonl").read_text().splitlines()]
    train_rows = [m for m in metrics if "loss" in m]
    assert [m["step"] for m in train_rows] == list(range(1, n_steps + 1)) and len(steps) == n_steps
    for rec, row in zip(steps, train_rows):
        rec["row"] = hexed(row)
    val = {str(m["step"]): hexed(m) for m in metrics if any(k.startswith("val/") for k in m)}
    index = json.loads((run_dir / "exports" / "index.json").read_text())
    exports = []
    for e in index["exports"]:
        payload = torch.load(run_dir / "exports" / e["file"], map_location="cpu", weights_only=True)
        assert payload["step"] == e["step"]
        exports.append({"step": e["step"], "model": fingerprint(payload["model"]),
                        "export": export_digest(payload, str(run_root.parent))})  # fmt: skip
    assert [e["step"] for e in exports] == [*export_steps, n_steps]
    out = {"init": init, "steps": steps, "val": val, "exports": exports}
    if compile_encoder:
        from torch._dynamo.utils import counters

        out["dynamo"] = {k: int(counters["stats"][k]) for k in ("calls_captured", "unique_graphs")}
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("arm")
    p.add_argument("run_root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--train", default=VAL_SPLIT, help="the train split (a manifest name in the manifest dir)")
    p.add_argument("--init-from", type=Path)
    p.add_argument("--adapt")
    p.add_argument("--manifest-dir", type=Path)
    p.add_argument("--compile-encoder", action="store_true", help="inductor on the encoder (not compile=eager)")
    p.add_argument("--steps", type=int, default=STEPS)
    a = p.parse_args()
    train = None if a.adapt else a.train  # an adaptation trains on its own set (configs/adapt)
    rec = trajectory(a.arm, a.run_root, train=train, init_from=a.init_from, adapt=a.adapt, manifest_dir=a.manifest_dir,
                     n_steps=a.steps, compile_encoder=a.compile_encoder)  # fmt: skip
    a.out.write_text(json.dumps(rec, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(f"[a6_trajectory] {a.arm}{'/' + a.adapt if a.adapt else ''}: {len(rec['steps'])} steps")
