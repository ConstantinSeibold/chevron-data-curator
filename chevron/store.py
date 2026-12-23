"""On-disk project layout + atomic IO for a curation project.

    <project_dir>/
      state.json          CuratorState.to_dict() — config + taxonomy + meta(overlay) + order  (source of truth)
      manifest.json       {schema_version, coll_version, processed_paths[], n_instances}
      collection.pkl      the heavy {records, feats, n_images} collection (pickle)
      collection_shards/  append-only per-chunk inference shards (shard_*.pkl) — incremental ingest;
                          folded into collection.pkl on merge/open (crash-recovered if interrupted)
      ingests.jsonl       append-only registry of each (re)inference run {ingest_id, ts, n_*, batch_ids}
                          — lets a view SCOPE to one ingest's instances ("show only the latest preds")
      history.jsonl       append-only command/audit log (undo/redo + provenance)
      refine/<iuid>.pkl   reversible refine overlay {base_rle, ops[], result_rle, shape}
      cluster_cache/<k>.npz  cached FINCH partitions, keyed by (spec, distance, ..., coll_version)
      snapshots/<ts>/     coarse restore points (state.json + manifest.json copies)
      exports/            COCO exports

All small-file writes are tmp -> os.replace (atomic on POSIX).
"""
from __future__ import annotations

import json
import os
import pickle
import shutil
import time
import uuid
from pathlib import Path
from typing import Any

import numpy as np

from . import atomic as _atomic

from .state import CuratorState

SCHEMA_VERSION = 1



class Store:
    def __init__(self, project_dir: str | Path):
        self.dir = Path(project_dir)
        self.refine_dir = self.dir / "refine"
        self.cache_dir = self.dir / "cluster_cache"
        self.snap_dir = self.dir / "snapshots"
        self.export_dir = self.dir / "exports"

    # ---- layout ------------------------------------------------------------
    def ensure(self) -> None:
        for d in (self.dir, self.refine_dir, self.cache_dir, self.snap_dir, self.export_dir):
            d.mkdir(parents=True, exist_ok=True)

    def is_project(self) -> bool:
        return (self.dir / "state.json").exists()

    @property
    def state_path(self) -> Path: return self.dir / "state.json"
    @property
    def manifest_path(self) -> Path: return self.dir / "manifest.json"
    @property
    def collection_path(self) -> Path: return self.dir / "collection.pkl"
    @property
    def notes_path(self) -> Path: return self.dir / "image_notes.json"

    def load_notes(self) -> dict:
        """{image_id (str): note} — the annotator's free-text note per image (Image view)."""
        try:
            return json.loads(self.notes_path.read_text())
        except FileNotFoundError:
            return {}

    def save_notes(self, notes: dict) -> None:
        self._write_json(self.notes_path, notes)

    @property
    def history_path(self) -> Path: return self.dir / "history.jsonl"

    # ---- atomic primitives -------------------------------------------------
    @staticmethod
    def _tmp(path: Path) -> Path:
        # UNIQUE temp name per write: the threaded server runs requests in parallel, so a fixed
        # "<file>.tmp" lets two concurrent saves collide (one os.replace moves the shared tmp, the
        # other then FileNotFoundErrors). os.replace stays atomic; the unique name avoids the race.
        return path.with_suffix(path.suffix + f".{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")

    def _write_json(self, path: Path, obj: Any) -> None:
        tmp = self._tmp(path)
        # compact (no indent): state.json reaches multi-MB at scale; pretty-printing ~doubles its size and
        # serialize time on every save for a machine-only file. Separators drop the post-`,`/`:` spaces too.
        tmp.write_text(json.dumps(obj, default=_json_default, separators=(",", ":")))
        _atomic.replace(tmp, path)

    def _write_bytes(self, path: Path, data: bytes) -> None:
        tmp = self._tmp(path)
        tmp.write_bytes(data)
        _atomic.replace(tmp, path)

    # ---- state / manifest --------------------------------------------------
    def save_state(self, state: CuratorState) -> None:
        self.ensure()
        self._write_json(self.state_path, state.to_dict())

    def load_state(self) -> CuratorState:
        return CuratorState.from_dict(json.loads(self.state_path.read_text()))

    def save_manifest(self, manifest: dict) -> None:
        self.ensure()
        self._write_json(self.manifest_path, manifest)

    def load_manifest(self) -> dict:
        if self.manifest_path.exists():
            return json.loads(self.manifest_path.read_text())
        return {"schema_version": SCHEMA_VERSION, "coll_version": 0, "processed_paths": [], "n_instances": 0}

    # ---- collection (heavy pickle) ----------------------------------------
    def save_collection(self, collection: dict) -> None:
        self.ensure()
        tmp = self._tmp(self.collection_path)
        with open(tmp, "wb") as f:
            pickle.dump(collection, f, protocol=4)
        _atomic.replace(tmp, self.collection_path)

    def load_collection(self) -> dict:
        with open(self.collection_path, "rb") as f:
            return pickle.load(f)

    def has_collection(self) -> bool:
        return self.collection_path.exists()

    # ---- append-only ingest shards (incremental, crash-safe, RAM-bounded) -------------------------
    @property
    def shard_dir(self) -> Path:
        return self.dir / "collection_shards"

    def append_collection_shard(self, batch: dict) -> Path:
        """Persist one inference chunk as its OWN shard file. Append-only: never rewrites prior shards
        or the (large) collection.pkl, so an interrupted ingest keeps every finished chunk and RAM is
        bounded to one chunk. Zero-padded sequence so a name-sort == write order; tmp -> os.replace."""
        self.shard_dir.mkdir(parents=True, exist_ok=True)
        seq = len(list(self.shard_dir.glob("shard_*.pkl")))
        dst = self.shard_dir / f"shard_{seq:06d}_{uuid.uuid4().hex[:8]}.pkl"
        tmp = self._tmp(dst)
        with open(tmp, "wb") as f:
            pickle.dump(batch, f, protocol=4)
        _atomic.replace(tmp, dst)
        return dst

    def list_collection_shards(self) -> list[Path]:
        if not self.shard_dir.exists():
            return []
        return sorted(self.shard_dir.glob("shard_*.pkl"))

    def load_collection_shards(self) -> dict | None:
        """Concat all pending shards (in write order) into one collection dict, or None if there are
        none. A truncated/corrupt shard (disk-full / interrupted write) is skipped, not fatal."""
        from . import collect as _co
        merged = None
        for p in self.list_collection_shards():
            try:
                with open(p, "rb") as f:
                    b = pickle.load(f)
            except (EOFError, pickle.UnpicklingError, OSError):
                continue
            merged = b if merged is None else _co.concat_collections(merged, b)
        return merged

    def clear_collection_shards(self) -> None:
        if self.shard_dir.exists():
            shutil.rmtree(self.shard_dir, ignore_errors=True)

    # ---- ingest registry (jsonl) — one record per (re)inference run, for view-scoping ----
    @property
    def ingests_path(self) -> Path: return self.dir / "ingests.jsonl"

    def append_ingest_event(self, record: dict) -> None:
        self.ensure()
        with open(self.ingests_path, "a") as f:
            f.write(json.dumps(record, default=_json_default) + "\n")

    def read_ingests(self) -> list[dict]:
        if not self.ingests_path.exists():
            return []
        return [json.loads(ln) for ln in self.ingests_path.read_text().splitlines() if ln.strip()]

    # ---- history (jsonl) ---------------------------------------------------
    def append_history(self, record: dict) -> None:
        self.ensure()
        with open(self.history_path, "a") as f:
            f.write(json.dumps(record, default=_json_default) + "\n")

    def read_history(self, limit: int | None = None) -> list[dict]:
        if not self.history_path.exists():
            return []
        lines = self.history_path.read_text().splitlines()
        if limit:
            lines = lines[-limit:]
        return [json.loads(ln) for ln in lines if ln.strip()]

    # ---- merge log (jsonl) — training signal for the merge recommender (survives undo/unmerge) ----
    @property
    def merge_log_path(self) -> Path: return self.dir / "merge_log.jsonl"

    def append_merge_event(self, record: dict) -> None:
        self.ensure()
        with open(self.merge_log_path, "a") as f:
            f.write(json.dumps(record, default=_json_default) + "\n")

    def read_merge_events(self) -> list[dict]:
        if not self.merge_log_path.exists():
            return []
        return [json.loads(ln) for ln in self.merge_log_path.read_text().splitlines() if ln.strip()]

    # ---- training-loop lineage (jsonl) — dataset version -> checkpoint -> eval metric (the retrain loop) ----
    @property
    def lineage_path(self) -> Path: return self.dir / "lineage.jsonl"

    def append_lineage_event(self, record: dict) -> None:
        self.ensure()
        with open(self.lineage_path, "a") as f:
            f.write(json.dumps(record, default=_json_default) + "\n")

    def read_lineage(self) -> list[dict]:
        if not self.lineage_path.exists():
            return []
        return [json.loads(ln) for ln in self.lineage_path.read_text().splitlines() if ln.strip()]

    # ---- refine overlays ---------------------------------------------------
    def refine_path(self, iuid: str) -> Path:
        return self.refine_dir / f"{iuid}.pkl"

    def save_refine(self, iuid: str, obj: dict) -> None:
        self.refine_dir.mkdir(parents=True, exist_ok=True)
        self._write_bytes(self.refine_path(iuid), pickle.dumps(obj, protocol=4))

    def load_refine(self, iuid: str) -> dict | None:
        p = self.refine_path(iuid)
        if not p.exists():
            return None
        try:
            with open(p, "rb") as f:
                return pickle.load(f)
        except (EOFError, pickle.UnpicklingError, OSError):
            return None                                   # a truncated/corrupt overlay (e.g. a disk-full
                                                          # write) must not crash project open — skip it


    def delete_refine(self, iuid: str) -> None:
        p = self.refine_path(iuid)
        if p.exists():
            p.unlink()

    # ---- re-mask candidates -------------------------------------------------
    @property
    def candidates_path(self) -> Path:
        return self.dir / "mask_candidates.pkl"

    def save_candidates(self, obj: dict) -> None:
        tmp = self._tmp(self.candidates_path)
        with open(tmp, "wb") as f:
            pickle.dump(obj, f, protocol=4)
        _atomic.replace(tmp, self.candidates_path)

    def load_candidates(self) -> dict:
        p = self.candidates_path
        if not p.exists():
            return {}
        try:
            with open(p, "rb") as f:
                return pickle.load(f)
        except (EOFError, pickle.UnpicklingError, OSError):
            return {}                                     # losing review alternatives must not block open

    # ---- cluster cache (npz) ----------------------------------------------
    def cache_path(self, key: str) -> Path:
        return self.cache_dir / f"{key}.npz"

    def save_cache(self, key: str, partitions: np.ndarray, counts: list[int], order: list[str]) -> None:
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(self.cache_path(key), partitions=partitions,
                            counts=np.asarray(counts), order=np.asarray(order, dtype=object))

    def load_cache(self, key: str):
        p = self.cache_path(key)
        if not p.exists():
            return None
        z = np.load(p, allow_pickle=True)
        return z["partitions"], [int(x) for x in z["counts"]], list(z["order"])

    def clear_cache(self) -> None:
        if self.cache_dir.exists():
            for f in self.cache_dir.glob("*.npz"):
                f.unlink()

    # ---- snapshots ---------------------------------------------------------
    def snapshot(self, tag: str = "") -> str:
        """Copy the small state files into snapshots/<ts><_tag>/ . Returns the snapshot dir name."""
        self.snap_dir.mkdir(parents=True, exist_ok=True)
        name = f"{int(time.time())}{('_' + tag) if tag else ''}"
        dst = self.snap_dir / name
        dst.mkdir(exist_ok=True)
        for p in (self.state_path, self.manifest_path):
            if p.exists():
                shutil.copy2(p, dst / p.name)
        return name


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"not JSON-serializable: {type(o)}")
