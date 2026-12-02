"""Model registry (a table in the journal). Models are only ever paper-traded; nothing here can
touch a broker."""
from __future__ import annotations

import json
from pathlib import Path

from tradebot.paper.journal import Journal, now_epoch


def register_model(j: Journal, model_id: str, job_id: int, feature_version: str, version_hash: str, rel_path: str,
                   metrics: dict, sessions: list[str]) -> None:
    j.execute("INSERT OR REPLACE INTO models VALUES (?,?,?,?,?,?,?,?,?)",
              (model_id, now_epoch(), job_id, feature_version, version_hash, rel_path, json.dumps(metrics), "candidate", json.dumps(sessions)))
    j.commit()


def shadow_models(j: Journal, k: int) -> list[dict]:
    """Newest `k` models whose feature code still matches the current features (others can't be scored)."""
    from tradebot.features.compute import feature_version_hash
    from tradebot.features.groups import default_registry

    cols = ",".join(default_registry().columns)
    rows = j.query("SELECT id, path, metrics, version_hash FROM models WHERE status IN ('candidate','shadow') ORDER BY created_at DESC, id DESC")
    out = []
    for r in rows.iter_rows(named=True):
        d = Path(j.path.parent) / r["path"]
        meta = json.loads((d / "meta.json").read_text()) if (d / "meta.json").exists() else None
        if meta is None or ",".join(meta["features"]) != cols:
            continue
        out.append({"id": r["id"], "path": str(d), "metrics": json.loads(r["metrics"])})
        if len(out) >= k:
            break
    _ = feature_version_hash
    return out


def list_models(j: Journal):
    return j.query("SELECT id, created_at, job_id, version_hash, status, metrics FROM models ORDER BY created_at DESC")


def set_status(j: Journal, model_id: str, status: str) -> None:
    j.execute("UPDATE models SET status=? WHERE id=?", (status, model_id))
    j.commit()
