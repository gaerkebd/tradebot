"""A small durable job queue in the journal. Paper sessions enqueue training jobs automatically;
a worker (`tradebot train`, or the end of `tradebot run`) executes them."""
from __future__ import annotations

import json
import logging
import traceback

from tradebot.paper.journal import Journal, now_epoch
from tradebot.pipeline.dataset import usable_sessions

log = logging.getLogger("tradebot.queue")


def enqueue(j: Journal, kind: str = "train_model", trigger: str = "manual", params: dict | None = None) -> int:
    cur = j.execute("INSERT INTO training_jobs(created_at,kind,status,trigger,params) VALUES (?,?,?,?,?)",
                    (now_epoch(), kind, "queued", trigger, json.dumps(params or {})))
    j.commit()
    return int(cur.lastrowid)


def maybe_enqueue_training(cfg, j: Journal) -> int | None:
    """Queue a training job when enough NEW sessions have been collected since the last one."""
    pc = cfg.paper.pipeline
    n = len(usable_sessions(cfg))
    if n < pc.min_sessions:
        return None
    if j.conn.execute("SELECT COUNT(*) FROM training_jobs WHERE status IN ('queued','running')").fetchone()[0]:
        return None
    last = j.conn.execute("SELECT result FROM training_jobs WHERE status='done' ORDER BY id DESC LIMIT 1").fetchone()
    seen = json.loads(last[0]).get("n_sessions", 0) if last else 0
    if last and n - seen < pc.retrain_every_sessions:
        return None
    return enqueue(j, "train_model", f"{n} usable sessions ({seen} at last training)")


def requeue_stale(j: Journal) -> int:
    """A job still 'running' at worker start was interrupted; put it back."""
    cur = j.execute("UPDATE training_jobs SET status='queued' WHERE status='running'")
    j.commit()
    return cur.rowcount


def run_next(cfg, j: Journal) -> dict | None:
    from tradebot.pipeline.train import train_model

    row = j.conn.execute("SELECT id, kind FROM training_jobs WHERE status='queued' ORDER BY id LIMIT 1").fetchone()
    if row is None:
        return None
    jid, kind = row
    j.execute("UPDATE training_jobs SET status='running', started_at=? WHERE id=?", (now_epoch(), jid))
    j.commit()
    try:
        if kind != "train_model":
            raise ValueError(f"unknown job kind {kind!r}")
        res = train_model(cfg, j, jid)
        j.execute("UPDATE training_jobs SET status='done', finished_at=?, result=? WHERE id=?", (now_epoch(), json.dumps(res, default=str), jid))
        out = {"job": jid, "status": "done", **res}
    except Exception as e:
        log.warning("job %d failed: %s", jid, e)
        j.execute("UPDATE training_jobs SET status='failed', finished_at=?, error=? WHERE id=?", (now_epoch(), traceback.format_exc()[-2000:], jid))
        out = {"job": jid, "status": "failed", "error": str(e)}
    j.commit()
    return out


def run_all(cfg, j: Journal) -> list[dict]:
    requeue_stale(j)
    out = []
    while (r := run_next(cfg, j)) is not None:
        out.append(r)
    return out
