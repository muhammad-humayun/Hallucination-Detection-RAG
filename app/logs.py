"""Save every question, answer, score and timing to a small SQLite database,
so the evaluation and the History page can read them later."""

import json
import sqlite3
from contextlib import closing
from datetime import datetime
from functools import lru_cache
from pathlib import Path

from app.config import LOG_DB, MODELS_DIR, settings

SCHEMA = """
CREATE TABLE IF NOT EXISTS interactions (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    asked_at    TEXT NOT NULL,
    mode        TEXT NOT NULL,      -- plain | self-checking | deep
    question    TEXT NOT NULL,
    answer      TEXT NOT NULL,
    label       TEXT,               -- Safe | Check | Risky | Abstained | NULL for plain
    risk        REAL,
    retries     INTEGER NOT NULL DEFAULT 0,
    gave_up     INTEGER NOT NULL DEFAULT 0,
    seconds     REAL NOT NULL,
    detail_json TEXT NOT NULL       -- method risks, timings, attempts
)
"""


# region Database
def connect(path: Path | None = None) -> sqlite3.Connection:
    path = path or LOG_DB
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.execute(SCHEMA)
    return conn


def revision(repo: str) -> str:
    """The downloaded snapshot of a Hugging Face model, or "unknown"."""
    ref = MODELS_DIR / "hub" / f"models--{repo.replace('/', '--')}" / "refs" / "main"
    try:
        return ref.read_text(encoding="utf-8").strip()
    except OSError:
        return "unknown"


@lru_cache(maxsize=1)
def model_details() -> dict:
    """Which models answered and checked, so every logged answer can be traced."""
    detectors = {name: {"model": repo, "revision": revision(repo)} for name, repo in (
        ("embedding", settings.embed_model), ("rerank", settings.rerank_model),
        ("nli", settings.nli_model), ("lettuce", settings.lettuce_model))}
    llm = settings.groq_model if settings.provider == "groq" else settings.llm_model
    return {"provider": settings.provider, "llm": llm, **detectors}


def log_interaction(result: dict, mode: str, path: Path | None = None) -> None:
    v = result.get("verification")
    detail = {
        "seconds": result.get("seconds", {}),
        "method_risks": v.method_risks if v else {},
        "method_seconds": v.method_seconds if v else {},
        "weights": v.weights if v else {},
        "thresholds": v.thresholds if v else {},
        "sentence_risks": [s.method_risks for s in v.sentences] if v else [],
        "models": model_details(),
        "steps": result.get("steps", []),
        "sources": [f"{p.source} p.{p.page}" for p in result.get("passages", [])],
    }
    with closing(connect(path)) as conn, conn:
        conn.execute(
            "INSERT INTO interactions (asked_at, mode, question, answer, label, risk, retries, gave_up,"
            " seconds, detail_json) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (datetime.now().isoformat(timespec="seconds"), mode, result["question"], result["answer"],
             v.label if v else None, v.risk if v else None,
             result.get("retries", 0), int(result.get("gave_up", False)),
             round(sum(result.get("seconds", {}).values()), 2), json.dumps(detail)),
        )


def read_logs(limit: int = 200, path: Path | None = None) -> list[dict]:
    with closing(connect(path)) as conn:
        rows = conn.execute("SELECT * FROM interactions ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
    return [dict(r) for r in rows]
# endregion
