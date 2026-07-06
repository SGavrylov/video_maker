"""SQLite persistence layer.

Uses the stdlib ``sqlite3`` module with a small helper API.  The schema is
applied idempotently from ``schema.sql`` on first connection.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from app.settings import get_settings
from app.utils.logging import get_logger

log = get_logger(__name__)

_SCHEMA_PATH = Path(__file__).with_name("schema.sql")
_lock = threading.Lock()
_initialized_paths: set[str] = set()


def _db_path() -> Path:
    return get_settings().paths.db_path


@contextmanager
def connect(db_path: str | Path | None = None) -> Iterator[sqlite3.Connection]:
    """Yield a connection with row access by name; applies schema on first use."""
    path = Path(db_path) if db_path is not None else _db_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, timeout=30.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        key = str(path.resolve())
        with _lock:
            if key not in _initialized_paths:
                conn.executescript(_SCHEMA_PATH.read_text(encoding="utf-8"))
                _migrate(conn)
                conn.commit()
                _initialized_paths.add(key)
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def _migrate(conn: sqlite3.Connection) -> None:
    """Add columns that CREATE TABLE IF NOT EXISTS cannot add to existing DBs."""
    for table, column, decl in (
        ("segments", "speech_score", "REAL"),
        ("segments", "key_moment", "REAL"),
        ("segments", "keyframe_path", "TEXT"),
        ("segments", "edited_frame_path", "TEXT"),
        ("segments", "preview_error", "TEXT"),
        ("renders", "subtitles_json", "TEXT"),
    ):
        cols = {row[1] for row in conn.execute(f"PRAGMA table_info({table})")}
        if column not in cols:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {decl}")
            log.info("schema migrated", table=table, added=column)


# ---------------------------------------------------------------------------
# videos
# ---------------------------------------------------------------------------

def upsert_video(
    path: str,
    filename: str,
    duration: float,
    fps: float,
    width: int,
    height: int,
    frame_count: int,
    has_audio: bool,
    thumbnails_dir: str | None,
) -> int:
    with connect() as conn:
        conn.execute(
            """
            INSERT INTO videos (path, filename, duration, fps, width, height,
                                frame_count, has_audio, thumbnails_dir, status)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'inspected')
            ON CONFLICT(path) DO UPDATE SET
                filename=excluded.filename, duration=excluded.duration,
                fps=excluded.fps, width=excluded.width, height=excluded.height,
                frame_count=excluded.frame_count, has_audio=excluded.has_audio,
                thumbnails_dir=excluded.thumbnails_dir
            """,
            (path, filename, duration, fps, width, height,
             frame_count, int(has_audio), thumbnails_dir),
        )
        row = conn.execute("SELECT id FROM videos WHERE path = ?", (path,)).fetchone()
        return int(row["id"])


def get_video(video_id: int) -> dict[str, Any] | None:
    with connect() as conn:
        row = conn.execute("SELECT * FROM videos WHERE id = ?", (video_id,)).fetchone()
        return dict(row) if row else None


def get_video_by_path(path: str) -> dict[str, Any] | None:
    with connect() as conn:
        row = conn.execute("SELECT * FROM videos WHERE path = ?", (path,)).fetchone()
        return dict(row) if row else None


def list_videos() -> list[dict[str, Any]]:
    with connect() as conn:
        rows = conn.execute("SELECT * FROM videos ORDER BY created_at DESC").fetchall()
        return [dict(r) for r in rows]


def set_video_status(video_id: int, status: str, error: str | None = None) -> None:
    with connect() as conn:
        if status == "analyzed":
            conn.execute(
                "UPDATE videos SET status=?, error=?, analyzed_at=datetime('now') WHERE id=?",
                (status, error, video_id),
            )
        else:
            conn.execute(
                "UPDATE videos SET status=?, error=? WHERE id=?", (status, error, video_id)
            )


# ---------------------------------------------------------------------------
# segments
# ---------------------------------------------------------------------------

def replace_segments(video_id: int, segments: list[dict[str, Any]]) -> list[int]:
    """Replace all candidate segments for a video; returns new segment ids."""
    ids: list[int] = []
    with connect() as conn:
        conn.execute("DELETE FROM segments WHERE video_id = ?", (video_id,))
        for seg in segments:
            cur = conn.execute(
                """
                INSERT INTO segments (video_id, start_time, end_time, duration,
                    total_score, motion_score, audio_energy_score,
                    dancer_visibility_score, framing_score, visual_quality_score,
                    starts_on_beat, speech_score, key_moment, reason)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    video_id, seg["start_time"], seg["end_time"], seg["duration"],
                    seg["total_score"], seg["motion_score"], seg.get("audio_energy_score"),
                    seg["dancer_visibility_score"], seg["framing_score"],
                    seg["visual_quality_score"], int(seg.get("starts_on_beat", False)),
                    seg.get("speech_score"), seg.get("key_moment"), seg["reason"],
                ),
            )
            ids.append(int(cur.lastrowid))
    return ids


def list_segments(video_id: int) -> list[dict[str, Any]]:
    with connect() as conn:
        rows = conn.execute(
            "SELECT * FROM segments WHERE video_id = ? ORDER BY total_score DESC",
            (video_id,),
        ).fetchall()
        return [dict(r) for r in rows]


def get_segment(segment_id: int) -> dict[str, Any] | None:
    with connect() as conn:
        row = conn.execute("SELECT * FROM segments WHERE id = ?", (segment_id,)).fetchone()
        return dict(row) if row else None


def update_segment_preview(segment_id: int, **fields: Any) -> None:
    """Update keyframe/edited-preview bookkeeping on one segment."""
    allowed = {"keyframe_path", "edited_frame_path", "preview_error"}
    updates = {k: v for k, v in fields.items() if k in allowed}
    if not updates:
        return
    sets = ", ".join(f"{k} = ?" for k in updates)
    with connect() as conn:
        conn.execute(
            f"UPDATE segments SET {sets} WHERE id = ?",
            [*updates.values(), segment_id],
        )


# ---------------------------------------------------------------------------
# renders
# ---------------------------------------------------------------------------

def create_render(
    video_id: int,
    segment_id: int,
    crop_mode: str,
    overlay: dict[str, Any] | None,
    zoom: dict[str, Any] | None,
    subtitles: dict[str, Any] | None = None,
    output_width: int | None = None,
    output_height: int | None = None,
) -> int:
    with connect() as conn:
        cur = conn.execute(
            """
            INSERT INTO renders (video_id, segment_id, crop_mode, overlay_json, zoom_json,
                                 subtitles_json, output_width, output_height)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                video_id, segment_id, crop_mode,
                json.dumps(overlay) if overlay else None,
                json.dumps(zoom) if zoom else None,
                json.dumps(subtitles) if subtitles else None,
                output_width, output_height,
            ),
        )
        return int(cur.lastrowid)


def update_render(render_id: int, **fields: Any) -> None:
    allowed = {"status", "progress", "output_path", "render_seconds", "error"}
    updates = {k: v for k, v in fields.items() if k in allowed}
    if not updates:
        return
    sets = ", ".join(f"{k} = ?" for k in updates)
    values: list[Any] = list(updates.values())
    if fields.get("status") in ("done", "failed"):
        sets += ", finished_at = datetime('now')"
    values.append(render_id)
    with connect() as conn:
        conn.execute(f"UPDATE renders SET {sets} WHERE id = ?", values)


def get_render(render_id: int) -> dict[str, Any] | None:
    with connect() as conn:
        row = conn.execute("SELECT * FROM renders WHERE id = ?", (render_id,)).fetchone()
        return _render_row(row) if row else None


def list_renders(video_id: int | None = None) -> list[dict[str, Any]]:
    with connect() as conn:
        if video_id is None:
            rows = conn.execute("SELECT * FROM renders ORDER BY created_at DESC").fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM renders WHERE video_id = ? ORDER BY created_at DESC",
                (video_id,),
            ).fetchall()
        return [_render_row(r) for r in rows]


def _render_row(row: sqlite3.Row) -> dict[str, Any]:
    data = dict(row)
    data["overlay"] = json.loads(data.pop("overlay_json")) if data.get("overlay_json") else None
    data["zoom"] = json.loads(data.pop("zoom_json")) if data.get("zoom_json") else None
    data["subtitles"] = (
        json.loads(data.pop("subtitles_json")) if data.get("subtitles_json") else None
    )
    data.pop("subtitles_json", None)
    return data


# ---------------------------------------------------------------------------
# transcripts
# ---------------------------------------------------------------------------

def save_transcript(
    video_id: int,
    language: str | None,
    model: str | None,
    segments: list[dict[str, Any]],
) -> None:
    with connect() as conn:
        conn.execute(
            """
            INSERT INTO transcripts (video_id, language, model, segments_json)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(video_id) DO UPDATE SET
                language=excluded.language, model=excluded.model,
                segments_json=excluded.segments_json,
                created_at=datetime('now')
            """,
            (video_id, language, model, json.dumps(segments)),
        )


def get_transcript(video_id: int) -> dict[str, Any] | None:
    with connect() as conn:
        row = conn.execute(
            "SELECT * FROM transcripts WHERE video_id = ?", (video_id,)
        ).fetchone()
    if row is None:
        return None
    data = dict(row)
    data["segments"] = json.loads(data.pop("segments_json"))
    return data
