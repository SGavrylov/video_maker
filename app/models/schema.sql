-- dance_shorts_pipeline SQLite schema (idempotent migration).

CREATE TABLE IF NOT EXISTS videos (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    path            TEXT NOT NULL UNIQUE,
    filename        TEXT NOT NULL,
    duration        REAL NOT NULL,
    fps             REAL NOT NULL,
    width           INTEGER NOT NULL,
    height          INTEGER NOT NULL,
    frame_count     INTEGER NOT NULL,
    has_audio       INTEGER NOT NULL DEFAULT 0,
    thumbnails_dir  TEXT,
    status          TEXT NOT NULL DEFAULT 'inspected',  -- inspected|analyzing|analyzed|failed
    error           TEXT,
    created_at      TEXT NOT NULL DEFAULT (datetime('now')),
    analyzed_at     TEXT
);

CREATE TABLE IF NOT EXISTS segments (
    id                      INTEGER PRIMARY KEY AUTOINCREMENT,
    video_id                INTEGER NOT NULL REFERENCES videos(id) ON DELETE CASCADE,
    start_time              REAL NOT NULL,
    end_time                REAL NOT NULL,
    duration                REAL NOT NULL,
    total_score             REAL NOT NULL,
    motion_score            REAL NOT NULL,
    audio_energy_score      REAL,               -- NULL when the video has no audio
    dancer_visibility_score REAL NOT NULL,
    framing_score           REAL NOT NULL,
    visual_quality_score    REAL NOT NULL,
    starts_on_beat          INTEGER NOT NULL DEFAULT 0,
    speech_score            REAL,               -- NULL when no transcript exists
    key_moment              REAL,               -- strongest-motion second inside the segment
    keyframe_path           TEXT,               -- extracted frame at key_moment
    edited_frame_path       TEXT,               -- AI-edited preview of the keyframe
    preview_error           TEXT,               -- last preview-generation error, if any
    reason                  TEXT NOT NULL,
    created_at              TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE INDEX IF NOT EXISTS idx_segments_video ON segments(video_id, total_score DESC);

CREATE TABLE IF NOT EXISTS renders (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    video_id        INTEGER NOT NULL REFERENCES videos(id) ON DELETE CASCADE,
    segment_id      INTEGER NOT NULL REFERENCES segments(id) ON DELETE CASCADE,
    crop_mode       TEXT NOT NULL,
    overlay_json    TEXT,               -- serialized overlay settings, NULL = no overlay
    zoom_json       TEXT,               -- serialized zoom settings, NULL = zoom disabled
    subtitles_json  TEXT,               -- serialized subtitle settings, NULL = no captions
    output_width    INTEGER,            -- NULL = use configured default (1080)
    output_height   INTEGER,            -- NULL = use configured default (1920)
    output_path     TEXT,
    status          TEXT NOT NULL DEFAULT 'queued',  -- queued|running|done|failed
    progress        REAL NOT NULL DEFAULT 0.0,       -- 0..1
    render_seconds  REAL,
    error           TEXT,
    created_at      TEXT NOT NULL DEFAULT (datetime('now')),
    finished_at     TEXT
);

CREATE INDEX IF NOT EXISTS idx_renders_video ON renders(video_id, created_at DESC);

CREATE TABLE IF NOT EXISTS transcripts (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    video_id        INTEGER NOT NULL UNIQUE REFERENCES videos(id) ON DELETE CASCADE,
    language        TEXT,
    model           TEXT,               -- whisper model size used
    segments_json   TEXT NOT NULL,      -- [{text,start,end,words:[{text,start,end}]}]
    created_at      TEXT NOT NULL DEFAULT (datetime('now'))
);
