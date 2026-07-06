# dance_shorts_pipeline

Turn one long dance video into several vertical **YouTube Shorts candidates** — locally, with a human in the loop.

The system does **not** replace an editor. It analyzes the footage, *suggests* strong candidate segments with transparent scores and reasons, and only renders the segments **you approve** into 9:16 MP4s with dancer-tracking crop, optional text overlay and an optional smooth zoom at the best movement moment.

```
long video ──▶ analyze ──▶ 5–10 scored candidates ──▶ you pick ──▶ track dancer
          ──▶ crop 9:16 ──▶ text overlay ──▶ zoom ──▶ 1080x1920 H.264/AAC MP4s
```

## Features

- **Stage 1 – Inspection**: duration, fps, resolution, frame count, audio availability, thumbnails every N seconds → SQLite.
- **Stage 2 – Candidate generation**: audio beats + RMS energy (librosa), motion intensity (dense optical flow), dancer visibility & framing (MediaPipe Pose), speech coverage (Whisper transcript), dark/blur penalties. Windows of 15/20/30/45 s, overlap suppression, 0–100 scores with a human-readable *reason* per segment.
- **Transcription (optional)**: faster-whisper with word-level timestamps; transcripts are stored once per video in SQLite, feed the speech scoring signal and power burned-in **word-by-word karaoke captions** (ASS/libass) in renders. Everything degrades gracefully when `faster-whisper` isn't installed or the video is silent.
- **AI-edited segment previews (optional)**: each candidate stores its *key moment* (strongest-motion second); one frame is extracted there and sent to a Qwen Image Edit Hugging Face Space (`Gavss/Qwen-Image-Edit-2509-LoRAs-Fast`) with the prompt *"Change the hair to pink."* — the edited image shows up next to the segment in the UI. Needs `gradio_client` + network; failures just leave the segment without a preview.
- **Stage 3 – Smart crop**: pose-based dancer centre (shoulders/hips/face), EMA smoothing + per-frame speed limit, hold-last-position fallback on detection loss, crop always inside frame. Modes: `full_body` (default), `upper_body`, `close_up`.
- **Stage 4 – Text overlay**: top/center/bottom, font size, opacity, fade in/out, timing window, background box; 4 built-in templates (manual selection, no LLM).
- **Stage 5 – Zoom**: one smooth 0.8 s, 1.0→1.15x cosine-eased zoom event at the strongest movement moment, following the dancer centre.
- **Stage 6 – Rendering**: OpenCV computes the crop track and pipes frames to FFmpeg, which burns the overlay, muxes original audio and encodes H.264/AAC `1080x1920` MP4 (`+faststart`), Shorts-ready. Output name: `originalname_segment_001_start_00m42s.mp4` plus a metadata row in SQLite.
- **Stage 7 – UI**: FastAPI backend + Streamlit frontend (upload → segments → render settings → render queue). CLI covers the same flow headlessly.
- **No auto-publishing**: a clean `VideoUploader` abstraction exists (`app/services/upload.py`); the YouTube implementation is deliberately a stub for later.

## Requirements

- Python **3.11+**
- **FFmpeg** (`ffmpeg` + `ffprobe` on PATH)
- Linux extras for OpenCV/MediaPipe: `libgl1 libgles2 libegl1 libglib2.0-0` and a font (`fonts-dejavu-core`)
- First pose run downloads the MediaPipe `pose_landmarker_lite.task` model (~5.5 MB) to `data/models/`

## Install

```bash
sudo apt-get install -y ffmpeg fonts-dejavu-core libgl1 libgles2 libegl1 libglib2.0-0
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Or with Docker:

```bash
docker compose up --build
# API  -> http://localhost:8000  (docs at /docs)
# UI   -> http://localhost:8501
```

## Quick start (CLI)

```bash
# no footage handy? generate a synthetic test video:
python scripts/make_sample_video.py --out data/sample_dance.mp4 --duration 60

python -m app.cli inspect data/sample_dance.mp4     # stage 1
python -m app.cli analyze data/sample_dance.mp4     # stage 2 → prints candidates
python -m app.cli segments data/sample_dance.mp4    # list stored candidates
python -m app.cli transcribe data/sample_dance.mp4  # Whisper transcript (word timestamps)
python -m app.cli previews  data/sample_dance.mp4   # keyframes + AI-edited previews
python -m app.cli render  data/sample_dance.mp4 --segment-id 3 \
    --crop-mode full_body --text-template best_part --zoom --subtitles
python -m app.cli run data/sample_dance.mp4 --top 3 # whole flow, render top 3
```

Or run everything at once: `./scripts/example_workflow.sh [my_video.mp4]`

Text templates: `wait_for_the_move`, `best_part`, `favorite_move`, `watch_until_end` (or `--text "your own"`).

> Note: MediaPipe won't detect the synthetic stick figure as a person — that sample exercises the graceful *no-dancer fallback* (centred crop). Use real footage to see dancer tracking.

## Quick start (UI)

```bash
python -m app.cli api                          # terminal 1: FastAPI on :8000
streamlit run app/ui/streamlit_app.py          # terminal 2: UI on :8501
```

Pages: **1** Upload/Select Video (inspect + start analysis) → **2** Suggested Segments (scores, reasons, thumbnails, selection) → **3** Render Settings (crop mode, text, zoom, resolution) → **4** Render Queue (status, progress, inline preview).

## Scoring (transparent by design)

Each candidate window gets five 0–100 components, combined as:

```
score = motion·0.35 + audio_energy·0.20 + dancer_visibility·0.25
      + framing·0.10 + visual_quality·0.10 (+ speech·0.10)
```

(Weights are renormalised over the available components, so they need not sum to 1.)

- **motion** — mean optical-flow magnitude vs the whole video's 10th–90th percentile range
- **audio_energy** — mean RMS vs the same robust range; *missing audio removes this weight and renormalises the rest*
- **speech** — mean fraction of the window covered by transcribed speech (only when a Whisper transcript exists; missing transcript removes the weight)
- **dancer_visibility** — % of sampled frames with a detected pose
- **framing** — how well the dancer's bbox area sits in the configured "good" range
- **visual_quality** — brightness in a good exposure band + Laplacian sharpness (dark/blurry penalised)

Candidate starts are snapped to the nearest audio beat (±1 s), heavy overlaps suppressed (temporal IoU ≤ 0.30), and each stored segment carries its components plus a reason like:

> *"High movement intensity, strong audio energy, dancer visible in 92% of sampled frames, and the segment begins near a beat."*

All weights and thresholds live in **`config/default.yaml`** (override the file via `DSP_CONFIG=...`, or individual values via env: `DSP_ANALYSIS__SAMPLE_FPS=2`).

## Project structure

```
app/
  api/main.py            FastAPI backend
  cli.py                 inspect / analyze / segments / render / run / api
  models/                schema.sql, SQLite layer, pydantic schemas
  services/
    inspector.py         stage 1: probe + thumbnails
    audio_analysis.py    stage 2: RMS energy + beats (librosa)
    transcription.py     Whisper transcript (faster-whisper, optional) + speech signal
    subtitles.py         word-level karaoke captions (ASS builder)
    frame_edit.py        keyframe extraction + Qwen Image Edit previews (optional)
    visual_analysis.py   stage 2: optical flow, brightness, sharpness, pose timeline
    scoring.py           stage 2: pure scoring formula + NMS + reason text
    segmenter.py         stage 2: sliding windows → stored candidates
    pose.py              MediaPipe Pose wrapper (Tasks + legacy APIs, optional)
    crop.py              stage 3+5: crop geometry, smoothing, fallbacks, zoom easing
    overlay.py           stage 4: FFmpeg drawtext builder
    renderer.py          stage 6: tracking pass + OpenCV→FFmpeg encode
    upload.py            future-YouTube abstraction (local export only in MVP)
  workers/queue.py       single-thread job queue backed by SQLite state
  ui/streamlit_app.py    stage 7: 4-page Streamlit frontend
config/default.yaml      every tunable threshold
tests/                   scoring, crop math, filenames, overlay (pytest)
scripts/                 sample video generator + example workflow
docker/Dockerfile, docker-compose.yml
data/ (inputs, DB, thumbnails, models)   outputs/ (rendered MP4s)
```

## Transcription & word-level captions

```bash
pip install faster-whisper                          # optional dependency
python -m app.cli transcribe data/my_dance.mp4      # word timestamps -> SQLite
python -m app.cli render data/my_dance.mp4 --segment-id 3 --subtitles
```

`analyze` also transcribes automatically when faster-whisper is installed and the video has audio (`transcription.enabled_in_analysis`). `--subtitles` burns karaoke-style captions: each caption shows up to `subtitles.max_words_per_caption` words and every word lights up (`subtitles.highlight_color`) exactly when it is spoken, positioned above the Shorts UI. Model size, language, device and caption styling live in `config/default.yaml`; the Whisper model downloads to `data/models/` on first use. Via the API: `POST /videos/{id}/transcribe`, `GET /videos/{id}/transcript`, and `"subtitles": {"enabled": true}` in the render request.

## AI-edited segment previews

```bash
pip install gradio_client                        # optional dependency
python -m app.cli previews data/my_dance.mp4     # after analyze
```

For every candidate segment the pipeline extracts one frame at the segment's **key moment** (`segments.key_moment`, the strongest-motion second, computed during analysis) and sends it to the configured Hugging Face Space (`frame_edit.space`, default `Gavss/Qwen-Image-Edit-2509-LoRAs-Fast`) with `frame_edit.prompt` (default *"Change the hair to pink."*). Results land in `data/previews/video_<id>/` and in `segments.keyframe_path` / `segments.edited_frame_path`; the Streamlit segments page shows the edited image next to each candidate (with a *Generate AI previews* button, and it's queued automatically after analysis when `frame_edit.enabled_in_analysis` is true). Via the API: `POST /videos/{id}/previews`, `GET /segments/{id}/preview?kind=edited|keyframe`. When a segment has an edited keyframe, rendering also splices it into the Short as a ~0.1 s flash at the key moment — the edited image passes through the same dancer-tracking crop/zoom as the surrounding frames, so the geometry matches seamlessly (`frame_edit.insert_flash` / `frame_edit.flash_duration_seconds`; set `insert_flash: false` to keep renders untouched). If the Space needs auth, export `HF_TOKEN=hf_...` in the shell that runs the CLI or the API (`python -m app.cli api` / uvicorn) — with Docker, set it in the host shell or a `.env` file and compose passes it to the `api` service. Endpoint/parameter names and extra Space arguments are configurable under `frame_edit` in `config/default.yaml`.

## Robustness notes

- **No audio** → audio component skipped, weights renormalised, everything still works.
- **No transcript / no faster-whisper / silent segment** → speech component and captions are skipped; nothing fails.
- **No gradio_client / no network / Space error** → AI previews are skipped per segment (`segments.preview_error` keeps the reason); raw keyframes are still extracted locally.
- **No visible person** → warning + centred static crop; short detection gaps reuse the last reliable position, long gaps ease back to frame centre.
- **Memory** — video is streamed frame-by-frame in both analysis and render; nothing is fully loaded.
- **Sampling** — analysis rate (`analysis.sample_fps`), pose stride and render pose stride are configurable for speed/quality trade-offs.

## Tests

```bash
python -m pytest tests/ -q     # 107 tests: scoring, crop/zoom math, filenames, overlays, transcripts, subtitles, previews
```

## Roadmap

See [ROADMAP.md](ROADMAP.md) — AI hooks/captions, multi-dancer selection, virality ranking from feedback, YouTube Data API upload & scheduling, cloud worker queue, GPU acceleration, retention-analytics feedback loop. (Whisper transcription & word-level subtitles: done.)
