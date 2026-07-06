# Roadmap

The MVP is deliberately local, single-process and human-in-the-loop. Planned evolution, roughly in order of value:

## Done

1. ~~**Whisper transcription & subtitle generation**~~ — ✅ implemented: `transcribe` CLI command / `POST /videos/{id}/transcribe` run faster-whisper with word timestamps, transcripts persist in SQLite, speech coverage is a scoring component, and `--subtitles` burns word-level karaoke captions (ASS/libass) into renders.

## Near term

2. **AI-generated hooks and captions** — replace the fixed text templates with LLM-suggested hooks based on the segment's motion profile, transcript and music mood; user still approves.
3. **Multi-person dancer selection** — detect all people (`num_poses > 1`), let the user click the dancer to follow, keep identity across frames (simple IoU/embedding tracker).
4. **Better virality ranking from user feedback** — record which suggested segments the user accepts/rejects and fit the scoring weights to those choices (simple logistic regression first).

## Publishing

5. **YouTube Data API upload & scheduling** — implement `YouTubeUploader` (`app/services/upload.py`) with OAuth2, `videos.insert`, privacy control and scheduled publish times; the abstraction and metadata sidecars already exist.

## Scale & performance

6. **Cloud worker queue** — swap `app/workers/queue.py` for Celery/RQ + Redis (or SQS) so analysis/render jobs run on separate machines; job state already lives in the DB.
7. **GPU acceleration** — NVENC encoding (`h264_nvenc`), CUDA optical flow, GPU MediaPipe/ONNX pose models; batch pose inference.

## Learning loop

8. **Analytics feedback from YouTube** — pull retention curves, swipe-away rates and engagement per published Short via the YouTube Analytics API and feed them back into the segment scorer, closing the loop between what the model suggests and what actually performs.
