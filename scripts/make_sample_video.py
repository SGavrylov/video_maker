"""Generate a synthetic 'dance' test video (moving humanoid figure + beat audio).

Useful for trying the pipeline without real footage::

    python scripts/make_sample_video.py --out data/sample_dance.mp4 --duration 60
"""

from __future__ import annotations

import argparse
import math
import subprocess
import tempfile
import wave
from pathlib import Path

import cv2
import numpy as np


def draw_dancer(frame: np.ndarray, cx: int, cy: int, t: float, scale: float = 1.0) -> None:
    """Draw a simple articulated stick figure that 'dances' over time."""
    color = (60, 200, 255)
    s = scale
    head_r = int(22 * s)
    torso = int(90 * s)
    limb = int(60 * s)
    swing = math.sin(t * 6.0)
    kick = math.sin(t * 6.0 + 1.3)

    head = (cx, cy - torso // 2 - head_r)
    hip = (cx, cy + torso // 2)
    cv2.circle(frame, head, head_r, color, -1)
    cv2.line(frame, (cx, cy - torso // 2), hip, color, int(10 * s))
    shoulder = (cx, cy - torso // 2 + int(10 * s))
    for side in (-1, 1):
        ang = 0.7 * side + 0.9 * swing * side
        hand = (
            int(shoulder[0] + limb * math.sin(ang) * side),
            int(shoulder[1] + limb * math.cos(ang)),
        )
        cv2.line(frame, shoulder, hand, color, int(8 * s))
        leg_ang = 0.35 * side + 0.5 * kick * side
        foot = (
            int(hip[0] + limb * math.sin(leg_ang) * side),
            int(hip[1] + limb * math.cos(leg_ang)),
        )
        cv2.line(frame, hip, foot, color, int(8 * s))


def make_video_frames(path: Path, duration: float, fps: float, w: int, h: int) -> None:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (w, h))
    n = int(duration * fps)
    for i in range(n):
        t = i / fps
        frame = np.full((h, w, 3), 30, dtype=np.uint8)
        # background gradient so the encoder has something to chew on
        frame[:, :, 0] = np.linspace(20, 60, w, dtype=np.uint8)[None, :]

        # dancer wanders left/right; "high energy" bursts every ~15 s
        energy = 1.0 + 0.8 * max(0.0, math.sin(t * 2 * math.pi / 15.0))
        cx = int(w / 2 + (w / 3) * math.sin(t * 0.5) * energy)
        cy = int(h * 0.55 + 30 * math.sin(t * 4.0) * energy)
        draw_dancer(frame, cx, cy, t * energy, scale=1.4)
        writer.write(frame)
    writer.release()


def make_beat_audio(path: Path, duration: float, bpm: float = 120.0, sr: int = 22050) -> None:
    n = int(duration * sr)
    t = np.arange(n) / sr
    audio = 0.02 * np.sin(2 * np.pi * 220 * t)  # quiet drone
    beat_period = 60.0 / bpm
    for beat_start in np.arange(0, duration, beat_period):
        idx = int(beat_start * sr)
        length = int(0.08 * sr)
        env = np.exp(-np.linspace(0, 8, length))
        tone = 0.6 * np.sin(2 * np.pi * 80 * np.arange(length) / sr) * env
        audio[idx : idx + length] += tone[: max(0, n - idx)]
    pcm = (np.clip(audio, -1, 1) * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sr)
        wav.writeframes(pcm.tobytes())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("data/sample_dance.mp4"))
    parser.add_argument("--duration", type=float, default=60.0)
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--no-audio", action="store_true")
    args = parser.parse_args()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        silent = Path(tmp) / "video.mp4"
        make_video_frames(silent, args.duration, args.fps, args.width, args.height)
        if args.no_audio:
            cmd = ["ffmpeg", "-y", "-v", "error", "-i", str(silent),
                   "-c:v", "libx264", "-crf", "23", str(args.out)]
        else:
            wav = Path(tmp) / "beat.wav"
            make_beat_audio(wav, args.duration)
            cmd = ["ffmpeg", "-y", "-v", "error", "-i", str(silent), "-i", str(wav),
                   "-c:v", "libx264", "-crf", "23", "-c:a", "aac", "-shortest",
                   str(args.out)]
        subprocess.run(cmd, check=True)
    print(f"Wrote {args.out} ({args.duration:.0f}s @ {args.fps:.0f}fps)")


if __name__ == "__main__":
    main()
