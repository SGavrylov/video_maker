#!/usr/bin/env bash
# Example end-to-end workflow using the CLI (no UI needed).
set -euo pipefail
cd "$(dirname "$0")/.."

VIDEO="${1:-data/sample_dance.mp4}"

# 0. Create a synthetic test video if none was supplied and none exists.
if [[ ! -f "$VIDEO" ]]; then
  echo ">> No input video found, generating a synthetic sample..."
  python scripts/make_sample_video.py --out "$VIDEO" --duration 60
fi

echo ">> 1. Inspect"
python -m app.cli inspect "$VIDEO"

echo ">> 2. Analyze (suggest candidate segments)"
python -m app.cli analyze "$VIDEO"

echo ">> 3. Render the top 2 candidates with a text overlay and zoom"
python -m app.cli run "$VIDEO" --top 2 --text-template best_part --zoom

echo ">> Done. Outputs:"
ls -lh outputs/
