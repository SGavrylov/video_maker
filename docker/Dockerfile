FROM python:3.11-slim

# FFmpeg for cutting/encoding, fonts for drawtext overlays,
# libgl/libglib for OpenCV, curl for healthchecks.
RUN apt-get update && apt-get install -y --no-install-recommends \
        ffmpeg \
        fonts-dejavu-core \
        libgl1 \
        libgles2 \
        libegl1 \
        libglib2.0-0 \
        curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /srv/app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app
COPY config ./config
COPY scripts ./scripts

RUN mkdir -p data outputs

EXPOSE 8000 8501

# Default: API. The UI service overrides the command (see docker-compose.yml).
CMD ["uvicorn", "app.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
