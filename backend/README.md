# FrameEdit backend (beat-cut MVP)

FastAPI + FFmpeg backend for a real first-pass music edit. It detects audio transients and visual shot changes, builds a beat-aware cut list, renders an MP4, and attaches the supplied soundtrack.

## Run locally
Requires Python 3.11+, FFmpeg and FFprobe on PATH.

```bash
pip install -r requirements.txt
export FRAMEEDIT_API_KEY="choose-a-long-random-secret"
uvicorn app:app --host 0.0.0.0 --port 7860
```

- `GET /health`
- `POST /edit`: multipart fields `video` and `audio`; optional `style` (`anime`, `clean`, `dark`).
- Header `x-api-key` must match `FRAMEEDIT_API_KEY` when configured.

The renderer estimates beat onsets from audio energy and visual shot changes from frame histograms. It creates chronological hard cuts near detected beats, applies a restrained grade, crops to vertical 9:16, and muxes the soundtrack. This is an algorithmic MVP, **not** a generative AI model: it does not understand character identity/story, synthesize footage, or guarantee professional speed ramps/transitions. Beat detection is approximate. Large videos need a machine with enough CPU, RAM and disk. Set upload limits at the hosting layer too.

Deploy the Dockerfile to a container host that permits FFmpeg. Free hosting may sleep, impose CPU/time limits, or have no GPU; this renderer does not require a GPU. Do not expose a public endpoint without setting a strong API key and HTTPS.
