# FrameEdit backend

FastAPI + FFmpeg + OpenCV beat-aware editing API.

## Deploy free on Render

1. Open https://dashboard.render.com/blueprints
2. Choose **New Blueprint Instance** and connect the GitHub repository `vladiknokio3310-ai/FrameEdit1`.
3. Render reads the root `render.yaml`. The Blueprint automatically generates a private `FRAMEEDIT_API_KEY`; create the service without sharing any secret in chat.
4. Wait for the first Docker build to finish. Copy the service's public `https://....onrender.com` URL. In the service's **Environment** tab, reveal and copy the generated `FRAMEEDIT_API_KEY`.
5. On the FrameEdit website, paste that URL and key into the website, then check the server. Never publish the key in GitHub or send it in chat.

The free Render service sleeps after 15 minutes without traffic and can take about a minute to wake. It has only 512 MB RAM, so start with short source clips. Free services have ephemeral disk and may restart. This is a hobby/testing deployment, not guaranteed always-on hosting.

## Run locally

Requires Python 3.11+ and FFmpeg/FFprobe on PATH.

```bash
pip install -r requirements.txt
export FRAMEEDIT_API_KEY="choose-a-long-random-secret"
uvicorn app:app --host 0.0.0.0 --port 7860
```

## Endpoints

- `GET /health`
- `POST /edit`: multipart fields `video`, `audio`, `style` (`anime`, `dark`, `clean`); header `x-api-key`.

The renderer estimates audio transients and visual shot changes, creates chronological cuts near detected beats, applies a color grade, crops to vertical 9:16, adds the supplied soundtrack and renders MP4. Output is capped at 45 seconds and rendered at 720x1280 to reduce CPU/memory pressure.

This is an algorithmic MVP, not a generative AI model. It does not understand character identity/story, synthesize footage, guarantee professional beat sync, or provide complex speed ramps and transitions. Beat detection is approximate.
