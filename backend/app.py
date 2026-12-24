import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
from starlette.background import BackgroundTask

app = FastAPI(title="FrameEdit Render API", version="0.1.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=False, allow_methods=["*"], allow_headers=["*"], expose_headers=["X-FrameEdit-Stats"], max_age=600)
MAX_BYTES = 100 * 1024 * 1024
AUDIO_MAX = 30 * 1024 * 1024


def check_key(value):
    expected = os.getenv("FRAMEEDIT_API_KEY", "").strip()
    supplied = (value or "").strip()
    if expected and supplied != expected:
        raise HTTPException(401, "Invalid API key")


def run(cmd):
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if p.returncode:
        raise RuntimeError(p.stderr[-2500:] or "Media processing failed")


def probe_duration(path):
    # First use container/stream metadata.
    p = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration:stream=duration:stream=avg_frame_rate:stream=nb_frames:stream=tags",
         "-of", "json", str(path)],
        capture_output=True, text=True, check=True
    )
    import json
    import re
    try:
        data = json.loads(p.stdout or "{}")
    except json.JSONDecodeError:
        data = {}
    values = []
    raw = (data.get("format") or {}).get("duration")
    if raw not in (None, "", "N/A"):
        try:
            values.append(float(raw))
        except (TypeError, ValueError):
            pass
    for stream in data.get("streams") or []:
        raw = stream.get("duration")
        if raw not in (None, "", "N/A"):
            try:
                values.append(float(raw))
            except (TypeError, ValueError):
                pass
        tags = stream.get("tags") or {}
        for tag_value in tags.values():
            match = re.search(r"(?:^|\s)(\d{2}:\d{2}:\d{2}(?:\.\d+)?)", str(tag_value))
            if match:
                h, m, s = match.group(1).split(":")
                values.append(int(h) * 3600 + int(m) * 60 + float(s))
        frames = stream.get("nb_frames")
        rate = stream.get("avg_frame_rate")
        try:
            if frames not in (None, "", "N/A") and rate and rate != "0/0":
                numerator, denominator = map(float, rate.split("/"))
                if numerator > 0 and denominator > 0:
                    values.append(float(frames) * denominator / numerator)
        except (TypeError, ValueError, ZeroDivisionError):
            pass
    values = [v for v in values if np.isfinite(v) and v > 0]
    if values:
        return max(0.1, max(values))
    # Fallback: fully decode the media and read FFmpeg's final timestamp.
    decoded = subprocess.run(
        ["ffmpeg", "-hide_banner", "-i", str(path), "-map", "0:v:0?", "-map", "0:a:0?",
         "-f", "null", "-"],
        capture_output=True, text=True
    )
    output = (decoded.stderr or "") + "\n" + (decoded.stdout or "")
    stamps = re.findall(r"time=(\d{2}):(\d{2}):(\d{2}(?:\.\d+)?)", output)
    if stamps:
        h, m, s = stamps[-1]
        duration = int(h) * 3600 + int(m) * 60 + float(s)
        if duration > 0:
            return duration
    raise ValueError(f"Could not determine media duration for {Path(path).name}; FFmpeg could not decode a usable timestamp")


def audio_beats(path, duration):
    # Decode mono PCM; positive short-term energy changes approximate transients.
    p = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-t", "45", "-ac", "1", "-ar", "11025",
         "-f", "f32le", "pipe:1"], capture_output=True, check=True
    )
    signal = np.frombuffer(p.stdout, dtype=np.float32)
    if signal.size < 11025:
        return np.arange(0.5, duration, 0.6).tolist()
    hop = 256
    usable = signal[: signal.size // hop * hop].reshape(-1, hop)
    rms = np.sqrt(np.mean(usable * usable, axis=1) + 1e-10)
    flux = np.maximum(0, np.diff(rms, prepend=rms[0]))
    window = max(3, int(0.12 * 11025 / hop))
    smooth = np.convolve(flux, np.ones(window) / window, mode="same")
    threshold = float(np.mean(smooth) + 0.55 * np.std(smooth))
    peaks = []
    min_gap = int(0.22 * 11025 / hop)
    last = -min_gap
    for i in range(2, len(smooth) - 2):
        if smooth[i] >= threshold and smooth[i] >= smooth[i-1] and smooth[i] > smooth[i+1] and i-last >= min_gap:
            t = i * hop / 11025
            if t < duration:
                peaks.append(t)
                last = i
    return peaks or np.arange(0.5, duration, 0.6).tolist()


def visual_cuts(path, duration):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return []
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    stride = max(1, int(fps * 0.25))
    prev = None
    cuts = []
    frame_no = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if frame_no / fps >= min(duration, 45.0):
            break
        if frame_no % stride == 0:
            small = cv2.resize(frame, (64, 36))
            hist = cv2.calcHist([small], [0, 1, 2], None, [8, 8, 8], [0, 256, 0, 256, 0, 256])
            hist = cv2.normalize(hist, hist).flatten()
            if prev is not None and cv2.compareHist(prev, hist, cv2.HISTCMP_BHATTACHARYYA) > 0.42:
                t = frame_no / fps
                if 0.25 < t < duration - 0.25:
                    cuts.append(t)
            prev = hist
        frame_no += 1
    cap.release()
    return cuts


def make_timeline(video_duration, audio_duration, beats, cuts):
    total = min(video_duration, audio_duration, 45.0)
    # Prefer beat transients; keep cuts readable and avoid extremely short flashes.
    candidates = [t for t in beats if 0.35 < t < total - 0.2]
    boundaries = [0.0]
    cursor = 0.0
    while cursor < total - 0.25:
        target = cursor + 0.72
        if target >= total:
            break
        nearby = [t for t in candidates if cursor + 0.42 <= t <= min(cursor + 1.15, total - 0.15)]
        if nearby:
            target = min(nearby, key=lambda t: abs(t - target))
        else:
            shot_near = [t for t in cuts if cursor + 0.5 <= t <= min(cursor + 1.0, total - 0.15)]
            if shot_near:
                target = min(shot_near, key=lambda t: abs(t - target))
        if target <= cursor + 0.25:
            target = cursor + 0.72
        boundaries.append(min(target, total))
        cursor = boundaries[-1]
    if boundaries[-1] < total:
        boundaries.append(total)
    return [(boundaries[i], boundaries[i+1]) for i in range(len(boundaries)-1) if boundaries[i+1]-boundaries[i] > 0.18]


def render(video, audio, output, style):
    vd, ad = probe_duration(video), probe_duration(audio)
    beats = audio_beats(audio, ad)
    cuts = visual_cuts(video, vd)
    timeline = make_timeline(vd, ad, beats, cuts)
    if not timeline:
        raise RuntimeError("Could not create an edit timeline")

    grades = {
        "anime": "eq=contrast=1.16:saturation=1.28:brightness=0.015,unsharp=5:5:0.65:3:3:0",
        "dark": "eq=contrast=1.22:saturation=1.12:brightness=-0.025,unsharp=5:5:0.5",
        "clean": "eq=contrast=1.06:saturation=1.08,unsharp=5:5:0.35"
    }

    # Render one segment at a time. A large FFmpeg split graph can exhaust
    # Render's 512 MB free-instance memory on longer edits.
    work = output.parent
    segment_paths = []
    for i, (start, end) in enumerate(timeline):
        segment = work / f"segment_{i:04d}.mp4"
        segment_paths.append(segment)
        duration = end - start
        run([
            "ffmpeg", "-y", "-ss", f"{start:.3f}", "-i", str(video),
            "-t", f"{duration:.3f}", "-an",
            "-vf", f"scale=720:1280:force_original_aspect_ratio=increase,"
                   f"crop=720:1280,fps=30,{grades.get(style, grades['anime'])}",
            "-c:v", "libx264", "-preset", "ultrafast", "-crf", "25",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            str(segment)
        ])

    concat_file = work / "segments.txt"
    with concat_file.open("w", encoding="utf-8") as f:
        for segment in segment_paths:
            safe_path = str(segment).replace("'", "'\\''")
            f.write(f"file '{safe_path}'\n")

    total_duration = sum(b - a for a, b in timeline)
    run([
        "ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(concat_file),
        "-i", str(audio), "-map", "0:v:0", "-map", "1:a:0",
        "-t", f"{total_duration:.3f}", "-c:v", "copy",
        "-c:a", "aac", "-b:a", "160k", "-movflags", "+faststart",
        str(output)
    ])
    return {"duration": round(total_duration, 2), "cuts": len(timeline)-1,
            "audio_beats_detected": len(beats), "visual_changes_detected": len(cuts)}


@app.get("/")
def root():
    return {"name": "FrameEdit Render API", "docs": "/docs"}


@app.get("/health")
def health():
    return {"status": "online", "renderer": "ffmpeg-beat-cut-mvp", "edit_endpoint": "/edit", "api_key_configured": bool(os.getenv("FRAMEEDIT_API_KEY", "").strip())}


@app.post("/edit")
async def edit(video: UploadFile = File(...), audio: UploadFile = File(...),
               style: str = Form(default="anime"), api_key: str = Form(default=""),
               x_api_key: str = Header(default="")):
    # Accept the key in multipart form to avoid browser CORS preflight on mobile.
    check_key(api_key or x_api_key)
    if style not in {"anime", "dark", "clean"}:
        raise HTTPException(400, "Unknown style")
    work = Path(tempfile.mkdtemp(prefix="frameedit-"))
    try:
        vp, ap, op = work/"input_video", work/"input_audio", work/"frameedit.mp4"
        for upload, path, limit in ((video, vp, MAX_BYTES), (audio, ap, AUDIO_MAX)):
            size = 0
            with path.open("wb") as f:
                while chunk := await upload.read(1024 * 1024):
                    size += len(chunk)
                    if size > limit:
                        raise HTTPException(413, "Uploaded file is too large")
                    f.write(chunk)
        try:
            stats = render(vp, ap, op, style)
        except (RuntimeError, ValueError, subprocess.SubprocessError) as exc:
            raise HTTPException(422, f"Render failed: {str(exc)[:1800]}")
        return FileResponse(op, media_type="video/mp4", filename="frameedit-anime-edit.mp4",
                            background=BackgroundTask(shutil.rmtree, work, ignore_errors=True),
                            headers={"X-FrameEdit-Stats": str(stats)})
    except Exception:
        shutil.rmtree(work, ignore_errors=True)
        raise
