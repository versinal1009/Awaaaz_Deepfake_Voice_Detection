"""
api.py  —  the BACKEND for your own frontend.

Run with:   uvicorn api:app --port 8000
Then open:  http://localhost:8000        (your website, from the web/ folder)
            http://localhost:8000/docs   (a built-in test page for the API)

Endpoints your frontend calls:
  GET  /health      -> {"status": "ok"}             (is the backend running?)
  GET  /model-info  -> metrics for the "About this model" page
  POST /analyze     -> send an audio file, get the full result as JSON
"""
import base64
import io
import json
import os
import sys
import tempfile

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import librosa
import librosa.display
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "src"))
from features import SR, load_audio                      # noqa: E402
from timeline import analyse_timeline, DEFAULT_THRESHOLDS  # noqa: E402
import acoustic_tests as at                               # noqa: E402
from report import build_pdf                              # noqa: E402

MODEL_PATH = os.path.join(ROOT, "models", "model.pkl")
METRICS_PATH = os.path.join(ROOT, "results", "metrics.json")

# ---------------------------------------------------------------- load once at start
model = joblib.load(MODEL_PATH)
metrics = json.load(open(METRICS_PATH)) if os.path.exists(METRICS_PATH) else {}
TH = {**DEFAULT_THRESHOLDS, **metrics.get("thresholds", {})}

app = FastAPI(title="Root Probe API")

# CORS = lets a web page on another address (your frontend) call this backend.
# "*" allows any page; for the hackathon that's fine. Later, list your frontend's URL instead.
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


# ---------------------------------------------------------------- pictures
def _png_b64(fig):
    buf = io.BytesIO(); fig.savefig(buf, format="png", dpi=120); plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def timeline_png(res):
    fig, ax = plt.subplots(figsize=(8, 2.6))
    t = res["starts"] + 0.5
    ax.plot(t, res["smoothed"], color="#d1495b", lw=2, marker="o", ms=3)
    ax.axhline(TH["flag"], ls="--", color="#d1495b", lw=0.8)
    for a, b in res["segments"]:
        ax.axvspan(a, b, color="#d1495b", alpha=0.15)
    ax.set_ylim(0, 1); ax.set_xlabel("time (s)"); ax.set_ylabel("fake probability"); fig.tight_layout()
    return fig


def spectrogram_png(y, segments):
    fig, ax = plt.subplots(figsize=(8, 2.6))
    D = librosa.amplitude_to_db(np.abs(librosa.stft(y, n_fft=1024)), ref=np.max)
    librosa.display.specshow(D, sr=SR, hop_length=256, x_axis="time", y_axis="hz", ax=ax, cmap="magma")
    for a, b in segments:
        ax.axvline(a, color="cyan", lw=1); ax.axvline(b, color="cyan", lw=1)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------- endpoints
@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/model-info")
def model_info():
    return {**metrics, "thresholds": TH}


@app.post("/analyze")
async def analyze(file: UploadFile = File(...)):
    ext = os.path.splitext(file.filename or "")[1].lower()
    if ext not in at.ALLOWED_EXT:
        raise HTTPException(400, "Unsupported format. Please upload WAV, MP3, FLAC, OGG, M4A, MP4 or MOV.")

    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=ext)
    try:
        tmp.write(await file.read()); tmp.close()
        try:
            y = load_audio(tmp.name)
        except Exception as e:
            msg = str(e)
            raise HTTPException(400, "This video has no sound to check." if "no readable audio" in msg
                                else f"Could not read this file ({msg}). Is ffmpeg installed?")
        full_dur = len(y) / SR
        y = y[: int(at.MAX_SEC * SR)]
        res = analyse_timeline(model, y, TH)
        tests, quality_ok, _ = at.run_all(file.filename, tmp.name, y, res["segments"], full_dur)
        if full_dur < at.MIN_SEC:
            quality_ok = False
        if not quality_ok:
            res = analyse_timeline(model, y, TH, quality_ok=False)
    finally:
        os.unlink(tmp.name)            # privacy: uploaded audio deleted

    tests.append({"name": "ML classifier", "status": "warn" if res["peak"] > TH["flag"] else "pass",
                  "detail": f"Peak fake probability {res['peak']:.2f} (threshold {TH['flag']:.2f})"})
    ids = ["file", "quality", "highfreq", "texture", "pitch", "breath", "transition", "splice", "ml"]
    for t, i in zip(tests, ids):
        t["id"] = i
    cause = at.root_cause(res["verdict"], res["reason"], tests)

    # one plain-English sentence under the verdict
    segs = res["segments"]
    if res["verdict"] == "SUSPICIOUS" and res["reason"] == "full":
        reason = "Almost every second of the recording scores above the line."
    elif res["verdict"] == "SUSPICIOUS":
        span = ", ".join(f"{a:.1f} s to {b:.1f} s" for a, b in segs)
        reason = f"Most of the clip sounds natural, but {span} looks synthetic."
    elif res["verdict"] == "GENUINE":
        reason = "No stretch of the recording crossed the line."
    else:
        reason = res["reason"] + "."
    # number for the gauge: how synthetic the recording looks overall
    fake_p = res["confidence"] if res["verdict"] == "SUSPICIOUS" else res["peak"]

    def seg_peak(a, b):
        m = [float(s) for st, s, sil in zip(res["starts"], res["smoothed"], res["silent"])
             if not sil and a <= st + 0.5 <= b]
        return round(max(m), 3) if m else round(res["peak"], 3)


    tl_fig, sp_fig = timeline_png(res), spectrogram_png(y, res["segments"])
    tl_b64, sp_b64 = _png_b64(tl_fig), _png_b64(sp_fig)
    pdf = build_pdf(file.filename, res, tests, cause, base64.b64decode(tl_b64), base64.b64decode(sp_b64))

    return {
        "filename": file.filename,
        "duration_s": round(full_dur, 2),
        "verdict": res["verdict"],                    # GENUINE / SUSPICIOUS / INCONCLUSIVE
        "confidence": round(res["confidence"], 3),     # 0-1
        "peak_fake_probability": round(res["peak"], 3),
        "root_cause": cause,
        "reason": reason,
        "fake_probability": round(fake_p, 3),          # drives the gauge
        "file": {"name": file.filename, "original": tests[0]["detail"].split(" → ")[0],
                 "converted": "WAV, 16 kHz, mono", "duration": round(full_dur, 2)},
        "segments": [{"start": round(a, 1), "end": round(b, 1), "peak": seg_peak(a, b)} for a, b in res["segments"]],
        "timeline": [                                  # one point per 1 s window, every 0.5 s
            {"start": float(s), "end": float(s) + 1.0,
             "score": None if sil else round(float(sm), 3), "silent": bool(sil)}
            for s, sm, sil in zip(res["starts"], res["smoothed"], res["silent"])
        ],
        "thresholds": TH,
        "tests": tests,                                # [{name, status: pass|warn|info, detail}]
        "limitations": "Estimate, not proof. Timestamps ±0.5 s. New AI voices, very short edits, "
                       "music or heavy noise may fool it.",
        "timeline_png_base64": tl_b64,                 # ready-made chart images, if you want them
        "spectrogram_png_base64": sp_b64,
        "report_pdf_base64": base64.b64encode(pdf).decode(),
    }


# ---------------------------------------------------------------- the website itself
# Everything in the web/ folder is served at http://localhost:8000/ (index.html = homepage).
# This line must stay LAST so /analyze, /model-info and /health are matched first.
WEB_DIR = os.path.join(ROOT, "web")
if os.path.isdir(WEB_DIR):
    app.mount("/", StaticFiles(directory=WEB_DIR, html=True), name="web")
