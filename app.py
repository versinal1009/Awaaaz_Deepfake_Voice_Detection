"""
app.py  —  the website.  Run with:   streamlit run app.py
"""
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
import soundfile as sf
import streamlit as st
import librosa
import librosa.display

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
from features import SR, load_audio                      # noqa: E402
from timeline import analyse_timeline, DEFAULT_THRESHOLDS  # noqa: E402
import acoustic_tests as at                               # noqa: E402
from report import build_pdf                              # noqa: E402

ROOT = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(ROOT, "models", "model.pkl")
METRICS_PATH = os.path.join(ROOT, "results", "metrics.json")

st.set_page_config(page_title="Root Probe — Deepfake Voice Detector", page_icon="🎙️", layout="centered")


# ------------------------------------------------------------------ loading (once)
@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


def load_metrics():
    if os.path.exists(METRICS_PATH):
        with open(METRICS_PATH) as f:
            return json.load(f)
    return {}


# ------------------------------------------------------------------ charts
def timeline_chart(res, th):
    fig, ax = plt.subplots(figsize=(8, 2.6))
    t = res["starts"] + 0.5                      # plot at window centre
    ax.plot(t, np.nan_to_num(res["raw"], nan=0), color="#bbbbbb", lw=1, label="raw")
    ax.plot(t, res["smoothed"], color="#d1495b", lw=2, marker="o", ms=3, label="smoothed")
    ax.axhline(th["flag"], ls="--", color="#d1495b", lw=0.8)
    ax.axhline(th["review"], ls=":", color="#888", lw=0.8)
    for a, b in res["segments"]:
        ax.axvspan(a, b, color="#d1495b", alpha=0.15)
    for i, s in enumerate(res["silent"]):
        if s:
            ax.axvspan(res["starts"][i] + 0.25, res["starts"][i] + 0.75, color="#eeeeee")
    ax.set_ylim(0, 1); ax.set_xlabel("time (s)"); ax.set_ylabel("fake probability")
    ax.legend(loc="upper right", fontsize=7); fig.tight_layout()
    return fig


def spectrogram_chart(y, segments):
    fig, ax = plt.subplots(figsize=(8, 2.6))
    D = librosa.amplitude_to_db(np.abs(librosa.stft(y, n_fft=1024)), ref=np.max)
    librosa.display.specshow(D, sr=SR, hop_length=256, x_axis="time", y_axis="hz", ax=ax, cmap="magma")
    for a, b in segments:
        ax.axvline(a, color="cyan", lw=1); ax.axvline(b, color="cyan", lw=1)
    fig.tight_layout()
    return fig


def fig_png(fig):
    buf = io.BytesIO(); fig.savefig(buf, format="png", dpi=130); plt.close(fig)
    return buf.getvalue()


def wav_bytes(y):
    buf = io.BytesIO(); sf.write(buf, y, SR, format="WAV", subtype="PCM_16")
    return buf.getvalue()


# ------------------------------------------------------------------ page
st.title("🎙️ Root Probe")
st.caption("Is this voice real? Where was it changed? Why do we think so?")
tab1, tab2 = st.tabs(["Analyse", "About this model"])
metrics = load_metrics()
TH = {**DEFAULT_THRESHOLDS, **metrics.get("thresholds", {})}

with tab1:
    if not os.path.exists(MODEL_PATH):
        st.error("No model found. Train it on Kaggle, download model.pkl and put it in the models/ folder.")
        st.stop()
    model = load_model()

    up = st.file_uploader("Upload an audio or video clip (2–30 s)", type=["wav", "mp3", "flac", "ogg", "m4a", "mp4", "mov"])
    if up is not None and st.button("Analyse", type="primary"):
        ext = os.path.splitext(up.name)[1].lower()
        if ext not in at.ALLOWED_EXT:
            st.error("Unsupported format. Please upload WAV, MP3, FLAC, OGG, M4A, MP4 or MOV."); st.stop()

        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=ext)
        try:
            tmp.write(up.getbuffer()); tmp.close()
            with st.spinner("Converting and analysing…"):
                try:
                    y = load_audio(tmp.name)
                except Exception as e:
                    st.error(f"Could not read this file. Is ffmpeg installed? ({e})"); st.stop()
                full_dur = len(y) / SR
                y = y[: int(at.MAX_SEC * SR)]
                # first pass of the timeline, then tests, then final verdict with quality info
                res = analyse_timeline(model, y, TH)
                tests, quality_ok, _ = at.run_all(up.name, tmp.name, y, res["segments"], full_dur)
                if full_dur < at.MIN_SEC:
                    quality_ok = False
                if not quality_ok:
                    res = analyse_timeline(model, y, TH, quality_ok=False)
        finally:
            os.unlink(tmp.name)            # privacy: uploaded audio deleted

        # ML classifier = test 9
        ml_status = "warn" if res["peak"] > TH["flag"] else "pass"
        tests.append({"name": "ML classifier", "status": ml_status,
                      "detail": f"Peak fake probability {res['peak']:.2f} (threshold {TH['flag']:.2f})"})
        cause = at.root_cause(res["verdict"], res["reason"], tests)
        st.session_state["last"] = dict(name=up.name, y=y, res=res, tests=tests, cause=cause)

    if "last" in st.session_state:
        L = st.session_state["last"]; res, y = L["res"], L["y"]
        colour = {"GENUINE": "green", "SUSPICIOUS": "red", "INCONCLUSIVE": "orange"}[res["verdict"]]
        icon = {"GENUINE": "✅", "SUSPICIOUS": "⚠️", "INCONCLUSIVE": "❔"}[res["verdict"]]
        conf_text = {"SUSPICIOUS": f"{res['confidence']:.0%} likely synthetic",
                     "GENUINE": f"{res['confidence']:.0%} confidence genuine",
                     "INCONCLUSIVE": f"peak fake probability {res['peak']:.0%}"}[res["verdict"]]
        st.markdown(f"## {icon} :{colour}[{res['verdict']}]  \n**{conf_text}**")
        st.markdown(f"**Most likely cause:** {L['cause']}")

        st.subheader("Timeline")
        tl_fig = timeline_chart(res, TH); st.pyplot(tl_fig); tl_png = fig_png(tl_fig)
        for a, b in res["segments"]:
            c1, c2 = st.columns([1, 3])
            c1.markdown(f"⚠️ **{a:.1f} s – {b:.1f} s**")
            c2.audio(wav_bytes(y[int(a * SR):int(b * SR)]), format="audio/wav")
        st.caption("Full clip:"); st.audio(wav_bytes(y), format="audio/wav")

        st.subheader("Tests run")
        for t in L["tests"]:
            mark = {"pass": "✅", "warn": "⚠️", "info": "ℹ️"}[t["status"]]
            st.markdown(f"{mark} **{t['name']}** — {t['detail']}")

        st.subheader("Spectrogram")
        sp_fig = spectrogram_chart(y, res["segments"]); st.pyplot(sp_fig); sp_png = fig_png(sp_fig)

        st.info("**Limitations:** an estimate, not proof. Timestamps ±0.5 s. "
                "New AI voices, very short edits, music or heavy noise may fool it.")
        pdf = build_pdf(L["name"], res, L["tests"], L["cause"], tl_png, sp_png)
        st.download_button("Download report (PDF)", pdf, file_name="deepfake_report.pdf", mime="application/pdf")

with tab2:
    st.subheader("About this model")
    if not metrics:
        st.warning("results/metrics.json not found — run the training notebook and copy it here.")
    else:
        st.markdown(f"**Trained on:** {metrics.get('dataset', '?')}  \n"
                    f"**Model:** {metrics.get('model', '?')}  \n"
                    f"**Training rows:** {metrics.get('n_train_chunks', '?')} one-second chunks")
        st.markdown("### How reliable is it?")
        rows = []
        for key, label in [("level1", "Known speakers (held-out split)"),
                           ("level2", "Unseen speakers (dev set)")]:
            m = metrics.get(key)
            if m:
                rows.append({"Test": label, "Accuracy": f"{m['accuracy']:.1%}", "AUC": f"{m['auc']:.3f}",
                             "EER": f"{m['eer']:.1%}", "Precision": f"{m['precision']:.1%}",
                             "Recall": f"{m['recall']:.1%}", "F1": f"{m['f1']:.3f}"})
        if rows:
            st.table(rows)
        l3 = metrics.get("level3")
        if l3:
            st.markdown(f"**Timeline on spliced clips:** found {l3['detected']} / {l3['n_spliced']}, "
                        f"average start/end error {l3['avg_error_s']:.2f} s  \n"
                        f"**False alarms on genuine clips:** {l3['false_alarms']} / {l3['n_genuine']}")
        cm_path = os.path.join(ROOT, "results", "confusion_matrix.png")
        if os.path.exists(cm_path):
            st.image(cm_path, caption="Confusion matrix — unseen speakers", width=380)
        st.caption(f"Thresholds: flag > {TH['flag']:.2f}, review > {TH['review']:.2f}. "
                   f"scikit-learn used in training: {metrics.get('sklearn_version', '?')}")
    st.markdown("### Known limitations\n"
                "- Training data is English speech only (ASVspoof 2019)\n"
                "- Edits shorter than ~0.5 s may be missed\n"
                "- Music or heavy background noise can cause false alerts\n"
                "- New AI voice generators (newer than 2019) may not be detected")
