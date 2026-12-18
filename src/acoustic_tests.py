"""
acoustic_tests.py  —  tests 1-8 from the plan. These do NOT decide the verdict
(the ML model does). They are evidence that EXPLAINS the verdict.

(Named acoustic_tests.py instead of tests.py so it isn't confused with unit tests.)

Every test returns:  {"name", "status": "pass" | "warn" | "info", "detail"}

The numeric limits below are starting points. Calibrate them on Day 2 morning:
run the app on your genuine test clips and make sure most tests say "pass".
"""
import json
import os
import subprocess

import numpy as np
import librosa

from features import SR

ALLOWED_EXT = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".mp4", ".mov"}
MIN_SEC, MAX_SEC = 2.0, 30.0

# ---- calibration constants (tune these on your genuine clips) ----
SNR_MIN_DB = 12          # below this, audio is "too noisy"
SPEECH_MIN_FRAC = 0.20   # below this fraction of active frames, "mostly silent"
HF_RATIO_MIN = 0.02      # energy 7-8 kHz vs 2-7 kHz; below = sharp HF cutoff
FLATNESS_STD_MIN = 0.02  # spectrum shape barely changes -> too smooth
JITTER_MIN = 0.004       # pitch period jitter; below = too stable
PITCH_STD_MIN_ST = 1.0   # pitch spread in semitones; below = monotone
FLUX_CV_MIN = 0.45       # transitions too even
SPLICE_JUMP_DB = 8       # background noise jump between neighbouring 0.5 s blocks


def _r(name, status, detail):
    return {"name": name, "status": status, "detail": detail}


# ---------------------------------------------------------------- 1. File check
def probe_file(path):
    """Read original format info with ffprobe (comes with ffmpeg)."""
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "quiet", "-print_format", "json", "-show_streams", "-show_format", path],
            capture_output=True, text=True, timeout=20)
        info = json.loads(out.stdout or "{}")
        st = next((s for s in info.get("streams", []) if s.get("codec_type") == "audio"), {})
        fmt = info.get("format", {})
        return {
            "codec": st.get("codec_name", "?"),
            "sample_rate": int(st.get("sample_rate", 0) or 0),
            "channels": int(st.get("channels", 0) or 0),
            "encoder": (fmt.get("tags", {}) or {}).get("encoder", ""),
        }
    except Exception:
        return {"codec": "?", "sample_rate": 0, "channels": 0, "encoder": ""}


def file_check(filename, original, duration):
    ext = os.path.splitext(filename)[1].lower()
    ch = {1: "mono", 2: "stereo"}.get(original["channels"], f"{original['channels']} ch")
    conv = (f"{ext[1:].upper()}, {original['sample_rate']/1000:.1f} kHz, {ch} "
            f"→ WAV 16 kHz mono, {duration:.1f} s")
    if duration < MIN_SEC:
        return _r("File check", "warn", f"{conv}. Too short (min {MIN_SEC:.0f} s)")
    if duration > MAX_SEC:
        return _r("File check", "warn", f"{conv}. Longer than {MAX_SEC:.0f} s — only the first {MAX_SEC:.0f} s analysed")
    enc = original.get("encoder", "")
    if enc and any(k in enc.lower() for k in ["lavf", "lavc"]):
        return _r("File check", "info", f"{conv}. Encoder tag '{enc}' (file was processed with ffmpeg — common, not proof)")
    return _r("File check", "pass", conv)


# ---------------------------------------------------------------- helpers
def _frame_rms_db(y, frame=512, hop=256):
    rms = librosa.feature.rms(y=y, frame_length=frame, hop_length=hop)[0]
    return 20 * np.log10(rms + 1e-10)


# ---------------------------------------------------------------- 2. Quality
def quality_check(y):
    db = _frame_rms_db(y)
    noise, speech = np.percentile(db, 10), np.percentile(db, 95)
    snr = speech - noise
    active = np.mean(db > noise + 10)
    if active < SPEECH_MIN_FRAC:
        return _r("Quality check", "warn", f"Mostly silent ({active:.0%} speech)"), False
    if snr < SNR_MIN_DB:
        return _r("Quality check", "warn", f"Too noisy (≈{snr:.0f} dB signal-to-noise)"), False
    return _r("Quality check", "pass", f"Clean enough (≈{snr:.0f} dB SNR, {active:.0%} speech)"), True


# ---------------------------------------------------------------- 3. High frequencies
def _hf_ratio(y):
    S = np.abs(librosa.stft(y, n_fft=1024)) ** 2
    f = librosa.fft_frequencies(sr=SR, n_fft=1024)
    hi = S[f >= 7000].sum()
    mid = S[(f >= 2000) & (f < 7000)].sum() + 1e-10
    return hi / mid


def hf_check(y, segments):
    r = _hf_ratio(y)
    seg_note = ""
    if segments:
        a, b = segments[0]
        inside = y[int(a * SR):int(b * SR)]
        outside = np.concatenate([y[:int(a * SR)], y[int(b * SR):]])
        if len(inside) > SR // 2 and len(outside) > SR // 2:
            ri, ro = _hf_ratio(inside), _hf_ratio(outside)
            if ri < 0.5 * ro:
                return _r("High-frequency", "warn",
                          f"Energy above 7 kHz drops inside {a:.1f}–{b:.1f} s ({ri:.3f} vs {ro:.3f} elsewhere)")
            seg_note = f" (flagged segment similar to rest)"
    if r < HF_RATIO_MIN:
        return _r("High-frequency", "warn", f"Very little energy above 7 kHz (ratio {r:.3f}) — sharp cutoff")
    return _r("High-frequency", "pass", f"Normal high-frequency energy (ratio {r:.3f}){seg_note}")


# ---------------------------------------------------------------- 4. Spectral texture
def texture_check(y):
    flat = librosa.feature.spectral_flatness(y=y)[0]
    db = _frame_rms_db(y, 2048, 512)[: len(flat)]
    voiced = flat[db > np.percentile(db, 50)]
    s = float(np.std(voiced)) if len(voiced) > 5 else 0.0
    if s < FLATNESS_STD_MIN:
        return _r("Spectral texture", "warn", f"Spectrum shape very uniform (flatness spread {s:.3f})")
    return _r("Spectral texture", "pass", f"Natural spectral variation (flatness spread {s:.3f})")


# ---------------------------------------------------------------- 5. Pitch
def pitch_check(y):
    f0 = librosa.yin(y, fmin=70, fmax=400, sr=SR, frame_length=1024, hop_length=256)
    db = _frame_rms_db(y, 1024, 256)[: len(f0)]
    voiced = f0[db > np.percentile(db, 60)]
    voiced = voiced[(voiced > 75) & (voiced < 395)]
    if len(voiced) < 20:
        return _r("Pitch naturalness", "info", "Not enough voiced speech to measure pitch")
    periods = 1.0 / voiced
    jitter = float(np.mean(np.abs(np.diff(periods))) / np.mean(periods))
    st = 12 * np.log2(voiced / np.median(voiced))
    spread = float(np.std(st))
    if jitter < JITTER_MIN and spread < PITCH_STD_MIN_ST:
        return _r("Pitch naturalness", "warn",
                  f"Pitch unusually stable (jitter {jitter:.4f}, spread {spread:.1f} semitones)")
    return _r("Pitch naturalness", "pass",
              f"Natural pitch variation (jitter {jitter:.4f}, spread {spread:.1f} semitones)")


# ---------------------------------------------------------------- 6. Breathing & pauses
def pause_check(y):
    db = _frame_rms_db(y, 512, 256)
    quiet = db < (np.percentile(db, 95) - 30)
    hop_s = 256 / SR
    pauses, i = [], 0
    while i < len(quiet):
        if quiet[i]:
            j = i
            while j + 1 < len(quiet) and quiet[j + 1]:
                j += 1
            if (j - i + 1) * hop_s >= 0.15:
                pauses.append(i * hop_s)
            i = j + 1
        else:
            i += 1
    # ignore pauses at the very start/end
    dur = len(y) / SR
    inner = [p for p in pauses if 0.3 < p < dur - 0.3]
    if dur >= 5 and not inner:
        return _r("Breathing & pauses", "warn", "No pauses or breaths in a long stretch of speech")
    if len(inner) >= 3:
        gaps = np.diff(inner)
        cv = float(np.std(gaps) / (np.mean(gaps) + 1e-9))
        if cv < 0.15:
            return _r("Breathing & pauses", "warn", f"Pauses evenly spaced (variation {cv:.2f}) — machine-like rhythm")
    return _r("Breathing & pauses", "pass", f"{len(inner)} natural pause(s) found")


# ---------------------------------------------------------------- 7. Transitions
def transition_check(y):
    flux = librosa.onset.onset_strength(y=y, sr=SR)
    cv = float(np.std(flux) / (np.mean(flux) + 1e-9))
    if cv < FLUX_CV_MIN:
        return _r("Transition check", "warn", f"Sound changes unusually smooth (variation {cv:.2f})")
    return _r("Transition check", "pass", f"Natural, uneven transitions (variation {cv:.2f})")


# ---------------------------------------------------------------- 8. Splice
def splice_check(y):
    block = SR // 2
    floors = []
    for s in range(0, len(y) - block + 1, block):
        db = _frame_rms_db(y[s:s + block])
        floors.append(np.percentile(db, 10))
    if len(floors) < 3:
        return _r("Splice check", "info", "Clip too short for splice check"), []
    floors = np.array(floors)
    jumps = np.abs(np.diff(floors))
    hits = [round((i + 1) * 0.5, 1) for i in np.where(jumps > SPLICE_JUMP_DB)[0]]
    if hits:
        t = ", ".join(f"{h:.1f} s" for h in hits[:4])
        return _r("Splice check", "warn", f"Background noise jumps at {t}"), hits
    return _r("Splice check", "pass", "Background noise consistent throughout"), []


# ---------------------------------------------------------------- run all
def run_all(filename, path, y, segments, full_duration=None):
    """Run tests 1-8. Returns (list_of_results, quality_ok, splice_times)."""
    dur = full_duration or len(y) / SR
    results = [file_check(filename, probe_file(path), dur)]
    q, quality_ok = quality_check(y)
    results.append(q)
    results.append(hf_check(y, segments))
    results.append(texture_check(y))
    results.append(pitch_check(y))
    results.append(pause_check(y))
    results.append(transition_check(y))
    sp, hits = splice_check(y)
    results.append(sp)
    return results, quality_ok, hits


def root_cause(verdict, reason, tests):
    """Section 9 of the plan. Always 'most likely', never proof."""
    warn = {t["name"] for t in tests if t["status"] == "warn"}
    if verdict == "GENUINE":
        return "Genuine — low scores, tests mostly pass"
    if verdict == "INCONCLUSIVE":
        return "Undetermined — " + reason
    if reason == "partial":
        extra = " (splice check agrees)" if "Splice check" in warn else ""
        return "Partial edit / splice" + extra
    # whole clip flagged
    if {"Breathing & pauses", "Pitch naturalness"} & warn or "High-frequency" in warn:
        return "Fully AI-generated (text-to-speech)"
    return "Voice cloning / conversion (natural rhythm, but voice texture is off)"
