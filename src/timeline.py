"""
timeline.py  —  score every 1-second window, find suspicious segments, decide the verdict.
"""
import numpy as np
from scipy.signal import medfilt

from features import make_windows, is_silent, extract_features, HOP_SEC  # notebook-skip

# Default thresholds. These get replaced by the tuned values saved in
# results/metrics.json after training (see load_thresholds in app.py).
DEFAULT_THRESHOLDS = {"flag": 0.65, "review": 0.50, "full_fraction": 0.70}


def score_windows(model, y):
    """Run the model on every window. Silent windows get score None."""
    windows = make_windows(y)
    starts, feats, silent = [], [], []
    for start, chunk in windows:
        starts.append(start)
        s = is_silent(chunk)
        silent.append(s)
        feats.append(None if s else extract_features(chunk))

    raw = np.full(len(windows), np.nan)
    idx = [i for i, f in enumerate(feats) if f is not None]
    if idx:
        X = np.vstack([feats[i] for i in idx])
        raw[idx] = model.predict_proba(X)[:, 1]   # column 1 = probability of "fake"
    return np.array(starts), raw, np.array(silent)


def smooth(raw, kernel=3):
    """Median smoothing: removes a single lone spike, keeps real runs of high scores.
    Silent windows are treated as 0 (not suspicious) for smoothing only."""
    filled = np.nan_to_num(raw, nan=0.0)
    if len(filled) < kernel:
        return filled
    pad = kernel // 2                       # repeat edge values so the first/last
    padded = np.pad(filled, pad, mode="edge")  # windows aren't pulled down to 0
    return medfilt(padded, kernel_size=kernel)[pad:-pad]


def find_segments(starts, smoothed, silent, threshold, win_sec=1.0):
    """Group neighbouring windows above threshold into (start_s, end_s) segments.
    A segment runs from the centre of its first window - 0.25 s to the centre
    of its last window + 0.25 s (error is about ±0.5 s)."""
    flagged = (smoothed > threshold) & (~silent)
    segs, i = [], 0
    while i < len(flagged):
        if flagged[i]:
            j = i
            while j + 1 < len(flagged) and flagged[j + 1]:
                j += 1
            c1 = starts[i] + win_sec / 2
            c2 = starts[j] + win_sec / 2
            segs.append((round(float(max(0.0, c1 - HOP_SEC / 2)), 2), round(float(c2 + HOP_SEC / 2), 2)))
            i = j + 1
        else:
            i += 1
    return segs


def decide_verdict(smoothed, silent, segments, th=None, quality_ok=True):
    """The flowchart from section 7 of the plan."""
    th = th or DEFAULT_THRESHOLDS
    scored = smoothed[~silent]
    if not quality_ok:
        return "INCONCLUSIVE", "Audio quality too poor (noise/silence) for a reliable result"
    if len(scored) < 2:
        return "INCONCLUSIVE", "Not enough speech to analyse"
    if np.mean(scored > th["flag"]) > th["full_fraction"]:
        return "SUSPICIOUS", "full"
    if segments:
        return "SUSPICIOUS", "partial"
    if np.any(scored > th["review"]):
        return "INCONCLUSIVE", "Some windows are borderline - manual review advised"
    return "GENUINE", "All windows score low"


def analyse_timeline(model, y, th=None, quality_ok=True):
    """Full timeline pipeline. Returns a dict the app and the evaluation both use."""
    th = th or DEFAULT_THRESHOLDS
    starts, raw, silent = score_windows(model, y)
    sm = smooth(raw)
    segs = find_segments(starts, sm, silent, th["flag"])
    verdict, reason = decide_verdict(sm, silent, segs, th, quality_ok)
    scored = sm[~silent]
    peak = float(scored.max()) if len(scored) else 0.0
    # "How sure are we" number shown on screen
    if verdict == "SUSPICIOUS":
        confidence = float(np.mean(scored[scored > th["flag"]])) if np.any(scored > th["flag"]) else peak
    elif verdict == "GENUINE":
        confidence = float(1 - peak)
    else:
        confidence = float(peak)
    return {
        "starts": starts, "raw": raw, "smoothed": sm, "silent": silent,
        "segments": segs, "verdict": verdict, "reason": reason,
        "peak": peak, "confidence": confidence,
        "mean_score": float(scored.mean()) if len(scored) else 0.0,
    }
