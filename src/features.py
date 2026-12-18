"""
features.py  —  SHARED between Kaggle training and the web app.

GOLDEN RULE: training and the app must use exactly this file.
If you change anything here, you must re-train the model.

What it does:
  1. load_audio()      -> any audio file becomes 16 kHz, mono, float numbers
  2. is_silent()       -> tells us if a 1-second window has no speech
  3. extract_features()-> turns 1 second of audio into 140 numbers
"""
import os
import subprocess

import numpy as np
import librosa

SR = 16000            # sample rate: 16,000 numbers per second of audio
WIN_SEC = 1.0         # each window is 1 second long
HOP_SEC = 0.5         # windows start every 0.5 seconds (they overlap)
N_MFCC = 20
SILENCE_RMS = 0.005   # windows quieter than this are called "silent"
N_FEATURES = 140
VIDEO_EXT = {".mp4", ".mov"}   # videos: only the audio track is analysed


def load_audio(path):
    """Load any supported file (wav/mp3/flac/ogg/m4a, or the audio of mp4/mov) as 16 kHz mono.
    librosa uses ffmpeg under the hood for mp3/m4a, so ffmpeg must be installed.
    NOTE: no silence trimming here — trimming would shift the timeline."""
    if os.path.splitext(path)[1].lower() in VIDEO_EXT:
        # video file -> extract its audio track as 16 kHz mono WAV with ffmpeg, then load that
        wav = path + ".audio.wav"
        r = subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", path, "-vn", "-ac", "1",
                            "-ar", str(SR), wav], capture_output=True, text=True)
        if r.returncode != 0 or not os.path.exists(wav):
            raise ValueError("this video has no readable audio track")
        try:
            y, _ = librosa.load(wav, sr=SR, mono=True)
        finally:
            os.remove(wav)
        return y.astype(np.float32)
    y, _ = librosa.load(path, sr=SR, mono=True)
    return y.astype(np.float32)


def is_silent(chunk):
    """True if the chunk is basically silence (no point asking the model)."""
    return float(np.sqrt(np.mean(chunk ** 2))) < SILENCE_RMS


def extract_features(chunk, sr=SR):
    """Turn one window of audio (1 s = 16,000 numbers) into 140 numbers.

    70 'frame-level' measurements are computed ~32 times across the second,
    then each is summarised by its mean and standard deviation -> 140.
    """
    # Pad very short chunks (e.g. last window of a clip) to a full second
    target = int(WIN_SEC * sr)
    if len(chunk) < target:
        chunk = np.pad(chunk, (0, target - len(chunk)))

    mfcc = librosa.feature.mfcc(y=chunk, sr=sr, n_mfcc=N_MFCC)        # 20 rows
    d1 = librosa.feature.delta(mfcc)                                     # 20 rows
    d2 = librosa.feature.delta(mfcc, order=2)                            # 20 rows
    centroid = librosa.feature.spectral_centroid(y=chunk, sr=sr)        # 1 row
    rolloff = librosa.feature.spectral_rolloff(y=chunk, sr=sr)          # 1 row
    contrast = librosa.feature.spectral_contrast(y=chunk, sr=sr)        # 7 rows
    zcr = librosa.feature.zero_crossing_rate(chunk)                     # 1 row

    frames = np.vstack([mfcc, d1, d2, centroid, rolloff, contrast, zcr])  # 70 x T
    feats = np.concatenate([frames.mean(axis=1), frames.std(axis=1)])     # 140
    return np.nan_to_num(feats).astype(np.float32)


def make_windows(y, sr=SR, win_sec=WIN_SEC, hop_sec=HOP_SEC):
    """Cut audio into overlapping windows. Returns list of (start_time, chunk)."""
    win, hop = int(win_sec * sr), int(hop_sec * sr)
    if len(y) <= win:
        return [(0.0, y)]
    out = []
    for start in range(0, len(y) - win + 1, hop):
        out.append((start / sr, y[start:start + win]))
    return out
