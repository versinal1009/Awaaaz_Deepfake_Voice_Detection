"""Run this on your laptop:  python check_setup.py
It checks everything the app needs and tells you what is missing."""
import json, os, shutil, sys

ok = True
def bad(msg):
    global ok; ok = False; print("  ✗", msg)

print("Checking setup…")
print("  Python", sys.version.split()[0])
if shutil.which("ffmpeg") is None:
    bad("ffmpeg not found on PATH — MP3/M4A uploads will fail. Install it (see README).")
else:
    print("  ✓ ffmpeg found")

try:
    import sklearn, librosa, reportlab, soundfile, joblib, fastapi, uvicorn  # noqa
    print(f"  ✓ libraries installed (scikit-learn {sklearn.__version__})")
except ImportError as e:
    bad(f"missing library: {e.name} — run: pip install -r requirements.txt"); sklearn = None

if not os.path.exists("models/model.pkl"):
    bad("models/model.pkl missing — train on Kaggle and copy it in")
else:
    print("  ✓ model.pkl present")

if not os.path.exists("results/metrics.json"):
    bad("results/metrics.json missing — copy it from the Kaggle zip")
else:
    m = json.load(open("results/metrics.json"))
    want = m.get("sklearn_version")
    if sklearn and want and want != sklearn.__version__:
        bad(f"scikit-learn version mismatch: Kaggle used {want}, you have {sklearn.__version__}.\n"
            f"     Fix: pip install scikit-learn=={want}")
    else:
        print("  ✓ scikit-learn version matches Kaggle")

if not os.path.exists(os.path.join("web", "index.html")):
    bad("web/index.html missing — the website files are not in place")
else:
    print("  ✓ website files present")

print("\nAll good — double-click start_awaaz.bat" if ok else "\nFix the ✗ items above, then run this again.")
