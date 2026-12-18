# AWAAZ: deepfake voice detector (CyberStrike 2026, PS 02)

Finds which seconds of a recording sound AI-generated, explains why, and says
"Inconclusive" instead of guessing when the evidence is weak.

> **Project status: early prototype.** The model is still being trained. So far it
> has learned only from an open dataset (ASVspoof 2019 LA), so results are
> estimates, not proof, and real-world audio (phone calls, WhatsApp voice notes,
> laptop mics) can be misjudged. Next steps: more open datasets, noisy and
> compressed audio in training, and a stronger audio model (wav2vec2 / WavLM).

## Run it (Windows)

**First time on a computer:** double-click `setup_awaaz.bat`
(needs internet, Python 3.12 and ffmpeg; it tells you if either is missing).

**Every time after:** double-click `start_awaaz.bat`.
Your browser opens http://localhost:8000. Keep the black window open while you use it.
If the page looks old, press Ctrl+F5.

Already have a working project folder with a `.venv`? Copy everything from this
folder into it (replace files when asked) and run `start_awaaz.bat`. No setup needed.

## What's inside

| Folder / file | What it is |
|---|---|
| `web/` | The website (index.html + fonts that work offline) |
| `api.py` | Backend: loads the model, analyses uploads, serves the website |
| `src/` | Feature extraction, timeline, acoustic tests, PDF report |
| `models/model.pkl` | Trained model (StandardScaler + SVM, 140 features) |
| `results/` | Real test results from Kaggle (`metrics.json`, confusion matrix) |
| `test_samples/` | Genuine, fully fake and spliced test clips + `labels.csv` |
| `demo_audio/` | The bank-call intro audio (original + phone-line version) |
| `notebooks/` | Kaggle training notebook |
| `app.py` | Backup Streamlit version: `streamlit run app.py` |
| `check_setup.py` | Checks Python, ffmpeg, libraries, model and website |

## Results (ASVspoof 2019 LA, open dataset)

| Test | Result |
|---|---|
| Level 1: whole clips (n = 800) | accuracy 0.995, AUC 0.999, EER 0.005 |
| Level 2: harder clips (n = 1000) | accuracy 0.983, AUC 0.997, EER 0.020 |
| Level 3: spliced clips | 9 of 10 edits found, average timing error 0.33 s; 2 false alarms on 10 genuine clips |

It is an estimate, not proof. Phone and laptop-mic audio differ from the training
data and can be misjudged. Uploaded audio is deleted after analysis.
