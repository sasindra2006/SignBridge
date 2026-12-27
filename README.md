# SignBridge

SignBridge is a Windows-friendly Indian Sign Language (ISL) alphabet recognition application. It
uses a laptop webcam, MediaPipe hand landmarks, and a pretrained SignSpeak classifier to recognize
static alphabet signs in real time.

## How it works

```text
Webcam
  -> MediaPipe Hand Landmarker (up to two hands, 21 landmarks per hand)
  -> SignSpeak adapter (left/right slots, 126 float32 features)
  -> pretrained SignSpeak classifier (letter and confidence)
  -> prediction stabilizer
  -> displayed stabilized letter, raw prediction, and confidence
```

Frames are mirrored for the preview. The adapter wrist-centers each hand, scales it by the
wrist-to-middle-fingertip distance, and zero-fills an absent hand slot. The live window also shows
the number of detected hands and an estimated FPS.

## Capabilities

- Real-time webcam capture and MediaPipe Tasks hand tracking in VIDEO mode.
- Static ISL alphabet classification for the model's A-Z classes.
- A five-frame prediction window with a 0.25 minimum confidence and two-vote threshold.
- Live raw and stabilized prediction, raw classifier confidence, hand count, and FPS.
- CPU inference; a dedicated GPU or CUDA is not required.

## Limitations

- This recognizes **static alphabet signs only**. Continuous sign sequences, sentence translation,
  and speech output are not implemented.
- Recognition of Z remains a known limitation.
- Each hand is normalized independently, so the 126-feature input does not preserve absolute
  inter-hand distance or placement.
- Confidence values are not calibrated and may vary with signer, lighting, camera, pose, and
  background.

## Project structure

```text
signbridge/
|-- .gitignore
|-- README.md
|-- THIRD_PARTY_NOTICES.md
|-- requirements.txt
|-- app/
|   |-- __init__.py
|   |-- config.py
|   `-- main.py                     # webcam preview utility; not the recognizer
|-- data/
|   `-- README.md                   # local dataset contents are not distributed
|-- docs/
|   |-- pretrained_isl_model_research.md
|   `-- signspeak_compatibility_audit.md
|-- models/
|   |-- README.md
|   |-- hand_landmarker.task
|   `-- signspeak_model.joblib
|-- src/
|   |-- __init__.py
|   |-- diagnose_input_variants.py
|   |-- hand_tracking.py
|   |-- live_inference.py
|   |-- prediction_stabilizer.py
|   `-- signspeak_adapter.py
`-- tests/
    |-- test_prediction_stabilizer.py
    `-- test_signspeak_smoke.py
```

The RealSign dataset under `data/realsign/`, if present locally, is excluded from the repository
and is not needed to run live inference.

## Requirements and installation

- Windows 10 or 11
- Python 3.11 (the current release environment was verified with Python 3.11.9)
- A webcam

From the repository root, create and activate a virtual environment in Windows PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install the pinned dependencies:

```powershell
python -m pip install -r requirements.txt
```

The package versions are pinned in `requirements.txt`; the Python interpreter version is selected
separately with `py -3.11`.

## Model artifacts

Both files must be present in `models/`:

- `hand_landmarker.task` — MediaPipe hand detection and landmark model.
- `signspeak_model.joblib` — pretrained A-Z classifier.

See [models/README.md](models/README.md) for the artifact roles and
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for provenance, hashes, attribution, and
redistribution conditions. The SignSpeak file uses Python's joblib/pickle serialization; only use
the trusted project artifact.

## Run

From the repository root, with the virtual environment activated:

```powershell
python -m src.live_inference
```

Press **Q** in the OpenCV window to quit.

## Tests

Run the complete test suite without webcam access:

```powershell
python -m unittest discover -s tests -v
```

The tests cover prediction stabilization and a model smoke check that loads the artifact, checks its
126-feature input, and predicts an alphabet class from adapter-generated features. This smoke check
is not an accuracy benchmark.
