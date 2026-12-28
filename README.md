# SignBridge

SignBridge is a real-time **Indian Sign Language (ISL) static alphabet recognition** application.
It captures frames from a laptop webcam, detects hand landmarks, and uses a pretrained SignSpeak
classifier to predict letters A-Z.

The project is a static fingerspelling prototype: it recognizes isolated alphabet hand poses, not
continuous signing or complete ISL communication.

## Features

- Live webcam input and mirrored preview through OpenCV.
- MediaPipe Hand Landmarker detects up to two hands, with 21 three-dimensional landmarks per hand.
- Landmark adapter builds the SignSpeak classifier's 126-feature input.
- Pretrained SignSpeak classifier returns one of 26 alphabet classes and a confidence score.
- Five-frame prediction stabilization reduces short-lived prediction changes.
- Live display of stabilized and raw predictions, raw confidence, detected-hand count, and FPS.
- CPU inference; a dedicated GPU or CUDA setup is not required.

## Technology stack

| Component | Technology | Version |
|---|---|---:|
| Language/runtime | Python | 3.11 (verified with Python 3.11.9) |
| Webcam and image processing | `opencv-contrib-python` (`cv2`) | 5.1.0.95 (OpenCV reports 5.1.0) |
| Hand tracking | MediaPipe Tasks | 1.4.0 |
| Landmark feature arrays | NumPy | 2.4.6 |
| Alphabet classifier | scikit-learn | 1.6.1 |
| Model artifact loading | joblib | 1.4.2 |

The package versions shown above are pinned in `requirements.txt`. Python itself is selected
separately; the listed 3.11.9 patch release is the verified environment. Install the complete
pinned dependency set from `requirements.txt`.

## Recognition workflow

1. OpenCV captures frames from webcam device index `0` and mirrors each frame for display.
2. MediaPipe Hand Landmarker processes the frame in VIDEO mode. The tracker extracts up to 21
   `(x, y, z)` points for each detected hand.
3. The adapter wrist-centers each hand and scales its coordinates by the wrist-to-middle-fingertip
   distance. It arranges features into left- and right-hand slots, zero-filling an absent hand, to
   produce one `float32` row with 126 features. When no hand is detected, classification is skipped
   and the stabilizer is reset.
4. The pretrained SignSpeak classifier applies `predict_proba` and returns the raw letter and
   confidence.
5. The prediction stabilizer uses a five-frame window, a minimum confidence of `0.25`, and at
   least two qualifying votes before updating the stable letter.
6. OpenCV displays the stable letter (or a stabilizing message), raw letter, raw confidence,
   detected-hand count, and estimated FPS.

```mermaid
flowchart TD
    A([Start]) --> B[Load pretrained SignSpeak classifier]
    B --> C[Open webcam with OpenCV]
    C --> D[Initialize MediaPipe Hand Landmarker]
    D --> E[Initialize prediction stabilizer]
    E --> F[Capture and mirror frame]
    F --> G[Detect up to two hands and extract 21 x y z landmarks per hand]
    G --> H{Any hand detected?}
    H -- No --> I[Reset stabilizer]
    H -- Yes --> J[Wrist-center, scale, slot and zero-pad landmarks]
    J --> K[Build 1 x 126 float32 feature row]
    K --> L[SignSpeak predicts letter and confidence]
    L --> M[Stabilize prediction]
    I --> N[Display frame, predictions, hand count and FPS]
    M --> N
    N --> O{Q pressed?}
    O -- No --> F
    O -- Yes --> P[Close tracker, release camera and close windows]
    B -. initialization or runtime error .-> P
    C -. initialization or runtime error .-> P
    D -. initialization or runtime error .-> P
```

## Project structure

```text
SignBridge/
|-- .gitignore
|-- README.md
|-- THIRD_PARTY_NOTICES.md
|-- requirements.txt
|-- app/
|   |-- __init__.py
|   |-- config.py
|   `-- main.py                     # Standalone webcam preview utility
|-- data/
|   `-- README.md                   # RealSign dataset is not included
|-- docs/
|   |-- pretrained_isl_model_research.md
|   `-- signspeak_compatibility_audit.md
|-- models/
|   |-- README.md
|   |-- hand_landmarker.task
|   `-- signspeak_model.joblib
|-- src/
|   |-- __init__.py
|   |-- diagnose_input_variants.py  # Diagnostic inference utility
|   |-- hand_tracking.py
|   |-- live_inference.py           # Main recognizer entry point
|   |-- prediction_stabilizer.py
|   `-- signspeak_adapter.py
`-- tests/
    |-- test_prediction_stabilizer.py
    `-- test_signspeak_smoke.py
```

The RealSign dataset may exist locally under `data/realsign/`, but it is excluded from the
repository and is not required for live inference. The application uses the checked-in model
artifacts.

## Prerequisites

- Windows 10 or 11.
- Python 3.11. The release environment was verified with Python 3.11.9.
- A working webcam.

## Installation

Open Windows PowerShell in the repository root and create a virtual environment:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install the pinned dependencies:

```powershell
python -m pip install -r requirements.txt
```

## Run the application

With the virtual environment activated and the current directory set to the repository root:

```powershell
python -m src.live_inference
```

The application opens the live recognition window. Press **Q** in that window to quit.

## Run the automated tests

The tests do not require webcam access. Run them from the repository root with the virtual
environment activated:

```powershell
python -m unittest discover -s tests -v
```

The suite covers prediction stabilization and a model smoke test. The smoke test loads the bundled
classifier, checks its 126-feature input, and verifies that adapter-generated input produces an
alphabet label. It is not an accuracy benchmark.

## Troubleshooting

- **Webcam initialization fails:** The application opens camera index `0`. Check Windows camera
  permission and close other applications that may be using the camera.
- **A model file cannot be loaded:** Confirm that both required files are present in `models/` and
  keep their filenames unchanged.
- **A dependency import fails:** Confirm the `.venv` environment is activated, then rerun
  `python -m pip install -r requirements.txt`.

## Model artifacts and attribution

Both artifacts are required at their existing paths:

| Artifact | Purpose | Source and attribution |
|---|---|---|
| `models/hand_landmarker.task` | MediaPipe hand detection and landmark extraction. | Google MediaPipe; sourced from the [official Hand Landmarker model file](https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task). The model card identifies the artifact under Apache 2.0 terms. |
| `models/signspeak_model.joblib` | Pretrained 26-class A-Z ISL alphabet classifier. | SignSpeak AI Contributors; sourced from [SignSpeak-AI v1.0.0](https://github.com/arpita1505/SignSpeak-AI/tree/v1.0.0). |

See [models/README.md](models/README.md) for artifact usage and
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for source links, checksums, attribution, and
redistribution conditions. **The SignSpeak repository declares MIT at the repository level, but
the individual model weights do not have a separately verified license.** Maintainer confirmation
is recommended before redistributing those weights. The MediaPipe artifact's Apache 2.0 notices and
conditions are also documented there.

The SignSpeak artifact uses joblib/pickle serialization. Only load the trusted artifact distributed
with this project; do not load model files from untrusted sources.

## Current limitations

- Recognition is limited to static alphabet signs. Continuous sign sequences and sentence
  translation are not implemented.
- Z recognition remains a known limitation and is deferred.
- Speech output and word construction are not implemented.
- The smoke test verifies loading, input shape, and a valid alphabet output; it does not measure
  recognition accuracy or signer-independent performance.
- Per-hand normalization removes absolute placement and distance between hands, so the 126-feature
  representation does not establish reliable recognition of every coordinated two-hand sign.
- Confidence values are not calibrated and may vary with signer, lighting, camera, pose, and
  background.

## Potential future development

- Evaluate the recognizer across signers, environments, and all alphabet classes using a documented
  evaluation set.
- Validate camera mirroring and handedness behavior against labeled examples.
- Revisit Z recognition after the current deferred work is resumed.
- Explore temporal sign-sequence recognition as a separate future capability; it is outside the
  current static classifier.
