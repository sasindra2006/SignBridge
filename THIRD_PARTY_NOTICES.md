# Third-Party Model Notices

This project includes the following third-party model artifacts. Their licenses are separate
from the license, if any, selected for SignBridge's own code.

## SignSpeak static ISL classifier

| Field | Details |
|---|---|
| File | `models/signspeak_model.joblib` |
| Source repository | [arpita1505/SignSpeak-AI, v1.0.0](https://github.com/arpita1505/SignSpeak-AI/tree/v1.0.0) |
| Upstream artifact | [`artifacts/signspeak_model.joblib`](https://github.com/arpita1505/SignSpeak-AI/blob/v1.0.0/artifacts/signspeak_model.joblib) |
| Direct source URL | [Raw artifact at v1.0.0](https://raw.githubusercontent.com/arpita1505/SignSpeak-AI/v1.0.0/artifacts/signspeak_model.joblib) |
| Upstream version | `1.0.0-realsign` (model card); trained/evaluated 2026-09-01 |
| Upstream commit | [`9223aa34c31e58df7898259f57eb118ee3e4b199`](https://github.com/arpita1505/SignSpeak-AI/commit/9223aa34c31e58df7898259f57eb118ee3e4b199) |
| Size | 2,992,157 bytes |
| SHA-256 | `F9E39D339BF7A4CC882BA0BBB112039898A10F69C13A35429F4A75FDA7D1C9D0` |
| Attribution | SignSpeak AI Contributors |

### License and redistribution

The upstream repository declares its project under the [MIT License](https://github.com/arpita1505/SignSpeak-AI/blob/v1.0.0/LICENSE). That license permits redistribution subject to retaining the copyright and permission notice. The required upstream notice is:

> Copyright (c) 2024 SignSpeak AI Contributors

The license declaration is repository-level. The upstream model card and metadata do not identify
a separate license specifically for the model weights. Therefore, this notice does **not** claim
that the individual weights have a separately verified MIT license. The repository-level MIT
license is the available licensing basis; confirmation from the upstream maintainer that it covers
the checkpoint is recommended before redistribution.

See the upstream [model card](https://github.com/arpita1505/SignSpeak-AI/blob/v1.0.0/MODEL_CARD.md)
for the model's intended-use context and limitations. The card describes it as an educational/demo
model and advises against consequential or safety-critical use; these statements are model-card
guidance, distinct from the repository license.

## MediaPipe Hand Landmarker

| Field | Details |
|---|---|
| File | `models/hand_landmarker.task` |
| Provider | Google MediaPipe |
| Official model source | [Google Cloud Storage: float16/latest](https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task) |
| GCS generation | `1682480005356399` |
| Model documentation | [MediaPipe Hand Landmarker](https://developers.google.com/edge/mediapipe/solutions/vision/hand_landmarker?tab=Python) |
| Model card | [Hand Tracking (Lite/Full), October 2021](https://storage.googleapis.com/mediapipe-assets/Model%20Card%20Hand%20Tracking%20(Lite_Full)%20with%20Fairness%20Oct%202021.pdf) |
| Size | 7,819,105 bytes |
| SHA-256 | `FBC2A30080C3C557093B5DDFC334698132EB341044CCEE322CCF8BCF3607CDE1` |
| Attribution | Google MediaPipe / Google LLC |

### License and redistribution

The Google Hand Tracking model card identifies the model as licensed under the [Apache License,
Version 2.0](https://www.apache.org/licenses/LICENSE-2.0). The [MediaPipe repository license](https://github.com/google-ai-edge/mediapipe/blob/master/LICENSE)
provides the license text. Redistribution requires including a copy of that license and retaining
applicable copyright, patent, trademark, and attribution notices. If the distributed upstream work
includes a `NOTICE` file, its applicable notices must also be carried forward. Mark the file if it
is modified. This bundled model file is unmodified.

## Verification note

The SHA-256 values above identify the model files checked into this project. The SignSpeak artifact
also matches the upstream GitHub artifact's size and Git blob ID at `v1.0.0`; the Hand Landmarker
artifact matches the published checksum and the official Google Storage object's reported size and
MD5. The `latest` component of the Google URL is mutable, so use the recorded generation and
checksum to identify these exact bytes.
