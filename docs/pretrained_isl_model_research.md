# Pretrained ISL Alphabet Recognition Model Research

**Historical review:** 13 December 2026  
**Scope at review time:** Public GitHub, Hugging Face, and research/project resources were checked for actual downloadable model artifacts, ISL-vs-ASL task identity, label coverage, input representation, licensing, and fit to SignBridge. No model or dataset was downloaded, loaded, or run during that review.

> **Current project status (27 December 2026):** SignBridge subsequently integrated the SignSpeak
> artifact through `src/signspeak_adapter.py` and `src/live_inference.py`. The smoke test loads the
> checked-in model, verifies 126 input features, and checks for an A-Z result using synthetic
> adapter-generated landmarks. This does not reproduce the publisher's dataset metrics or establish
> signer-independent accuracy. Current artifact provenance and licensing caveats are in
> [`../THIRD_PARTY_NOTICES.md`](../THIRD_PARTY_NOTICES.md).

## Executive summary

There are public repositories claiming pretrained Indian Sign Language alphabet recognition, but many are not drop-in models: some only provide training scripts, some support fewer than 26 letters, some use single-hand features, and some do not identify their training data or license clearly.

**Best candidate at the time, now integrated:** [arpita1505/SignSpeak-AI](https://github.com/arpita1505/SignSpeak-AI) contains the `artifacts/signspeak_model.joblib` file and model metadata. Its README/model card describe an A–Z static ISL classifier trained on RealSign, using a MediaPipe-derived 126-value two-hand vector and an RBF SVC. The repository reports 0.9055 accuracy and 0.8968 macro F1 on its held-out split. These are publisher-reported results, not independently reproduced by SignBridge. The repository also says signer identity was unavailable, so its score is not evidence of signer-independent generalization.

At review time this was the best **candidate for controlled reuse/adaptation evaluation**, not an unconditional recommendation to ship the weights. SignBridge now constructs the classifier input with an adapter. Handedness/mirroring behavior and two-hand recognition remain matters for empirical validation. The repository-level MIT license and the lack of a separate model-weight license declaration are documented in [`../THIRD_PARTY_NOTICES.md`](../THIRD_PARTY_NOTICES.md).

**Historical recommendation:** Evaluate the SignSpeak-AI checkpoint with its exact documented feature pipeline and class mapping; that integration has since been implemented. The alternative suggestion to train another classifier was research-only and was not needed for the current application. Do not treat generic MediaPipe gesture categories or ASL checkpoints as ISL recognizers.

## Candidate comparison

“Weight verified” means a model file is visible in the source repository/Hugging Face file listing and is not merely mentioned in training code. It does not mean the file was downloaded, safely loaded, or validated in inference.

| Candidate | ISL and labels | Artifact / architecture / input | Dataset and reported results | Fit, licensing and confidence |
|---|---|---|---|---|
| **SignSpeak-AI** — [GitHub](https://github.com/arpita1505/SignSpeak-AI), [model card](https://github.com/arpita1505/SignSpeak-AI/blob/main/MODEL_CARD.md), [dataset card](https://github.com/arpita1505/SignSpeak-AI/blob/main/DATASET_CARD.md) | Explicitly ISL static fingerspelling, **A–Z (26 classes)**. Supports webcam frames/isolated static signs, not dynamic or continuous signing. | **Yes:** [`signspeak_model.joblib`](https://github.com/arpita1505/SignSpeak-AI/blob/main/artifacts/signspeak_model.joblib), 2,992,157 bytes; `StandardScaler` + scikit-learn RBF SVC. Input: 126 features = two hands × 21 `(x,y,z)` points. Uses MediaPipe hand landmarks; class metadata also exists. | Says trained on **RealSign**. Publisher reports 16,138 train / 2,179 validation / 4,052 test features after exact duplicate removal and MediaPipe filtering; test accuracy 0.9055, macro F1 0.8968. Signer IDs unavailable; near-duplicate and signer leakage may remain. | **Best match**, and likely CPU-light; repo reports deployed live inference, but do not assume same speed locally. GitHub project declares **MIT**. Reproduces a 126-value two-slot representation but uses wrist-to-middle-fingertip scaling rather than SignBridge’s max-absolute scaling. Adapt preprocessing exactly or retrain; do not pass SignBridge features blindly. Repo documents both one- and two-hand signs but also contains a conflicting limitation saying coordinated two-handed signs are not supported. **Confidence: strongest artifact/provenance match; publisher metrics and semantic support require independent verification.** |
| **irfansipai/isl-sign-recognition** — [GitHub](https://github.com/irfansipai/isl-sign-recognition), [README](https://github.com/irfansipai/isl-sign-recognition/blob/main/README.md) | Claims ISL **digits 0–9 and A–Z**; webcam static-frame inference. | **Yes:** [`model.h5`](https://github.com/irfansipai/isl-sign-recognition/blob/main/model.h5), 11,510,976 bytes; TensorFlow/Keras classifier. It extracts MediaPipe x/y coordinates, wrist-centers and max-absolute scales one hand to a 42-value vector. It loops over detected hands and predicts each separately. | README says landmark data was derived from an ISL dataset, but the source, collection protocol, signer split and metrics are not established in the material reviewed. Notebook and keypoint CSV are present. | Repo includes **GPL-3.0**. CPU inference likely feasible for a small dense classifier, but was not measured. It has MediaPipe in common with SignBridge, but its per-hand 42-value classifier cannot represent coordinated two-hand relationships; one-hand predictions are not a substitute. Exact preprocessing and label mapping need validation. **Confidence: real artifact, weaker training provenance and unsuitable for RealSign’s two-hand classes without redesign.** |
| **Mudra** — [GitHub](https://github.com/SohailShaikh03/Mudra) | Claims ISL digits 1–9 + **A–Z (35 classes)**. Webcam-oriented, static hand-pose classification. | **Yes:** [`model_isl_fixed.tflite`](https://github.com/SohailShaikh03/Mudra/blob/main/model_isl_fixed.tflite), 18,984 bytes, plus `.h5` and `.npz` files. README/model script show a dense classifier with a **42-value, single-hand** input. MediaPipe Hands supplies landmarks. | Training data source, signer coverage and independent evaluation were not verified. The repo has `train_model.py` for reconstructing/fixing the model, but the checked-in model files are actual artifacts. No robust metric or split details verified. | README declares MIT. A small TFLite artifact is likely CPU-suitable, but no latency was measured. **Not a compatible two-hand model**: the model script states 42 features per hand and app code configures a single detected hand in a webcam processor. Training and label provenance need verification. **Confidence: artifact present; limited evidence of dataset quality.** |
| **Tixtor710/Indian-Sign-Language-detection** — [GitHub](https://github.com/Tixtor710/Indian-Sign-Language-detection), [README](https://github.com/Tixtor710/Indian-Sign-Language-detection/blob/master/README.md) | Claims ISL **0–9 and A–Z (36 classes)**. Webcam/raw-image classification. | **Yes:** [`isl_cnn_model .onnx`](https://github.com/Tixtor710/Indian-Sign-Language-detection/blob/master/isl_cnn_model%20.onnx), 33,957,906 bytes. Custom TensorFlow CNN exported to ONNX; README specifies 128×128 RGB image input. It uses image/skin-segmentation preprocessing, not MediaPipe landmarks. | README links a Kaggle “ISL A-Z Hand Gesture Dataset”; no RealSign use or signer-independent test protocol was verified. | README says MIT, but an independent license file was not visible in the repository listing reviewed; verify terms before reuse. ONNX/OpenCV inference should be possible on CPU, but model is larger than landmark classifiers and the published script has a hard-coded Windows path. It would require a parallel image-classification pipeline and may not handle two-handed signs as a joint pose. **Confidence: actual ONNX file, but weak provenance and substantial pipeline mismatch.** |
| **AshutoshBunkar/ML_ISL_Model** — [GitHub](https://github.com/AshutoshBunkar/ML_ISL_Model), [models directory](https://github.com/AshutoshBunkar/ML_ISL_Model/tree/main/models) | Claims ISL alphabet **A–Z (26 classes)** and webcam prediction. | **Yes:** [`isl_model.keras`](https://github.com/AshutoshBunkar/ML_ISL_Model/blob/main/models/isl_model.keras), 1,790,568 bytes, with `labels.npy`. TensorFlow/Keras and MediaPipe landmark input; project describes two-hand relative coordinates. | Dataset provenance and signer-independent split were not verified. The README’s current-model report claims 72.77% measured performance; do not treat that as a reproducible benchmark without inspecting its evaluation artifacts. Not shown to use RealSign. | No license file/clear model-specific license was found in the repository listing reviewed; resolve usage rights before reuse. Small dense model is likely CPU-feasible. Feature shape/normalization and two-hand support need code-level matching before integration. **Confidence: checkpoint exists; provenance and rights unclear.** |
| **Vallabhaneni2108/IndiSign_Language** — [GitHub](https://github.com/vallabhaneni2108/IndiSign_Language), [models directory](https://github.com/vallabhaneni2108/IndiSign_Language/tree/main/models) | Claims ISL-like alphabet image classification, but only **24 labels**: A–I and K–Y, excluding **J and Z**. | **Yes:** `best_indisign_model.keras` and `indisign_final_model.keras`, each 1,401,970 bytes, with class names. CNN on 128×128 RGB images; not MediaPipe landmarks. | README reports 4,972 images and 87% test accuracy, but does not establish a RealSign source or signer-independent evaluation. | No license was visible in the repository listing reviewed. CPU inference of a small CNN may be feasible, but it does not cover A–Z and needs a raw-image pipeline. **Not suitable for SignBridge’s complete alphabet requirement.** |

### Additional checkpoint investigated but not recommended

[Abs6187/isl-models on Hugging Face](https://huggingface.co/Abs6187/isl-models) has actual PyTorch checkpoint files, including `best_model_new.pth` (about 39.4 MB), plus an RF `.pkl` and `.h5`. It claims ISL video/word recognition and a MediaPipe + visual two-stream model, **not an alphabet recognizer**. Its card describes 60+/80+ classes and a 154-value pose vector, while `config.json` specifies `num_classes: 8`, `num_frames: 30`, and a raw visual stream. The linked GitHub repository was unavailable (404) during this review; the model card and configuration are inconsistent, and Hugging Face flags pickle imports for the checkpoint. Do not select this for A–Z. Even if its task were relevant, its video, pose, visual inputs and class inventory are unlike SignBridge’s static 21-point-hand input.

## Detailed findings and source evidence

### 1. SignSpeak-AI: selected checkpoint and integration rationale

The findings below explain why this checkpoint was selected. They are not a claim that the artifact
is an unconditional drop-in or that its reported accuracy was reproduced locally.

- The GitHub tree includes a real `artifacts/signspeak_model.joblib` file and `artifacts/model_metadata.json`; the model artifact is 2,992,157 bytes. This is stronger evidence than a README merely promising a model.
- The [model card](https://github.com/arpita1505/SignSpeak-AI/blob/main/MODEL_CARD.md) says task = isolated static ISL A–Z, pipeline = `StandardScaler` + RBF SVC, and input = 126 normalized MediaPipe coordinates. It reports its own held-out evaluation.
- The [dataset card](https://github.com/arpita1505/SignSpeak-AI/blob/main/DATASET_CARD.md) identifies RealSign as its training data and says the source publisher has four contributors. It says 891 exact duplicates were removed globally and 2,716 additional images had no detected hand; processed counts were 16,138 train, 2,179 validation, and 4,052 test.
- Its documented feature pipeline normalizes each hand relative to the wrist and scales by wrist-to-middle-fingertip distance, then assigns left/right slots and zero-fills an absent slot. The live inference path now uses `src/signspeak_adapter.py` for that model-specific feature contract. `HandTracker.normalize_landmarks` retains a different max-absolute normalization helper, but the live classifier path does not use it to create its model input.
- The model card itself says signer IDs were unavailable, near-duplicate/signer leakage may remain, confidence values are not calibrated, and external-user/demographic/device/low-light evaluation was not run.
- **Internal documentation conflict:** the top-level README advertises single- and dual-hand signs, while its limitations later state that “two-handed coordinated signs” are not supported. The feature schema stores both hands, but actual recognition of coordinated signs must be verified rather than inferred from the 126-value input alone.
- The repo license is MIT; the source RealSign dataset separately declares CC0. Dataset, model artifact and code licenses are separate considerations, and RealSign’s CC0 does not itself settle image-likeness/privacy permissions.

**Current integration note:** the live application uses the existing tracker followed by
`src/signspeak_adapter.py`; no replacement of the tracker or model was needed. The smoke test checks
serialization loading, input width, and an alphabet prediction on synthetic features. It does not
compare feature vectors against the upstream training extractor or establish label-wise accuracy.

### 2. Other real-weight candidates

- **irfansipai:** actual `.h5` and GPL-3.0 source. The extraction/inference code uses MediaPipe, but the model is evaluated independently per hand using 42 pixel-coordinate x/y values; two detected hands lead to two single-hand predictions, not a single joint two-hand class prediction. The training README describes an ISL-derived dataset but does not identify it clearly.
- **Mudra:** actual `.tflite`, `.h5`, and NumPy weights; repo declares MIT and 35 labels. Its script reconstructs a model with a 42-element input (one hand), and its live WebRTC path sets `max_num_hands=1`. Training data and validation protocol were not documented well enough to rely on claimed coverage for RealSign.
- **Tixtor:** actual ONNX artifact (about 34 MB), 36 raw-image classes and Kaggle source stated. This is an image model rather than a landmark model; its skin segmentation and fixed ROI create substantial preprocessing mismatch. README’s MIT claim was not corroborated by a visible license file in the listing.
- **AshutoshBunkar:** actual `.keras` checkpoint and label file; README claims 26 classes, MediaPipe and a two-hand relative-coordinate design. The artifact has no clear separate license in the inspected repository listing, and training data/protocol are not established. Treat its reported performance as a claim pending reproduction.
- **IndiSign:** actual `.keras` model files but only 24 classes, with J and Z missing. It is an image CNN, not a landmark classifier, and its dataset and rights are unclear.

## ASL models that must not be mistaken for ISL

Models named “alphabet classifier” or “sign-language alphabet” may be trained on **American Sign Language (ASL)**. For example, [AmimulBmeIU/asl-alphabet-classifier](https://huggingface.co/AmimulBmeIU/asl-alphabet-classifier) explicitly identifies itself as ASL, even though its labels are English letters. Do not use it as an ISL model.

Alphabetic labels being A–Z does not make sign forms interchangeable. ISL has its own manual alphabet and includes two-hand configurations represented in RealSign. An ASL checkpoint’s letter labels, image shapes, number of hands and training data do not establish ISL semantics. Generic MediaPipe Gesture Recognizer canned classes (e.g. common UI gestures) likewise are not an ISL alphabet model; the landmarker detects hand geometry but does not know ISL signs.

## Compatibility with SignBridge and CPU feasibility

### Historical pipeline comparison and current integration

| Property | SignBridge | SignSpeak-AI checkpoint |
|---|---|---|
| Detector | MediaPipe Tasks Hand Landmarker, up to 2 hands | Publisher uses `mp.solutions.hands`, up to 2 hands |
| Per-hand data | 21 `(x,y,z)` landmarks = 63 values | 21 `(x,y,z)` landmarks = 63 values |
| Combined model input | `build_signspeak_input` creates a `(1, 126)` float32 vector | 126-value left/right-slotted vector |
| Translation origin | Wrist (landmark 0) | Wrist |
| Scale | The live adapter uses wrist-to-middle-fingertip distance. `HandTracker.normalize_landmarks` is a separate helper and is not used by the live classifier adapter. | Euclidean wrist-to-middle-finger-tip distance per hand |
| Hand ordering/missing hand | Tracker emits records; adapter fills left/right slots and zero-fills a missing slot | Deterministic Left/Right slots; missing slot zero-filled |
| Model task | `hand_landmarker.task` detects/landmarks hands; `signspeak_model.joblib` classifies static A–Z | Static A–Z classifier |

The live app now wires the tracker, adapter, classifier, and stabilizer together. The adapter's
feature width and a valid model result are covered by the smoke test, but handedness/mirroring
parity and recognition accuracy are not thereby validated.

The RBF SVC and 126-dimensional input should have modest CPU requirements on the i5-1235U/16 GB system. This is a reasoned feasibility assessment, not a benchmark. MediaPipe hand detection is likely to dominate the model’s CPU cost. The publisher reports a running service at roughly 7 FPS but that is not an independent benchmark on SignBridge’s laptop.

The `.joblib` artifact is a Python pickle-based format. Loading untrusted joblib/pickle files can execute code. Before any future download/load, verify the source, pinned repository revision, artifact checksum, license, and loading environment; do not load arbitrary model files simply because their extension looks familiar.

## Recommendations and current status

1. Do not use generic ASL models or generic MediaPipe gesture labels as substitutes for ISL recognition.
2. The SignSpeak checkpoint is already integrated; do not infer generalization from the publisher's metrics alone.
3. Before public redistribution, follow the provenance and license conditions in
   [`../THIRD_PARTY_NOTICES.md`](../THIRD_PARTY_NOTICES.md). In particular, the upstream repository
   license is not an artifact-specific model-weight license.
4. If evaluating accuracy further, use labeled data and report per-class results, no-hand coverage,
   duplicate handling, and the lack of signer IDs. Do not randomly reshuffle across the published
   test split.
5. Validate handedness/mirroring behavior and new-signer performance separately. Existing automated
   smoke coverage is not an external-user accuracy evaluation.

## Remaining validation questions after integration

- The smoke test proves the artifact loads and accepts one adapter-generated 126-feature row; it does not validate every class or real-world accuracy.
- The adapter maps tracker handedness into left/right feature slots, but this repository has no ground-truth automated test for physical hand identity and mirrored-camera parity.
- Independent recognition of coordinated two-hand signs is not established by the feature width; independent per-hand normalization removes relative placement and distance.
- The upstream reports signer IDs unavailable; signer leakage and external generalization remain uncertain.
- SignSpeak model-weight license coverage remains a repository-level MIT caveat, as stated in the third-party notice.
- The publisher's held-out metrics have not been independently reproduced in this project.

## Source links

- [SignSpeak-AI v1.0.0 repository](https://github.com/arpita1505/SignSpeak-AI/tree/v1.0.0), [model card](https://github.com/arpita1505/SignSpeak-AI/blob/v1.0.0/MODEL_CARD.md), [dataset card](https://github.com/arpita1505/SignSpeak-AI/blob/v1.0.0/DATASET_CARD.md), [verification report](https://github.com/arpita1505/SignSpeak-AI/blob/v1.0.0/FINAL_VERIFICATION.md), [actual model artifact](https://github.com/arpita1505/SignSpeak-AI/blob/v1.0.0/artifacts/signspeak_model.joblib)
- [irfansipai/isl-sign-recognition](https://github.com/irfansipai/isl-sign-recognition), [artifact](https://github.com/irfansipai/isl-sign-recognition/blob/main/model.h5), [license](https://github.com/irfansipai/isl-sign-recognition/blob/main/LICENSE)
- [Mudra](https://github.com/SohailShaikh03/Mudra), [TFLite artifact](https://github.com/SohailShaikh03/Mudra/blob/main/model_isl_fixed.tflite), [training/repair code](https://github.com/SohailShaikh03/Mudra/blob/main/train_model.py)
- [Tixtor Indian Sign Language detection](https://github.com/Tixtor710/Indian-Sign-Language-detection), [ONNX artifact](https://github.com/Tixtor710/Indian-Sign-Language-detection/blob/master/isl_cnn_model%20.onnx)
- [AshutoshBunkar model](https://github.com/AshutoshBunkar/ML_ISL_Model), [Keras artifact](https://github.com/AshutoshBunkar/ML_ISL_Model/blob/main/models/isl_model.keras)
- [IndiSign_Language](https://github.com/vallabhaneni2108/IndiSign_Language), [Keras models](https://github.com/vallabhaneni2108/IndiSign_Language/tree/main/models)
- [Abs6187 Hugging Face repository](https://huggingface.co/Abs6187/isl-models), [model card](https://huggingface.co/Abs6187/isl-models/blob/main/README.md), [config](https://huggingface.co/Abs6187/isl-models/blob/main/config.json)
- [ASL alphabet checkpoint example (not ISL)](https://huggingface.co/AmimulBmeIU/asl-alphabet-classifier)
