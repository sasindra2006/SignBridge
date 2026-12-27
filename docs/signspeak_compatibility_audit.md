# SignSpeak-AI Compatibility Audit

**Historical review:** 13 December 2026  
**Project:** SignBridge  
**Candidate:** [arpita1505/SignSpeak-AI](https://github.com/arpita1505/SignSpeak-AI)  
**Historical scope:** Read-only comparison of the then-current tracker with SignSpeak-AI’s public source and metadata. The artifact had not been downloaded, loaded, or run at that time.

> **Current project status:** SignSpeak is now integrated in `src/live_inference.py` using
> `src/signspeak_adapter.py`. The automated smoke test loads the checked-in model, verifies its
> 126-feature input, and predicts an A-Z class from adapter-generated features. This does not
> establish live-camera accuracy, handedness/mirroring parity, or two-hand recognition quality.
> Provenance and redistribution caveats are documented in
> [`../THIRD_PARTY_NOTICES.md`](../THIRD_PARTY_NOTICES.md).

## Conclusion

**Historical outcome B: compatible with a small preprocessing adapter.**

SignBridge and SignSpeak-AI both use the standard 21-point MediaPipe hand skeleton with x/y/z values. SignSpeak-AI expects two 63-value hand slots, left then right, for 126 values. At review time, SignBridge emitted variable-length per-hand records and lacked a fixed-width classifier vector. The current adapter now creates the classifier input and applies the model-specific normalization.

The implemented adapter wrist-centers and scales each hand, maps hands to left/right slots, zero-fills a missing slot, and produces a float32 126-feature row. The smoke test confirms that this shape can be passed to the loaded model and yields an A-Z class. Slot identity under mirrored webcam input and real-world prediction quality still require labeled validation; swapping slots does not undo horizontal reflection of the per-hand x coordinates.

The smoke check establishes basic artifact/adapter compatibility only. SignSpeak-AI’s own repository has conflicting statements about coordinated two-handed signs, and its landmark representation removes each hand’s absolute position independently. Recognition quality for coordinated two-hand signs is therefore not established.

## Source files inspected

### SignBridge

- [`src/hand_tracking.py`](../src/hand_tracking.py)
- [`docs/pretrained_isl_model_research.md`](./pretrained_isl_model_research.md)

The earlier review also referenced `docs/realsign_dataset_inspection.md`, which is not present in
the current repository checkout.

### SignSpeak-AI public source

- [Model card](https://github.com/arpita1505/SignSpeak-AI/blob/main/MODEL_CARD.md)
- [Dataset card](https://github.com/arpita1505/SignSpeak-AI/blob/main/DATASET_CARD.md)
- [RealSign feature extraction](https://github.com/arpita1505/SignSpeak-AI/blob/main/ml/extract_realsign.py)
- [MediaPipe service](https://github.com/arpita1505/SignSpeak-AI/blob/main/backend/app/services/mediapipe_service.py)
- [Model loading and prediction](https://github.com/arpita1505/SignSpeak-AI/blob/main/backend/app/services/model_service.py)
- [Inference pipeline](https://github.com/arpita1505/SignSpeak-AI/blob/main/backend/app/services/inference_service.py)
- [Model metadata](https://github.com/arpita1505/SignSpeak-AI/blob/main/artifacts/model_metadata.json)
- [Model artifact repository entry](https://github.com/arpita1505/SignSpeak-AI/blob/main/artifacts/signspeak_model.joblib) (listed at 2,992,157 bytes; not downloaded)
- [Repository license](https://github.com/arpita1505/SignSpeak-AI/blob/main/LICENSE)

## Pipeline comparison

| Concern | SignBridge | SignSpeak-AI | Compatibility impact |
|---|---|---|---|
| Detector/API | MediaPipe Tasks `HandLandmarker`, configured for up to 2 hands in VIDEO mode | Legacy `mp.solutions.hands.Hands`, configured for up to 2 hands; static extraction uses image mode | Both produce MediaPipe hand landmarks, but Tasks vs Solutions and runtime/version differences may produce different coordinates or detection outcomes. Same schema does not guarantee bit-identical features. |
| Points per hand | Iterates through `result.hand_landmarks`; standard 21 points | Iterates through 21 `hand_landmarks.landmark` entries | Same standard landmark indices, 0–20. |
| Feature order within a hand | Landmark order is kept; each record stores `x`, `y`, `z` | Flattens each point as `x`, `y`, `z`, in landmark index order | Compatible after flattening SignBridge’s dictionaries in the order `0.x, 0.y, 0.z, …, 20.z`. |
| Per-hand width | 21 × 3 = 63 values | 21 × 3 = 63 values | Direct structural match. |
| Full classifier width | Tracker emits 0–2 hand records; `build_signspeak_input` creates a `(1, 126)` row | 2 slots × 63 = **126** values | The adapter constructs the fixed two-slot vector; smoke coverage verifies the model accepts it. |
| Hand slot order | Tracker records retain handedness; adapter maps them into left/right slots | `pad_landmarks_for_two_hands` creates `Left` slot first, then `Right` slot | The implemented adapter maps slots from tracker labels. Physical/training parity under mirrored webcam input is not ground-truth tested. |
| Handedness convention | Tracker inverts MediaPipe's reported handedness; adapter uses the resulting label for slotting | Uses `multi_handedness` classification label directly, then places by `"Left"`/`"Right"` | The code path is integrated, but exact physical/training convention parity remains to be validated with labeled samples. |
| Missing hand | Tracker returns an empty list when no hands are detected; the adapter zero-fills an absent slot for a one-hand input | Missing hand slot is exactly 63 zeros; if no hands are supplied, padding helper returns 126 zeros | Live inference skips classification when no hands are detected and uses the adapter for one-hand zero padding. |
| Wrist origin | Subtracts landmark 0 from every point | Subtracts landmark 0 from every point | Same translation normalization. |
| Scale | `build_signspeak_input` wrist-centers each hand and scales by wrist-to-middle-fingertip distance. `HandTracker.normalize_landmarks` remains a separate max-absolute helper. | Divides wrist-relative coordinates by the Euclidean norm from landmark 0 to landmark 12 (middle fingertip), using the 3D coordinates | The live adapter implements the SignSpeak scale; the tracker's separate helper is not the classifier adapter. |
| z coordinate | Extracts and normalizes `landmark.z` | Extracts, flattens, and normalizes `landmark.z` | Both include z; do not reduce to x/y. |
| Inter-hand geometry | Each hand is normalized independently | Each hand is normalized independently before left/right concatenation | Absolute position, inter-hand distance and relative placement are not preserved by these features. A 126-value input does not by itself prove support for coordinated two-hand signs. |
| Horizontal mirroring | Webcam frame is flipped horizontally before detection. Landmark x values therefore come from the mirrored image. | Dataset extraction reads source images without an explicit horizontal flip. Live code compares as-detected and swapped hand-slot vectors to address handedness-slot ambiguity. | Swapping slots does not mirror x coordinates within each hand. Establish the trained-vs-webcam image orientation; if needed, perform a controlled x-reflection/flip-compatible adapter test. Do not blindly assume slot swapping solves mirrored geometry. |
| Model input shape | Adapter returns a `(1, 126)` row; smoke test confirms `n_features_in_ == 126` and runs `predict_proba` | Metadata says `feature_dimension: 126`; `ModelService` checks the vector length and reshapes it to `(1, -1)` before `predict_proba` | The smoke test confirms a prediction is returned within A-Z; it is not an accuracy test. |
| Input dtype | Python dictionaries/lists of numeric landmark values | Extraction saves features using `vector.astype(np.float32)`; model service accepts a NumPy array and passes it to scikit-learn | Use a finite `numpy.float32` vector for parity with training extraction. The metadata does not independently declare a dtype requirement. |
| Labels/output | Live inference uses the model's `classes_` and displays raw/stabilized predictions | Metadata `supported_labels` explicitly lists `A, B, …, Z`; `ModelService` returns the class from the loaded sklearn model’s `classes_` | Smoke coverage confirms the returned prediction is an A-Z label. It does not compare the full class list with upstream metadata. |

## Feature extraction and model contract

SignSpeak-AI’s `ml/extract_realsign.py` processes each source image with its `MediaPipeService`, rejects images with no detected hands, calls `pad_landmarks_for_two_hands`, validates shape `(126,)` and finite values, and stores each feature vector as `float32`. It sets `feature_dimension` to 126 and records labels as a sorted list. The metadata gives the exact label order and normalization description:

- 21 x/y/z landmarks per hand;
- wrist translation;
- scale by wrist-to-middle-fingertip distance;
- left slot followed by right slot;
- zero padding for a missing hand.

In `MediaPipeService.pad_landmarks_for_two_hands`, each hand is normalized separately. A dictionary keyed by handedness is used to slot the normalized 63-value vector. It initializes a 126-value zero array and fills the Left and Right slots. If handedness data is missing or does not match the detected-hand list, it returns the all-zero vector. The live inference path checks that at least one hand was detected before calling the classifier, so the all-zero no-hand vector should not be used as a prediction input.

`ModelService.predict_topk` validates `len(features)` against metadata’s `feature_dimension` (defaulting to 126 only if metadata is absent), reshapes the input to `(1, -1)`, and calls `predict_proba`. Its returned class strings come from the model’s `classes_`. The model card identifies the estimator as a scikit-learn `StandardScaler` + RBF SVC pipeline. The historical review verified the upstream artifact through its repository listing, not by opening it; the current local artifact is loaded and exercised by `tests/test_signspeak_smoke.py`.

## Mirroring and handedness require explicit validation

Two separate effects must not be conflated:

1. **Hand-slot label:** SignBridge’s code deliberately inverts MediaPipe’s reported `category_name`. SignSpeak-AI’s training extractor and padding service use the handedness label returned by its legacy MediaPipe service directly. The adapter maps SignBridge’s resulting labels into left/right slots; verify physical/training-side parity with labeled samples under the flipped webcam input.
2. **Per-hand x geometry:** SignBridge flips the webcam frame before detection, whereas the SignSpeak-AI RealSign extraction script reads dataset images without an explicit flip. Horizontal reflection changes the signs of wrist-relative x offsets. Swapping the two 63-value slots does not undo that reflection. Confirm the model’s expected orientation using labeled, non-model inference data before deciding whether the adapter must reflect x or whether the webcam input should be handled differently. Do not change the existing tracker as part of this audit.

SignSpeak-AI’s live inference service evaluates both the as-detected slot arrangement and the arrangement with Left/Right slots swapped, then chooses the more confident result. This mitigates handedness-slot uncertainty; it does not canonicalize a mirrored hand pose.

## Adapter and remaining validation

The adapter work described as future work in the original review is now implemented in
`src/signspeak_adapter.py`. It consumes each hand's 21 ordered x/y/z points, wrist-centers and
scales each hand by its wrist-to-middle-fingertip distance, maps records into left/right slots,
zero-fills a missing slot, and emits a float32 `(1, 126)` classifier input. `src/live_inference.py`
skips model prediction when no hand is detected.

`tests/test_signspeak_smoke.py` loads the local artifact, checks that `n_features_in_` is 126, feeds
adapter-generated features through `predict_proba`, and verifies the returned class is an A-Z
label. The smoke test does not verify physical handedness mapping, horizontal-reflection parity,
every class, or live-camera accuracy. The latter questions need labeled examples and are not
resolved by the adapter shape check.

## Dataset and two-hand limitations

The historical review cited a RealSign inspection report with A–Z classes and a bounded MediaPipe
sample of 21 one-hand images, 29 two-hand images, and 2 images with no detected hands among 52
selected images. That report is absent from the current checkout, so these figures cannot be
verified from the current repository.

SignSpeak-AI’s dataset card says it trained on RealSign and gives processed train/validation/test counts, but also states signer IDs were unavailable and near-duplicate or signer overlap may remain. Those self-reported counts and metrics were not reproduced in this audit.

SignSpeak-AI’s feature pipeline preserves two per-hand shapes, but wrist-centering and scaling each hand separately removes absolute inter-hand placement and distance. Its documentation also conflicts: the model card/README describes a two-hand feature representation, while a limitation says coordinated two-handed signs are not supported. Therefore, the checkpoint can accept two hand slots, but whether it reliably classifies all RealSign two-hand signs must be evaluated separately.

## Current determination

The model's 126-feature interface is integrated and the local smoke test passes. The current
evidence supports **basic loading and input-shape compatibility**, not a claim of accuracy or
complete compatibility across camera orientations and signers. Handedness/mirroring parity,
coordinated two-hand sign performance, and independent user accuracy remain unverified.

The historical review did not implement, download, train, or run inference. Subsequent project work
integrated the already documented adapter and added a local model smoke test; the model was not
retrained or replaced.
