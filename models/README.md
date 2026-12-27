# Model Artifacts

The live recognizer requires both files in this directory:

- `hand_landmarker.task` is loaded by `src.hand_tracking.HandTracker` for hand detection and
  landmark extraction.
- `signspeak_model.joblib` is loaded by `src.live_inference` for static A-Z classification.

Keep the filenames unchanged unless the corresponding source paths are updated. Provenance,
checksums, attribution, and redistribution terms are recorded in
[`../THIRD_PARTY_NOTICES.md`](../THIRD_PARTY_NOTICES.md). The SignSpeak repository-level MIT
license is not a separately verified license for its model weights; see that notice for the
remaining caveat.