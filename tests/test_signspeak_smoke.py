import unittest
from pathlib import Path

import joblib

from src.signspeak_adapter import build_signspeak_input


PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "signspeak_model.joblib"


class SignSpeakSmokeTests(unittest.TestCase):
    def test_pretrained_model_predicts_from_adapter_features(self):
        model = joblib.load(MODEL_PATH)

        self.assertEqual(model.n_features_in_, 126)

        landmarks = [
            {
                "x": index / 20,
                "y": index * index / 400,
                "z": index / 100,
            }
            for index in range(21)
        ]
        features = build_signspeak_input(
            [{"handedness": "Right", "landmarks": landmarks}]
        )

        self.assertEqual(features.shape, (1, 126))
        probabilities = model.predict_proba(features)[0]
        prediction = str(model.classes_[probabilities.argmax()])

        self.assertIn(prediction, set("ABCDEFGHIJKLMNOPQRSTUVWXYZ"))


if __name__ == "__main__":
    unittest.main()
