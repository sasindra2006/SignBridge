import unittest

from src.prediction_stabilizer import PredictionStabilizer


class PredictionStabilizerTests(unittest.TestCase):
    def test_repeated_prediction_becomes_stable(self):
        stabilizer = PredictionStabilizer()

        self.assertIsNone(stabilizer.update("A", 0.8))
        self.assertEqual(stabilizer.update("A", 0.8), "A")

    def test_single_fluctuation_does_not_change_stable_prediction(self):
        stabilizer = PredictionStabilizer()
        stabilizer.update("A", 0.7)
        self.assertEqual(stabilizer.update("A", 0.7), "A")

        self.assertEqual(stabilizer.update("B", 0.95), "A")

    def test_higher_confidence_votes_carry_more_weight(self):
        stabilizer = PredictionStabilizer()
        stabilizer.update("A", 0.3)
        self.assertEqual(stabilizer.update("A", 0.3), "A")

        stabilizer.update("B", 0.9)
        self.assertEqual(stabilizer.update("B", 0.9), "B")

    def test_low_confidence_predictions_do_not_outvote_stable_label(self):
        stabilizer = PredictionStabilizer()
        stabilizer.update("A", 0.8)
        stabilizer.update("A", 0.8)

        for _ in range(3):
            self.assertEqual(stabilizer.update("B", 0.2), "A")

    def test_reset_clears_predictions_when_no_hand_is_detected(self):
        stabilizer = PredictionStabilizer()
        stabilizer.update("A", 0.8)
        stabilizer.update("A", 0.8)
        self.assertEqual(stabilizer.stable_prediction, "A")

        stabilizer.reset()

        self.assertIsNone(stabilizer.stable_prediction)
        self.assertIsNone(stabilizer.update("B", 0.8))
        self.assertEqual(stabilizer.update("B", 0.8), "B")


if __name__ == "__main__":
    unittest.main()
