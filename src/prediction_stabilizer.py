from collections import defaultdict, deque


class PredictionStabilizer:
    def __init__(self, window_size=5, min_confidence=0.25, min_votes=2):
        self._predictions = deque(maxlen=window_size)
        self.min_confidence = min_confidence
        self.min_votes = min_votes
        self.stable_prediction = None

    def update(self, prediction, confidence):
        self._predictions.append((prediction, float(confidence)))

        weights = defaultdict(float)
        counts = defaultdict(int)
        for label, score in self._predictions:
            if score >= self.min_confidence:
                weights[label] += score
                counts[label] += 1

        if not weights:
            self.stable_prediction = None
            return self.stable_prediction

        if (
            self.stable_prediction is not None
            and counts[self.stable_prediction] == 0
        ):
            self.stable_prediction = None

        candidates = [
            label for label, count in counts.items()
            if count >= self.min_votes
        ]
        if not candidates:
            return self.stable_prediction

        winner = max(
            candidates,
            key=lambda label: (
                weights[label],
                label == self.stable_prediction
            )
        )
        if (
            self.stable_prediction is None
            or weights[winner] > weights[self.stable_prediction]
        ):
            self.stable_prediction = winner

        return self.stable_prediction

    def reset(self):
        self._predictions.clear()
        self.stable_prediction = None
