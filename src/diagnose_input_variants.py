import math
import time
from copy import deepcopy
from pathlib import Path

import cv2
import joblib

from src.hand_tracking import HandTracker
from src.signspeak_adapter import build_signspeak_input


PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "signspeak_model.joblib"
PROBE_CLASSES = ("Z", "P", "B")
CAPTURE_TIMEOUT_SECONDS = 30
STABILITY_SECONDS = 1.5
MAX_LANDMARK_RMS_MOVEMENT = 0.015
VARIANTS = (
    ("A. Current behavior", False, False),
    ("B. Horizontal reflection", True, False),
    ("C. Left/right slot swap", False, True),
    ("D. Reflection and slot swap", True, True),
)


def get_stability_signature(hands_data):
    if len(hands_data) != 2:
        return None

    landmarks_by_hand = {}
    for hand in hands_data:
        handedness = hand["handedness"]
        landmarks = hand["landmarks"]
        if (
            handedness not in ("Left", "Right")
            or handedness in landmarks_by_hand
            or len(landmarks) != 21
        ):
            return None

        coordinates = tuple(
            (float(point["x"]), float(point["y"]), float(point["z"]))
            for point in landmarks
        )
        if not all(math.isfinite(value) for point in coordinates for value in point):
            return None
        landmarks_by_hand[handedness] = coordinates

    if set(landmarks_by_hand) != {"Left", "Right"}:
        return None

    return landmarks_by_hand["Left"], landmarks_by_hand["Right"]


def landmark_rms_movement(previous, current):
    hand_movements = []
    for previous_hand, current_hand in zip(previous, current):
        squared_movement = 0.0
        point_count = 0
        for previous_point, current_point in zip(previous_hand, current_hand):
            squared_movement += sum(
                (current_value - previous_value) ** 2
                for previous_value, current_value in zip(
                    previous_point,
                    current_point
                )
            )
            point_count += 1
        hand_movements.append(math.sqrt(squared_movement / point_count))

    return max(hand_movements)


def make_variant_hands(hands_data, reflect_x=False, swap_slots=False):
    variant_hands = deepcopy(hands_data)

    for hand in variant_hands:
        if swap_slots:
            if hand["handedness"] == "Left":
                hand["handedness"] = "Right"
            elif hand["handedness"] == "Right":
                hand["handedness"] = "Left"
            else:
                raise ValueError(
                    f"Unexpected handedness label: {hand['handedness']!r}"
                )

        if reflect_x:
            for landmark in hand["landmarks"]:
                landmark["x"] = 1.0 - landmark["x"]

    return variant_hands


def report_variants(model, hands_data):
    for name, reflect_x, swap_slots in VARIANTS:
        variant_hands = make_variant_hands(
            hands_data,
            reflect_x=reflect_x,
            swap_slots=swap_slots
        )
        probabilities = model.predict_proba(
            build_signspeak_input(variant_hands)
        )[0]
        predicted_index = int(probabilities.argmax())
        predicted_class = str(model.classes_[predicted_index])
        predicted_probability = float(probabilities[predicted_index])
        class_probabilities = {
            str(label): float(probability)
            for label, probability in zip(model.classes_, probabilities)
        }

        print(f"\n{name}")
        print(
            f"  Predicted: {predicted_class} "
            f"({predicted_probability:.4f})"
        )
        scores = []
        for label in PROBE_CLASSES:
            if label in class_probabilities:
                scores.append(f"{label}={class_probabilities[label]:.4f}")
            else:
                scores.append(f"{label}=unavailable")
        print("  " + "  ".join(scores))


def main():
    print(f"Loading model: {MODEL_PATH}")
    model = joblib.load(MODEL_PATH)

    cap = cv2.VideoCapture(0)
    tracker = None

    try:
        if not cap.isOpened():
            raise RuntimeError("Could not access webcam.")

        tracker = HandTracker()

        print("Current production configuration (Variant A):")
        print("- Webcam frames are horizontally flipped before detection.")
        print("- HandTracker's existing handedness conversion is retained.")
        print("- The existing SignSpeak adapter builds the model features.")
        print(
            f"Hold both hands steady for {STABILITY_SECONDS:.1f} seconds "
            "to capture automatically."
        )
        print(
            f"Capture timeout: {CAPTURE_TIMEOUT_SECONDS} seconds. "
            "Press Q to quit."
        )

        capture_started = time.monotonic()
        stable_since = None
        previous_signature = None
        captured = False

        while True:
            success, frame = cap.read()
            if not success:
                print("Failed to capture frame.")
                break

            frame = cv2.flip(frame, 1)
            timestamp_ms = time.monotonic_ns() // 1_000_000
            result = tracker.detect_hands(frame, timestamp_ms)
            hands_data = tracker.extract_landmarks(result)
            frame = tracker.draw_landmarks(frame, result)

            now = time.monotonic()
            timed_out = False
            if captured:
                status = "Sample captured; four variants printed. Press Q to quit."
            elif now - capture_started >= CAPTURE_TIMEOUT_SECONDS:
                status = (
                    "Timed out: two complete, stable hands were not detected."
                )
                print(status)
                timed_out = True
            else:
                signature = get_stability_signature(hands_data)
                if signature is None:
                    previous_signature = None
                    stable_since = None
                    status = "Show both hands clearly (one Left and one Right)."
                elif previous_signature is None:
                    stable_since = now
                    status = "Both hands detected; hold them steady."
                elif (
                    landmark_rms_movement(previous_signature, signature)
                    > MAX_LANDMARK_RMS_MOVEMENT
                ):
                    stable_since = now
                    status = "Movement detected; hold both hands steady."
                else:
                    remaining = STABILITY_SECONDS - (now - stable_since)
                    if remaining <= 0:
                        captured_hands = deepcopy(hands_data)
                        captured = True
                        status = "Captured one sample; evaluating four variants."
                        print("Captured one stable two-hand landmark sample.")
                        report_variants(model, captured_hands)
                    else:
                        status = f"Hold steady - capture in {remaining:.1f}s"

                previous_signature = signature

            cv2.putText(
                frame,
                status,
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 255) if timed_out else (0, 255, 0),
                2
            )
            cv2.imshow("SignBridge - Input Variant Diagnostics", frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q")):
                break
            if timed_out:
                cv2.waitKey(1500)
                break

    finally:
        try:
            if tracker is not None:
                tracker.close()
        finally:
            try:
                cap.release()
            finally:
                cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
