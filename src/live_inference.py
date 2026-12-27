
import cv2
import joblib
import time
import traceback

from pathlib import Path
from src.hand_tracking import HandTracker
from src.prediction_stabilizer import PredictionStabilizer
from src.signspeak_adapter import build_signspeak_input


PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "signspeak_model.joblib"


def main():
    cap = None
    tracker = None
    exit_code = 0

    try:
        print("Loading SignSpeak model...")
        try:
            model = joblib.load(MODEL_PATH)
        except Exception as exc:
            raise RuntimeError(
                f"Could not load SignSpeak model from {MODEL_PATH}: {exc}"
            ) from exc
        print("Model loaded successfully.")

        try:
            cap = cv2.VideoCapture(0)
            if not cap.isOpened():
                raise RuntimeError("Could not access webcam.")
        except Exception as exc:
            raise RuntimeError(f"Could not initialize webcam: {exc}") from exc

        try:
            tracker = HandTracker()
        except Exception as exc:
            raise RuntimeError(f"Could not initialize hand tracker: {exc}") from exc

        prediction_stabilizer = PredictionStabilizer()
        previous_time = time.time()

        print("SignBridge live inference started.")
        print("Show your hand to the camera.")
        print("Press Q to quit.")

        while True:

            success, frame = cap.read()

            if not success:
                raise RuntimeError("Failed to capture frame from webcam.")

            # Mirror webcam
            frame = cv2.flip(frame, 1)

            timestamp_ms = time.monotonic_ns() // 1_000_000

            # Detect hands
            result = tracker.detect_hands(frame, timestamp_ms)

            # Extract raw landmarks
            hands_data = tracker.extract_landmarks(result)

            raw_prediction = None
            raw_confidence = 0.0
            stable_prediction = None

            # Run inference only when a hand is detected
            if hands_data:

                # Convert landmarks into 126 model features
                X = build_signspeak_input(hands_data)

                # Predict letter
                probabilities = model.predict_proba(X)[0]

                predicted_index = probabilities.argmax()

                raw_prediction = str(model.classes_[predicted_index])

                raw_confidence = float(probabilities[predicted_index])

                stable_prediction = prediction_stabilizer.update(
                    raw_prediction,
                    raw_confidence
                )
            else:
                prediction_stabilizer.reset()

            # Draw hand landmarks
            frame = tracker.draw_landmarks(frame, result)

            # Display stabilized prediction and raw classifier output
            cv2.putText(
                frame,
                f"Prediction: {stable_prediction or 'Stabilizing...'}",
                (10, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2
            )

            cv2.putText(
                frame,
                f"Raw prediction: {raw_prediction or '--'}",
                (10, 80),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 0),
                2
            )

            cv2.putText(
                frame,
                f"Raw confidence: {raw_confidence * 100:.1f}%",
                (10, 110),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 0),
                2
            )

            # Display hand count
            cv2.putText(
                frame,
                f"Hands: {len(hands_data)}",
                (10, 140),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

            # Calculate FPS
            current_time = time.time()

            fps = 1 / max(current_time - previous_time, 1e-6)

            previous_time = current_time

            cv2.putText(
                frame,
                f"FPS: {int(fps)}",
                (10, 170),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 255),
                2
            )

            cv2.imshow("SignBridge - Live Sign Recognition", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    except Exception as exc:
        print(f"SignBridge live inference failed: {exc}")
        traceback.print_exc()
        exit_code = 1
    finally:
        if tracker is not None:
            try:
                tracker.close()
            except Exception as exc:
                print(f"Failed to close hand tracker: {exc}")
                traceback.print_exc()
                exit_code = 1
        if cap is not None:
            try:
                cap.release()
            except Exception as exc:
                print(f"Failed to release webcam: {exc}")
                traceback.print_exc()
                exit_code = 1
        try:
            cv2.destroyAllWindows()
        except Exception as exc:
            print(f"Failed to close OpenCV windows: {exc}")
            traceback.print_exc()
            exit_code = 1
        print("SignBridge inference stopped.")

    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
