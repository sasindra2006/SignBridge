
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
WINDOW_NAME = "SignBridge - Live Sign Recognition"
PREVIEW_WIDTH = 640
PREVIEW_HEIGHT = 480
PANEL_WIDTH = 320
FONT = cv2.FONT_HERSHEY_SIMPLEX


def _put_right_aligned_text(image, text, right, y, scale, color, thickness=1):
    (text_width, _), _ = cv2.getTextSize(text, FONT, scale, thickness)
    cv2.putText(
        image,
        text,
        (right - text_width, y),
        FONT,
        scale,
        color,
        thickness,
        cv2.LINE_AA
    )


def _compose_interface(
    frame,
    camera_live,
    hands_data,
    max_hands,
    stable_prediction,
    raw_prediction,
    raw_confidence,
    confidence_threshold,
    fps
):
    frame_height, frame_width = frame.shape[:2]
    scale = min(
        PREVIEW_WIDTH / frame_width,
        PREVIEW_HEIGHT / frame_height
    )
    preview_width = max(1, int(round(frame_width * scale)))
    preview_height = max(1, int(round(frame_height * scale)))
    preview = cv2.resize(
        frame,
        (preview_width, preview_height),
        interpolation=cv2.INTER_AREA
    )

    top = (PREVIEW_HEIGHT - preview_height) // 2
    bottom = PREVIEW_HEIGHT - preview_height - top
    left = (PREVIEW_WIDTH - preview_width) // 2
    right = PREVIEW_WIDTH - preview_width - left
    preview = cv2.copyMakeBorder(
        preview,
        top,
        bottom,
        left,
        right,
        cv2.BORDER_CONSTANT,
        value=(12, 15, 20)
    )

    panel_background = (28, 32, 40)
    display = cv2.copyMakeBorder(
        preview,
        0,
        0,
        0,
        PANEL_WIDTH,
        cv2.BORDER_CONSTANT,
        value=panel_background
    )
    panel_left = PREVIEW_WIDTH
    panel_right = PREVIEW_WIDTH + PANEL_WIDTH
    muted = (160, 170, 184)
    white = (238, 241, 245)
    green = (106, 211, 151)
    amber = (70, 180, 246)
    red = (95, 95, 235)

    cv2.line(
        display,
        (panel_left, 0),
        (panel_left, PREVIEW_HEIGHT),
        (58, 65, 77),
        2
    )
    cv2.putText(
        display,
        "SIGNBRIDGE",
        (panel_left + 20, 36),
        FONT,
        0.78,
        white,
        2,
        cv2.LINE_AA
    )
    cv2.putText(
        display,
        "ISL STATIC ALPHABET",
        (panel_left + 21, 59),
        FONT,
        0.46,
        muted,
        1,
        cv2.LINE_AA
    )
    cv2.line(
        display,
        (panel_left + 18, 75),
        (panel_right - 18, 75),
        (58, 65, 77),
        1
    )

    hand_count = len(hands_data)
    hand_detected = hand_count > 0
    camera_color = green if camera_live else red
    hand_color = green if hand_detected else amber
    cv2.circle(display, (panel_left + 24, 99), 5, camera_color, -1)
    cv2.putText(
        display,
        "CAMERA",
        (panel_left + 39, 104),
        FONT,
        0.52,
        muted,
        1,
        cv2.LINE_AA
    )
    _put_right_aligned_text(
        display,
        "LIVE" if camera_live else "OFFLINE",
        panel_right - 20,
        104,
        0.55,
        camera_color,
        2
    )
    cv2.putText(
        display,
        "HAND STATUS",
        (panel_left + 20, 137),
        FONT,
        0.52,
        muted,
        1,
        cv2.LINE_AA
    )
    _put_right_aligned_text(
        display,
        "DETECTED" if hand_detected else "NOT DETECTED",
        panel_right - 20,
        137,
        0.52,
        hand_color,
        2
    )
    cv2.putText(
        display,
        "HANDS",
        (panel_left + 20, 170),
        FONT,
        0.52,
        muted,
        1,
        cv2.LINE_AA
    )
    _put_right_aligned_text(
        display,
        f"{hand_count} / {max_hands}",
        panel_right - 20,
        170,
        0.56,
        white,
        1
    )

    cv2.putText(
        display,
        "PREDICTED LETTER",
        (panel_left + 20, 204),
        FONT,
        0.55,
        muted,
        1,
        cv2.LINE_AA
    )
    card_left = panel_left + 16
    card_top = 216
    card_right = panel_right - 16
    card_bottom = 330
    cv2.rectangle(
        display,
        (card_left, card_top),
        (card_right, card_bottom),
        (40, 46, 57),
        -1
    )
    cv2.rectangle(
        display,
        (card_left, card_top),
        (card_right, card_bottom),
        (66, 75, 90),
        1
    )

    if not hand_detected:
        prediction_text = "SHOW YOUR HAND"
        prediction_scale = 0.58
        prediction_color = amber
        prediction_thickness = 1
    elif stable_prediction:
        prediction_text = stable_prediction
        prediction_scale = 3.2
        prediction_color = green
        prediction_thickness = 3
    else:
        prediction_text = "STABILIZING..."
        prediction_scale = 0.62
        prediction_color = white
        prediction_thickness = 1

    (text_width, text_height), baseline = cv2.getTextSize(
        prediction_text,
        FONT,
        prediction_scale,
        prediction_thickness
    )
    text_x = panel_left + (PANEL_WIDTH - text_width) // 2
    text_y = card_top + (
        card_bottom - card_top - text_height - baseline
    ) // 2 + text_height
    cv2.putText(
        display,
        prediction_text,
        (text_x, text_y),
        FONT,
        prediction_scale,
        prediction_color,
        prediction_thickness,
        cv2.LINE_AA
    )

    cv2.putText(
        display,
        "RAW PREDICTION",
        (panel_left + 20, 360),
        FONT,
        0.50,
        muted,
        1,
        cv2.LINE_AA
    )
    _put_right_aligned_text(
        display,
        raw_prediction or "--",
        panel_right - 20,
        360,
        0.57,
        white,
        1
    )
    confidence_color = (
        green if raw_confidence >= confidence_threshold else amber
    )
    confidence_text = (
        f"{raw_confidence * 100:.1f}%" if raw_prediction else "--"
    )
    cv2.putText(
        display,
        "RAW CONFIDENCE",
        (panel_left + 20, 389),
        FONT,
        0.50,
        muted,
        1,
        cv2.LINE_AA
    )
    _put_right_aligned_text(
        display,
        confidence_text,
        panel_right - 20,
        389,
        0.55,
        confidence_color if raw_prediction else muted,
        1
    )
    if raw_prediction and raw_confidence < confidence_threshold:
        cv2.putText(
            display,
            "LOW CONFIDENCE",
            (panel_left + 20, 416),
            FONT,
            0.43,
            amber,
            1,
            cv2.LINE_AA
        )

    cv2.putText(
        display,
        "FPS",
        (panel_left + 20, 441),
        FONT,
        0.50,
        muted,
        1,
        cv2.LINE_AA
    )
    _put_right_aligned_text(
        display,
        str(int(fps)),
        panel_right - 20,
        441,
        0.55,
        white,
        1
    )
    cv2.line(
        display,
        (panel_left + 18, 457),
        (panel_right - 18, 457),
        (58, 65, 77),
        1
    )
    cv2.putText(
        display,
        "Q   QUIT",
        (panel_left + 20, 478),
        FONT,
        0.48,
        muted,
        1,
        cv2.LINE_AA
    )

    return display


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

            # Calculate FPS
            current_time = time.time()
            fps = 1 / max(current_time - previous_time, 1e-6)
            previous_time = current_time

            display = _compose_interface(
                frame,
                cap.isOpened(),
                hands_data,
                tracker.max_hands,
                stable_prediction,
                raw_prediction,
                raw_confidence,
                prediction_stabilizer.min_confidence,
                fps
            )

            cv2.imshow(WINDOW_NAME, display)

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
