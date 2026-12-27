
import cv2
import mediapipe as mp
import time
import traceback
from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "hand_landmarker.task"


class HandTracker:
    def __init__(self, max_hands=2, detection_confidence=0.5, tracking_confidence=0.5):
        self.max_hands = max_hands
        self._last_timestamp_ms = None

        # MediaPipe Tasks API
        self.BaseOptions = mp.tasks.BaseOptions
        self.HandLandmarker = mp.tasks.vision.HandLandmarker
        self.HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
        self.RunningMode = mp.tasks.vision.RunningMode

        options = self.HandLandmarkerOptions(
            base_options=self.BaseOptions(
                model_asset_path=str(MODEL_PATH)
            ),
            running_mode=self.RunningMode.VIDEO,
            num_hands=max_hands,
            min_hand_detection_confidence=detection_confidence,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=tracking_confidence
        )

        self.detector = self.HandLandmarker.create_from_options(options)

        self.connections = mp.tasks.vision.HandLandmarksConnections.HAND_CONNECTIONS

    def detect_hands(self, frame, timestamp_ms):
        timestamp_ms = int(timestamp_ms)
        if self._last_timestamp_ms is not None and timestamp_ms <= self._last_timestamp_ms:
            timestamp_ms = self._last_timestamp_ms + 1
        self._last_timestamp_ms = timestamp_ms

        # Convert BGR (OpenCV) to RGB (MediaPipe)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_frame
        )

        result = self.detector.detect_for_video(mp_image, timestamp_ms)

        return result

    
    def extract_landmarks(self, result):
        hands_data = []

        for index, hand_landmarks in enumerate(result.hand_landmarks):

            # Identify whether this is the left or right hand
            detected_hand = result.handedness[index][0].category_name

            handedness = "Right" if detected_hand == "Left" else "Left"

            # Extract all 21 landmark coordinates
            landmarks = []

            for landmark in hand_landmarks:
                landmarks.append({
                    "x": landmark.x,
                    "y": landmark.y,
                    "z": landmark.z
                })

            hands_data.append({
                "handedness": handedness,
                "landmarks": landmarks
            })

        return hands_data

    
    def normalize_landmarks(self, landmarks):
        # Use wrist (landmark 0) as the origin
        wrist = landmarks[0]

        normalized = []

        for landmark in landmarks:
            normalized.append({
                "x": landmark["x"] - wrist["x"],
                "y": landmark["y"] - wrist["y"],
                "z": landmark["z"] - wrist["z"]
            })

        # Find the maximum absolute coordinate
        max_value = max(
            abs(value)
            for landmark in normalized
            for value in landmark.values()
        )

        # Prevent division by zero
        if max_value == 0:
            return normalized

        # Scale all coordinates
        for landmark in normalized:
            landmark["x"] /= max_value
            landmark["y"] /= max_value
            landmark["z"] /= max_value

        return normalized


    def draw_landmarks(self, frame, result):
        height, width, _ = frame.shape

        for hand_landmarks in result.hand_landmarks:
            # Draw landmark points
            for landmark in hand_landmarks:
                x = int(landmark.x * width)
                y = int(landmark.y * height)

                cv2.circle(frame, (x, y), 5, (0, 255, 0), -1)

            # Draw connections
            for connection in self.connections:
                start = hand_landmarks[connection.start]
                end = hand_landmarks[connection.end]

                start_point = (
                    int(start.x * width),
                    int(start.y * height)
                )

                end_point = (
                    int(end.x * width),
                    int(end.y * height)
                )

                cv2.line(
                    frame,
                    start_point,
                    end_point,
                    (255, 0, 0),
                    2
                )

        return frame

    def close(self):
        self.detector.close()


def main():
    cap = None
    tracker = None
    exit_code = 0
    try:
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

        previous_time = time.time()

        print("SignBridge hand tracking started.")
        print("Press Q to quit.")

        while True:
            success, frame = cap.read()

            if not success:
                raise RuntimeError("Failed to capture frame from webcam.")

            # Mirror webcam feed
            frame = cv2.flip(frame, 1)

            # MediaPipe VIDEO mode requires increasing timestamps
            timestamp_ms = time.monotonic_ns() // 1_000_000

            result = tracker.detect_hands(frame, timestamp_ms)

            hands_data = tracker.extract_landmarks(result)

            for hand in hands_data:
                normalized = tracker.normalize_landmarks(
                    hand["landmarks"]
                )

                print(
                    hand["handedness"],
                    "Landmarks:",
                    len(normalized),
                    "Wrist:",
                    normalized[0],
                    "Index fingertip:",
                    normalized[8]
                )

            frame = tracker.draw_landmarks(frame, result)

            # Calculate FPS
            current_time = time.time()
            fps = 1 / max(current_time - previous_time, 1e-6)
            previous_time = current_time

            cv2.putText(
                frame,
                f"FPS: {int(fps)}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2
            )

            hand_count = len(result.hand_landmarks)

            cv2.putText(
                frame,
                f"Hands detected: {hand_count}",
                (10, 65),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

            cv2.imshow("SignBridge - Hand Tracking", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    except Exception as exc:
        print(f"SignBridge hand tracking failed: {exc}")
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

    return exit_code

if __name__ == "__main__":
    raise SystemExit(main())
