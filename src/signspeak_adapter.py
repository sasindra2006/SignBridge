
import numpy as np


def normalize_hand(landmarks):
    """
    Normalize 21 MediaPipe hand landmarks.
    Returns 63 float32 features.
    """

    landmarks = np.array(
        [[point["x"], point["y"], point["z"]] for point in landmarks],
        dtype=np.float32
    )

    if landmarks.shape != (21, 3):
        raise ValueError(
            f"Expected (21, 3) landmarks, got {landmarks.shape}"
        )

    wrist = landmarks[0]

    centered = landmarks - wrist

    scale = np.linalg.norm(landmarks[12] - landmarks[0])

    if scale < 1e-6:
        return np.zeros(63, dtype=np.float32)

    normalized = centered / scale

    return normalized.flatten()


def build_signspeak_input(hands_data):
    """
    Build the 126-feature SignSpeak input.

    Features 0-62: Left hand
    Features 63-125: Right hand
    """

    features = np.zeros(126, dtype=np.float32)

    for hand in hands_data:

        normalized = normalize_hand(hand["landmarks"])

        if hand["handedness"] == "Left":
            features[0:63] = normalized

        elif hand["handedness"] == "Right":
            features[63:126] = normalized

    return features.reshape(1, 126)
