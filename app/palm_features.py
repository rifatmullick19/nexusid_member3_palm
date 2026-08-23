import cv2
import numpy as np
import mediapipe as mp

mp_hands = mp.solutions.hands


def extract_features_from_bgr(image_bgr: np.ndarray):
    """Detect one hand and return normalized landmark/geometric features."""
    if image_bgr is None or image_bgr.size == 0:
        return None

    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

    with mp_hands.Hands(
        static_image_mode=True,
        max_num_hands=1,
        min_detection_confidence=0.55,
        min_tracking_confidence=0.55,
    ) as hands:
        result = hands.process(rgb)

    if not result.multi_hand_landmarks:
        return None

    hand = result.multi_hand_landmarks[0]

    pts = np.array(
        [[lm.x, lm.y, lm.z] for lm in hand.landmark],
        dtype=np.float32
    )

    # Wrist is the origin.
    pts = pts - pts[0]

    # Normalize for camera distance/hand size.
    scale = np.linalg.norm(pts[9])
    if scale < 1e-6:
        return None
    pts = pts / scale

    coords = pts.flatten()

    # Extra geometric measurements.
    pairs = [
        (0, 5), (0, 9), (0, 13), (0, 17),
        (5, 9), (9, 13), (13, 17), (5, 17),
        (4, 8), (8, 12), (12, 16), (16, 20),
        (5, 8), (9, 12), (13, 16), (17, 20),
    ]

    distances = np.array(
        [np.linalg.norm(pts[a] - pts[b]) for a, b in pairs],
        dtype=np.float32
    )

    return np.concatenate([coords, distances]).astype(np.float32)


def detect_hand(image_bgr: np.ndarray):
    return extract_features_from_bgr(image_bgr) is not None
