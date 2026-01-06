"""
Emotion analysis node for LangGraph pipeline.
Uses DeepFace for facial emotion recognition.
"""

import numpy as np
from typing import Dict, Any, List
from ..state import AnalysisState, EmotionData

# Try to import DeepFace
try:
    from deepface import DeepFace
    DEEPFACE_AVAILABLE = True
except ImportError:
    DEEPFACE_AVAILABLE = False
    print("Warning: DeepFace not available. Using fallback emotion detection.")


def analyze_emotion_deepface(face_img: np.ndarray) -> Dict[str, Any]:
    """
    Analyze emotion using DeepFace.

    Returns dict with dominant emotion and all emotion scores.
    """
    if not DEEPFACE_AVAILABLE:
        return {
            "dominant_emotion": "neutral",
            "emotion": {"neutral": 100.0}
        }

    try:
        # DeepFace analyze expects BGR image
        result = DeepFace.analyze(
            face_img,
            actions=['emotion'],
            enforce_detection=False,
            silent=True
        )

        # Handle both list and dict return types
        if isinstance(result, list):
            result = result[0]

        return {
            "dominant_emotion": result.get("dominant_emotion", "neutral"),
            "emotion": result.get("emotion", {"neutral": 100.0})
        }
    except Exception:
        # Return neutral on error
        return {
            "dominant_emotion": "neutral",
            "emotion": {"neutral": 100.0}
        }


def analyze_emotions_node(state: AnalysisState) -> Dict[str, Any]:
    """
    LangGraph node: Analyze emotions for detected faces.

    This node:
    1. Crops face regions from frame
    2. Analyzes emotion for each face using DeepFace
    3. Returns emotion data for all faces

    Returns partial state update.
    """
    frame = state.get("frame_data")
    faces = state.get("faces", [])

    if frame is None or not faces:
        return {"emotions": []}

    emotions_list: List[EmotionData] = []

    for face in faces:
        face_id = face["id"]
        bbox = face["bbox"]
        x, y, w, h = bbox

        # Ensure coordinates are within frame bounds
        height, width = frame.shape[:2]
        x = max(0, x)
        y = max(0, y)
        w = min(w, width - x)
        h = min(h, height - y)

        if w <= 0 or h <= 0:
            continue

        # Crop face region (use BGR for DeepFace)
        face_img = frame[y:y+h, x:x+w]

        # Skip if face region is too small
        if face_img.size == 0 or face_img.shape[0] < 20 or face_img.shape[1] < 20:
            continue

        # Analyze emotion
        emotion_result = analyze_emotion_deepface(face_img)

        dominant_emotion = emotion_result["dominant_emotion"]
        all_emotions = emotion_result["emotion"]

        # Get confidence for dominant emotion
        confidence = all_emotions.get(dominant_emotion, 0.0) / 100.0

        emotions_list.append({
            "face_id": face_id,
            "emotion": dominant_emotion,
            "confidence": confidence,
            "all_emotions": {k: v / 100.0 for k, v in all_emotions.items()}
        })

    return {
        "emotions": emotions_list
    }
