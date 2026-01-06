import os
from typing import Dict, Any, List

import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from ..state import AnalysisState, ActivityData, AnomalyData
from ..utils.anomaly_detector import AnomalyDetector, calculate_activity_from_pose


# Global pose detector and anomaly detector
_pose_detector = None
_anomaly_detector: AnomalyDetector = None
_previous_landmarks: List[Dict] = None
_previous_face_positions: Dict[int, List[int]] = {}


def get_pose_detector():
    """Get or initialize MediaPipe pose detector."""
    global _pose_detector
    if _pose_detector is None:
        try:
            model_path = 'models/pose_landmarker_lite.task'
            if os.path.exists(model_path):
                base_options = python.BaseOptions(model_asset_path=model_path)
                options = vision.PoseLandmarkerOptions(
                    base_options=base_options,
                    output_segmentation_masks=False)
                _pose_detector = vision.PoseLandmarker.create_from_options(options)
            else:
                print(f"Warning: Model file not found at {model_path}")
                _pose_detector = None
        except Exception as e:
            print(f"Warning: Could not initialize pose detector: {e}")
            _pose_detector = None
    return _pose_detector


def get_anomaly_detector() -> AnomalyDetector:
    """Get or initialize anomaly detector singleton."""
    global _anomaly_detector
    if _anomaly_detector is None:
        _anomaly_detector = AnomalyDetector()
    return _anomaly_detector


def reset_activity_detector():
    """Reset activity detector for new video."""
    global _anomaly_detector, _previous_landmarks, _previous_face_positions
    _anomaly_detector = AnomalyDetector()
    _previous_landmarks = None
    _previous_face_positions = {}


def infer_activity_from_faces(faces: List[Dict], frame_height: int) -> tuple:
    """Infer activity based on face positions and movement."""
    if not faces:
        return "sem_pessoa", 0.5

    activities_detected = []

    for face in faces:
        face_id = face["id"]
        bbox = face["bbox"]
        x, y, w, h = bbox
        face_center_y = y + h // 2
        face_center_x = x + w // 2

        # Check vertical position (relative to frame)
        relative_y = face_center_y / frame_height

        # Check movement
        if face_id in _previous_face_positions:
            prev_x, prev_y = _previous_face_positions[face_id]
            movement = ((face_center_x - prev_x)**2 + (face_center_y - prev_y)**2)**0.5

            if movement > 50:  # Significant movement
                activities_detected.append("em_movimento")
            elif relative_y < 0.4:  # Face in upper part - likely standing
                activities_detected.append("em_pe")
            elif relative_y > 0.5:  # Face in lower part - likely sitting
                activities_detected.append("sentado")
            else:
                activities_detected.append("parado")
        else:
            # First time seeing this face
            if relative_y < 0.4:
                activities_detected.append("em_pe")
            elif relative_y > 0.5:
                activities_detected.append("sentado")
            else:
                activities_detected.append("parado")

        # Update position history
        _previous_face_positions[face_id] = [face_center_x, face_center_y]

    # Return most common activity
    if activities_detected:
        most_common = max(set(activities_detected), key=activities_detected.count)
        confidence = activities_detected.count(most_common) / len(activities_detected)
        return most_common, confidence

    return "pessoa_detectada", 0.5


def landmarks_to_list(landmarks, width: int, height: int) -> List[Dict]:
    """Convert MediaPipe landmarks to list of dicts."""
    result = []
    # Handle both legacy (NormalizedLandmarkList) and new API (list of NormalizedLandmark)
    iterable = landmarks.landmark if hasattr(landmarks, 'landmark') else landmarks

    for lm in iterable:
        result.append({
            'x': lm.x,
            'y': lm.y,
            'z': lm.z,
            'visibility': getattr(lm, 'visibility', 1.0)  # New API default
        })
    return result


def detect_activities_node(state: AnalysisState) -> Dict[str, Any]:
    """
    LangGraph node: Detect activities and anomalies in current frame.

    This node:
    1. Detects body pose using MediaPipe
    2. Classifies activity based on pose
    3. Detects anomalies (movement, emotion changes, unusual poses)
    4. Accumulates frame results

    Returns partial state update.
    """
    global _previous_landmarks

    frame = state.get("frame_data")
    frame_rgb = state.get("frame_rgb")
    faces = state.get("faces", [])
    emotions = state.get("emotions", [])
    current_frame_idx = state.get("current_frame_idx", 0)
    frame_skip = state.get("frame_skip", 5)

    # Calculate actual frame number (before increment in frame_extractor)
    actual_frame = current_frame_idx - frame_skip

    if frame is None:
        return {
            "activities": [],
            "current_anomalies": [],
        }

    activities_list: List[ActivityData] = []
    anomalies_list: List[AnomalyData] = []

    # Get anomaly detector
    anomaly_detector = get_anomaly_detector()

    # Detect pose with MediaPipe
    landmarks_list = None
    if frame_rgb is not None:
        pose_detector = get_pose_detector()
        if pose_detector is not None:
            try:
                image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
                detection_result = pose_detector.detect(image)

                if detection_result.pose_landmarks:
                    # Take the first person detected
                    landmarks = detection_result.pose_landmarks[0]
                    height, width = frame.shape[:2]
                    landmarks_list = landmarks_to_list(landmarks, width, height)

                if landmarks_list:
                    # Classify activity based on pose
                    activity, confidence = calculate_activity_from_pose(
                        landmarks_list,
                        _previous_landmarks
                    )

                    activities_list.append({
                        "activity": activity,
                        "confidence": confidence,
                        "keypoints": landmarks_list
                    })

                    # Check for pose anomalies
                    pose_anomaly = anomaly_detector.check_pose_anomaly(
                        actual_frame,
                        landmarks_list,
                        width,
                        height
                    )
                    if pose_anomaly:
                        anomalies_list.append(pose_anomaly)

                    _previous_landmarks = landmarks_list
            except Exception as e:
                # Silently fail and continue without pose detection
                print(f"Pose detection error: {e}")
                pass

    # If no pose detected or only generic activities, infer activity from face positions
    use_fallback = False
    if not activities_list:
        use_fallback = True
    elif all(a["activity"] in ["unknown", "upper_body_visible"] for a in activities_list):
        use_fallback = True
        activities_list = []  # Clear generic results to replace with face-based inference

    if use_fallback:
        frame_height = frame.shape[0] if frame is not None else 720
        activity, confidence = infer_activity_from_faces(faces, frame_height)
        activities_list.append({
            "activity": activity,
            "confidence": confidence,
            "keypoints": None
        })

    # Update face tracking and check for face-related anomalies
    for face, emotion_data in zip(faces, emotions):
        face_anomalies = anomaly_detector.update_face_data(
            actual_frame,
            face["id"],
            face["bbox"],
            emotion_data.get("emotion", "neutral") if emotion_data else "neutral"
        )
        anomalies_list.extend(face_anomalies)

    # Check for face appearance/disappearance anomalies
    current_face_ids = [f["id"] for f in faces]
    emotion_history = state.get("emotion_history", {})
    previous_face_ids = list(emotion_history.keys()) if emotion_history else []

    appearance_anomalies = anomaly_detector.check_face_appearance(
        actual_frame,
        current_face_ids,
        previous_face_ids
    )
    anomalies_list.extend(appearance_anomalies)

    # Build frame result for accumulation
    frame_result = {
        "frame_number": actual_frame,
        "faces": faces,
        "emotions": emotions,
        "activities": [a["activity"] for a in activities_list],
        "anomalies": anomalies_list
    }

    # Accumulate results
    all_frame_results = state.get("all_frame_results", [])
    all_frame_results.append(frame_result)

    all_anomalies = state.get("all_anomalies", [])
    all_anomalies.extend(anomalies_list)

    # Update emotion history for tracking
    updated_emotion_history = dict(emotion_history)
    for emotion_data in emotions:
        face_id = emotion_data["face_id"]
        emotion = emotion_data["emotion"]
        if face_id not in updated_emotion_history:
            updated_emotion_history[face_id] = []
        updated_emotion_history[face_id].append(emotion)

    return {
        "activities": activities_list,
        "current_anomalies": anomalies_list,
        "all_frame_results": all_frame_results,
        "all_anomalies": all_anomalies,
        "emotion_history": updated_emotion_history,
    }
