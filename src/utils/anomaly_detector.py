from typing import List, Dict, Optional, Tuple
import numpy as np


class AnomalyDetector:
    """
    Detect anomalies in video analysis data.

    Anomalies include:
    - Sudden emotion changes
    - Abrupt movement patterns
    - Unusual poses
    - Face appearing/disappearing suddenly
    """

    def __init__(self,
                 emotion_change_threshold: int = 2,
                 movement_threshold: float = 0.3,
                 min_history_length: int = 3):
        """
        Initialize anomaly detector.

        Args:
            emotion_change_threshold: Number of frames to consider for sudden emotion change
            movement_threshold: Relative movement threshold (fraction of frame size)
            min_history_length: Minimum history needed to detect anomalies
        """
        self.emotion_change_threshold = emotion_change_threshold
        self.movement_threshold = movement_threshold
        self.min_history_length = min_history_length

        # Track history
        self.emotion_history: Dict[int, List[str]] = {}
        self.position_history: Dict[int, List[List[int]]] = {}
        self.face_presence: Dict[int, List[bool]] = {}

    def reset(self):
        """Reset all history."""
        self.emotion_history.clear()
        self.position_history.clear()
        self.face_presence.clear()

    def update_face_data(self, frame_idx: int, face_id: int,
                         bbox: List[int], emotion: str) -> List[Dict]:
        """
        Update tracking data and detect anomalies for a face.

        Returns list of detected anomalies.
        """
        anomalies = []

        # Initialize history if needed
        if face_id not in self.emotion_history:
            self.emotion_history[face_id] = []
            self.position_history[face_id] = []

        # Update emotion history
        self.emotion_history[face_id].append(emotion)

        # Update position history (center of bbox)
        center = [bbox[0] + bbox[2] // 2, bbox[1] + bbox[3] // 2]
        self.position_history[face_id].append(center)

        # Check for emotion anomalies
        emotion_anomaly = self._check_emotion_anomaly(face_id, frame_idx)
        if emotion_anomaly:
            anomalies.append(emotion_anomaly)

        # Check for movement anomalies
        movement_anomaly = self._check_movement_anomaly(face_id, frame_idx, bbox)
        if movement_anomaly:
            anomalies.append(movement_anomaly)

        return anomalies

    def _check_emotion_anomaly(self, face_id: int, frame_idx: int) -> Optional[Dict]:
        """Check for sudden emotion changes."""
        history = self.emotion_history.get(face_id, [])

        if len(history) < self.min_history_length:
            return None

        # Get recent emotions
        recent = history[-self.emotion_change_threshold:]

        # Define emotion groups (similar emotions)
        positive = {'happy', 'surprise'}
        negative = {'angry', 'sad', 'fear', 'disgust'}

        def get_group(emotion: str) -> str:
            emotion = emotion.lower()
            if emotion in positive:
                return 'positive'
            elif emotion in negative:
                return 'negative'
            return 'neutral'

        # Check if there's a sudden shift between positive and negative
        if len(recent) >= 2:
            groups = [get_group(e) for e in recent]

            # Detect positive <-> negative shift
            if 'positive' in groups and 'negative' in groups:
                return {
                    "frame": frame_idx,
                    "type": "sudden_emotion_change",
                    "description": f"Face {face_id}: rapid emotion shift detected ({' -> '.join(recent[-3:])})",
                    "severity": "medium"
                }

        return None

    def _check_movement_anomaly(self, face_id: int, frame_idx: int,
                                bbox: List[int]) -> Optional[Dict]:
        """Check for abrupt movement patterns."""
        history = self.position_history.get(face_id, [])

        if len(history) < self.min_history_length:
            return None

        # Calculate velocity (change in position)
        recent_positions = history[-3:]
        if len(recent_positions) < 2:
            return None

        velocities = []
        for i in range(1, len(recent_positions)):
            dx = recent_positions[i][0] - recent_positions[i-1][0]
            dy = recent_positions[i][1] - recent_positions[i-1][1]
            velocity = np.sqrt(dx**2 + dy**2)
            velocities.append(velocity)

        if len(velocities) < 2:
            return None

        # Check for sudden acceleration
        avg_velocity = np.mean(velocities[:-1]) if len(velocities) > 1 else velocities[0]
        current_velocity = velocities[-1]

        # Use bbox size as reference
        bbox_size = max(bbox[2], bbox[3])
        relative_velocity = current_velocity / bbox_size if bbox_size > 0 else 0

        if relative_velocity > self.movement_threshold:
            return {
                "frame": frame_idx,
                "type": "sudden_movement",
                "description": f"Face {face_id}: abrupt movement detected (velocity: {relative_velocity:.2f})",
                "severity": "medium"
            }

        # Check for acceleration spike
        if avg_velocity > 0 and current_velocity > avg_velocity * 3:
            return {
                "frame": frame_idx,
                "type": "sudden_acceleration",
                "description": f"Face {face_id}: sudden acceleration detected",
                "severity": "high"
            }

        return None

    def check_pose_anomaly(self, frame_idx: int, landmarks: List[Dict],
                           frame_width: int, frame_height: int) -> Optional[Dict]:
        """
        Check for unusual poses based on body landmarks.

        Args:
            landmarks: List of pose landmarks with x, y, visibility
            frame_width: Width of the frame
            frame_height: Height of the frame
        """
        if not landmarks or len(landmarks) < 15:
            return None

        # Check for unusual body angles
        # MediaPipe pose indices: 11=left_shoulder, 12=right_shoulder,
        # 23=left_hip, 24=right_hip

        try:
            left_shoulder = landmarks[11]
            right_shoulder = landmarks[12]
            left_hip = landmarks[23]
            right_hip = landmarks[24]

            # Check if landmarks are visible
            landmarks_to_check = [left_shoulder, right_shoulder, left_hip, right_hip]
            if any(lm.get('visibility', 0) < 0.5 for lm in landmarks_to_check):
                return None

            # Calculate shoulder angle
            shoulder_dx = right_shoulder['x'] - left_shoulder['x']
            shoulder_dy = right_shoulder['y'] - left_shoulder['y']
            shoulder_angle = np.degrees(np.arctan2(shoulder_dy, shoulder_dx))

            # Calculate hip angle
            hip_dx = right_hip['x'] - left_hip['x']
            hip_dy = right_hip['y'] - left_hip['y']
            hip_angle = np.degrees(np.arctan2(hip_dy, hip_dx))

            # Check for unusual tilt
            if abs(shoulder_angle) > 30:
                return {
                    "frame": frame_idx,
                    "type": "unusual_pose",
                    "description": f"Unusual shoulder tilt detected: {shoulder_angle:.1f}°",
                    "severity": "low"
                }

            # Check for torso twist (significant difference between shoulder and hip angles)
            angle_diff = abs(shoulder_angle - hip_angle)
            if angle_diff > 25:
                return {
                    "frame": frame_idx,
                    "type": "unusual_pose",
                    "description": f"Unusual torso twist detected: {angle_diff:.1f}°",
                    "severity": "low"
                }

        except (IndexError, KeyError):
            pass

        return None

    def check_face_appearance(self, frame_idx: int, current_faces: List[int],
                              previous_faces: List[int]) -> List[Dict]:
        """Check for faces appearing/disappearing suddenly."""
        anomalies = []

        current_set = set(current_faces)
        previous_set = set(previous_faces)

        # New faces appearing
        new_faces = current_set - previous_set
        for face_id in new_faces:
            if face_id in self.face_presence and len(self.face_presence[face_id]) > 5:
                # Face was absent for a while and reappeared
                anomalies.append({
                    "frame": frame_idx,
                    "type": "face_reappearance",
                    "description": f"Face {face_id} reappeared after absence",
                    "severity": "low"
                })

        # Faces disappearing
        disappeared = previous_set - current_set
        for face_id in disappeared:
            if face_id in self.position_history and len(self.position_history[face_id]) > 10:
                # Face was tracked for a while and suddenly disappeared
                anomalies.append({
                    "frame": frame_idx,
                    "type": "face_disappearance",
                    "description": f"Face {face_id} suddenly disappeared",
                    "severity": "low"
                })

        return anomalies


def calculate_activity_from_pose(landmarks: List[Dict],
                                 previous_landmarks: Optional[List[Dict]] = None) -> Tuple[str, float]:
    """
    Classify activity based on pose landmarks.

    Returns (activity_name, confidence)
    """
    if not landmarks or len(landmarks) < 25:
        return "unknown", 0.0

    try:
        # Key landmarks
        left_shoulder = landmarks[11]
        right_shoulder = landmarks[12]
        left_hip = landmarks[23]
        right_hip = landmarks[24]
        left_knee = landmarks[25]
        right_knee = landmarks[26]
        left_wrist = landmarks[15]
        right_wrist = landmarks[16]

        # Check visibility of lower body
        lower_body_parts = [left_hip, right_hip, left_knee, right_knee]
        lower_body_visible = all(lm.get('visibility', 0) > 0.5 for lm in lower_body_parts)

        # Calculate body metrics
        shoulder_y = (left_shoulder['y'] + right_shoulder['y']) / 2

        # Gesturing: arms raised (can be detected even if sitting or legs not visible)
        wrist_y = min(left_wrist.get('y', 1), right_wrist.get('y', 1))
        if wrist_y < shoulder_y:
            return "gesturing", 0.7

        if not lower_body_visible:
            # If only upper body is visible, we can't be sure about sitting/standing
            # But we can return a generic state or try to infer from face/shoulders
            return "upper_body_visible", 0.5

        hip_y = (left_hip['y'] + right_hip['y']) / 2
        knee_y = (left_knee['y'] + right_knee['y']) / 2

        # Sitting: hips and knees at similar height
        hip_knee_diff = abs(hip_y - knee_y)
        if hip_knee_diff < 0.1:
            return "sitting", 0.8

        # Standing: vertical alignment
        if shoulder_y < hip_y < knee_y:
            # Check for movement if previous landmarks available
            if previous_landmarks and len(previous_landmarks) >= 28:
                prev_hip_x = (previous_landmarks[23]['x'] + previous_landmarks[24]['x']) / 2
                curr_hip_x = (left_hip['x'] + right_hip['x']) / 2
                movement = abs(curr_hip_x - prev_hip_x)

                if movement > 0.02:
                    return "walking", 0.7

            return "standing", 0.8

        return "standing", 0.5

    except (IndexError, KeyError):
        return "unknown", 0.0
