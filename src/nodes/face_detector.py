"""
Face detection node for LangGraph pipeline.
Uses RetinaFace (via DeepFace) for better accuracy, with Haar Cascade fallback.
"""

import cv2
import numpy as np
from typing import Dict, Any, List
from ..state import AnalysisState, FaceData


# Try to use RetinaFace for better detection
try:
    from retinaface import RetinaFace
    RETINAFACE_AVAILABLE = True
except ImportError:
    RETINAFACE_AVAILABLE = False

# Load Haar Cascade classifier as fallback
_face_cascade: cv2.CascadeClassifier = None


def get_face_cascade() -> cv2.CascadeClassifier:
    """Get or initialize face cascade classifier."""
    global _face_cascade
    if _face_cascade is None:
        cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        _face_cascade = cv2.CascadeClassifier(cascade_path)
    return _face_cascade


def detect_faces_retinaface(frame: np.ndarray, min_face_size: int = 50) -> List[List[int]]:
    """
    Detect faces using RetinaFace (more accurate).
    Returns list of [x, y, w, h] bounding boxes.
    """
    if not RETINAFACE_AVAILABLE:
        return []

    try:
        # RetinaFace expects RGB
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        faces = RetinaFace.detect_faces(frame_rgb)

        if not isinstance(faces, dict):
            return []

        boxes = []
        for key, face_data in faces.items():
            facial_area = face_data.get("facial_area", [])
            if len(facial_area) == 4:
                x1, y1, x2, y2 = facial_area
                w = x2 - x1
                h = y2 - y1

                # Filter small faces (likely false positives from background)
                if w >= min_face_size and h >= min_face_size:
                    boxes.append([int(x1), int(y1), int(w), int(h)])

        return boxes
    except Exception:
        return []


def detect_faces_haar(frame: np.ndarray, min_face_size: int = 50) -> List[List[int]]:
    """
    Detect faces using Haar Cascade (fallback).
    Returns list of [x, y, w, h] bounding boxes.
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    face_cascade = get_face_cascade()

    detections = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(min_face_size, min_face_size),
        flags=cv2.CASCADE_SCALE_IMAGE
    )

    return [list(map(int, det)) for det in detections]


class FaceTracker:
    """Simple face tracker using IoU matching."""

    def __init__(self, iou_threshold: float = 0.3):
        self.iou_threshold = iou_threshold
        self.next_id = 0
        self.previous_faces: List[Dict] = []

    def _calculate_iou(self, box1: List[int], box2: List[int]) -> float:
        """Calculate Intersection over Union between two boxes."""
        x1, y1, w1, h1 = box1
        x2, y2, w2, h2 = box2

        # Calculate intersection
        xi1 = max(x1, x2)
        yi1 = max(y1, y2)
        xi2 = min(x1 + w1, x2 + w2)
        yi2 = min(y1 + h1, y2 + h2)

        if xi2 <= xi1 or yi2 <= yi1:
            return 0.0

        intersection = (xi2 - xi1) * (yi2 - yi1)
        area1 = w1 * h1
        area2 = w2 * h2
        union = area1 + area2 - intersection

        return intersection / union if union > 0 else 0.0

    def track(self, current_boxes: List[List[int]]) -> List[FaceData]:
        """
        Track faces across frames using IoU matching.

        Returns list of FaceData with consistent IDs.
        """
        tracked_faces: List[FaceData] = []
        used_previous = set()

        for box in current_boxes:
            best_iou = 0.0
            best_match_id = None

            # Find best matching previous face
            for i, prev_face in enumerate(self.previous_faces):
                if i in used_previous:
                    continue

                iou = self._calculate_iou(box, prev_face["bbox"])
                if iou > best_iou and iou >= self.iou_threshold:
                    best_iou = iou
                    best_match_id = prev_face["id"]
                    used_previous.add(i)

            # Assign ID
            if best_match_id is not None:
                face_id = best_match_id
            else:
                face_id = self.next_id
                self.next_id += 1

            tracked_faces.append({
                "id": face_id,
                "bbox": box,
                "confidence": 1.0  # Haar cascade doesn't provide confidence
            })

        # Update previous faces for next frame
        self.previous_faces = [{"id": f["id"], "bbox": f["bbox"]} for f in tracked_faces]

        return tracked_faces


# Global face tracker
_face_tracker: FaceTracker = None


def get_face_tracker() -> FaceTracker:
    """Get or initialize face tracker singleton."""
    global _face_tracker
    if _face_tracker is None:
        _face_tracker = FaceTracker()
    return _face_tracker


def reset_face_tracker():
    """Reset face tracker for new video."""
    global _face_tracker
    _face_tracker = FaceTracker()


def detect_faces_node(state: AnalysisState) -> Dict[str, Any]:
    """
    LangGraph node: Detect faces in current frame.

    This node:
    1. Detects faces using RetinaFace (or Haar Cascade fallback)
    2. Filters out small faces (background photos)
    3. Tracks faces across frames
    4. Returns face bounding boxes with IDs

    Returns partial state update.
    """
    frame = state.get("frame_data")

    if frame is None:
        return {"faces": []}

    # Minimum face size relative to frame (to filter background photos)
    frame_height = frame.shape[0]
    min_face_size = max(60, frame_height // 10)  # At least 10% of frame height or 60px

    # Try RetinaFace first (better accuracy), then Haar Cascade
    if RETINAFACE_AVAILABLE:
        boxes = detect_faces_retinaface(frame, min_face_size=min_face_size)
    else:
        boxes = []

    # Fallback to Haar if RetinaFace found nothing
    if not boxes:
        boxes = detect_faces_haar(frame, min_face_size=min_face_size)

    # Track faces
    face_tracker = get_face_tracker()
    tracked_faces = face_tracker.track(boxes)

    return {
        "faces": tracked_faces
    }
