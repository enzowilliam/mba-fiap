from typing import List, Dict, Any, Optional
from typing_extensions import TypedDict


class FaceData(TypedDict):
    """Data structure for detected face."""
    id: int
    bbox: List[int]  # [x, y, width, height]
    confidence: float


class EmotionData(TypedDict):
    """Data structure for emotion analysis result."""
    face_id: int
    emotion: str
    confidence: float
    all_emotions: Dict[str, float]


class ActivityData(TypedDict):
    """Data structure for detected activity."""
    activity: str
    confidence: float
    keypoints: Optional[List[Dict]]


class AnomalyData(TypedDict):
    """Data structure for detected anomaly."""
    frame: int
    type: str
    description: str
    severity: str


class AnalysisState(TypedDict, total=False):
    """Main state for the video analysis pipeline."""
    video_path: str
    output_path: str
    frame_skip: int
    video_info: Dict[str, Any]
    current_frame_idx: int
    total_frames: int
    frame_data: Any
    frame_rgb: Any
    faces: List[FaceData]
    emotions: List[EmotionData]
    activities: List[ActivityData]
    current_anomalies: List[AnomalyData]
    all_frame_results: List[Dict]
    all_anomalies: List[AnomalyData]
    emotion_history: Dict[int, List[str]]
    position_history: Dict[int, List[List[int]]]
    summary: Dict[str, Any]
    is_complete: bool
    error: Optional[str]
