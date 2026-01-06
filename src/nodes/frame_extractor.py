"""
Frame extraction node for LangGraph pipeline.
Reads frames from video and updates state.
"""

import cv2
from typing import Dict, Any
from ..state import AnalysisState
from ..utils.video_utils import VideoReader


# Global video reader (initialized once)
_video_reader: VideoReader = None


def init_video_reader(video_path: str) -> VideoReader:
    """Initialize video reader singleton."""
    global _video_reader
    if _video_reader is None or _video_reader.video_path != video_path:
        if _video_reader is not None:
            _video_reader.release()
        _video_reader = VideoReader(video_path)
    return _video_reader


def extract_frame_node(state: AnalysisState) -> Dict[str, Any]:
    """
    LangGraph node: Extract the next frame from video.

    This node:
    1. Reads the current frame from video
    2. Converts to RGB for processing
    3. Updates frame index
    4. Checks if processing is complete

    Returns partial state update.
    """
    video_path = state.get("video_path", "")
    frame_skip = state.get("frame_skip", 5)
    current_idx = state.get("current_frame_idx", 0)

    # Initialize video reader and get info on first call
    video_reader = init_video_reader(video_path)

    # First frame - initialize video info
    if current_idx == 0:
        video_info = video_reader.get_info()
        total_frames = video_info["total_frames"]
    else:
        video_info = state.get("video_info", {})
        total_frames = state.get("total_frames", video_reader.total_frames)

    # Check if we've processed all frames
    if current_idx >= total_frames:
        return {
            "is_complete": True,
            "frame_data": None,
            "frame_rgb": None,
        }

    # Read the current frame
    frame = video_reader.read_frame(current_idx)

    if frame is None:
        # End of video or error
        return {
            "is_complete": True,
            "frame_data": None,
            "frame_rgb": None,
        }

    # Convert BGR to RGB for face/emotion analysis
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Calculate next frame index
    next_idx = current_idx + frame_skip

    return {
        "video_info": video_info if current_idx == 0 else state.get("video_info"),
        "total_frames": total_frames,
        "current_frame_idx": next_idx,
        "frame_data": frame,
        "frame_rgb": frame_rgb,
        "is_complete": False,
    }


def cleanup_video_reader():
    """Release video reader resources."""
    global _video_reader
    if _video_reader is not None:
        _video_reader.release()
        _video_reader = None
