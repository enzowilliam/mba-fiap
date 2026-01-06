import cv2
import numpy as np
from typing import Optional, Tuple, Generator
from pathlib import Path


class VideoReader:
    """Read frames from video file."""

    def __init__(self, video_path: str):
        self.video_path = video_path
        self.cap = cv2.VideoCapture(video_path)

        if not self.cap.isOpened():
            raise ValueError(f"Cannot open video file: {video_path}")

        self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.duration = self.total_frames / self.fps if self.fps > 0 else 0

    def get_info(self) -> dict:
        """Get video metadata."""
        return {
            "filename": Path(self.video_path).name,
            "total_frames": self.total_frames,
            "fps": self.fps,
            "width": self.width,
            "height": self.height,
            "duration_seconds": self.duration
        }

    def read_frame(self, frame_idx: int) -> Optional[np.ndarray]:
        """Read a specific frame by index."""
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = self.cap.read()
        return frame if ret else None

    def iterate_frames(self, skip: int = 1) -> Generator[Tuple[int, np.ndarray], None, None]:
        """Iterate through frames with optional skip."""
        frame_idx = 0
        while True:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ret, frame = self.cap.read()
            if not ret:
                break
            yield frame_idx, frame
            frame_idx += skip

    def release(self):
        """Release video capture."""
        if self.cap:
            self.cap.release()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.release()


class VideoWriter:
    """Write annotated frames to output video."""

    def __init__(self, output_path: str, fps: float, width: int, height: int):
        self.output_path = output_path
        self.fps = fps
        self.width = width
        self.height = height

        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        self.writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

        if not self.writer.isOpened():
            raise ValueError(f"Cannot create video writer: {output_path}")

    def write_frame(self, frame: np.ndarray):
        """Write a frame to output video."""
        self.writer.write(frame)

    def release(self):
        """Release video writer."""
        if self.writer:
            self.writer.release()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.release()


def draw_face_box(frame: np.ndarray, bbox: list, face_id: int,
                  color: Tuple[int, int, int] = (0, 255, 0)) -> np.ndarray:
    """Draw bounding box around face."""
    x, y, w, h = bbox
    cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
    cv2.putText(frame, f"Face {face_id}", (x, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    return frame


def draw_emotion(frame: np.ndarray, bbox: list, emotion: str,
                 confidence: float) -> np.ndarray:
    """Draw emotion label below face box."""
    x, y, w, h = bbox
    label = f"{emotion}: {confidence:.1%}"
    cv2.putText(frame, label, (x, y + h + 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 2)
    return frame


def draw_activity(frame: np.ndarray, activity: str,
                  position: Tuple[int, int] = (10, 30)) -> np.ndarray:
    """Draw activity label on frame."""
    cv2.putText(frame, f"Activity: {activity}", position,
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    return frame


def draw_anomaly_indicator(frame: np.ndarray, anomaly_type: str,
                           position: Tuple[int, int] = (10, 60)) -> np.ndarray:
    """Draw anomaly indicator on frame."""
    cv2.putText(frame, f"ANOMALY: {anomaly_type}", position,
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    return frame


def draw_pose_landmarks(frame: np.ndarray, landmarks: list,
                        connections: list = None) -> np.ndarray:
    """Draw pose landmarks on frame."""
    for landmark in landmarks:
        if landmark.get('visibility', 1.0) > 0.5:
            x = int(landmark['x'] * frame.shape[1])
            y = int(landmark['y'] * frame.shape[0])
            cv2.circle(frame, (x, y), 5, (0, 255, 0), -1)
    return frame


def save_analyzed_frames(input_path: str, output_dir: str, frame_results: list, frame_skip: int) -> str:
    """Save individual analyzed frames to a folder."""
    import os
    frames_dir = os.path.join(output_dir, "frames")
    os.makedirs(frames_dir, exist_ok=True)

    results_by_frame = {fr["frame_number"]: fr for fr in frame_results}

    with VideoReader(input_path) as reader:
        for frame_num in results_by_frame.keys():
            frame = reader.read_frame(frame_num)
            if frame is None:
                continue

            result = results_by_frame[frame_num]

            for face, emotion_data in zip(
                    result.get("faces", []), result.get("emotions", [])):
                frame = draw_face_box(frame, face["bbox"], face["id"])
                if emotion_data:
                    emotion = emotion_data.get("emotion", "unknown")
                    confidence = emotion_data.get("confidence", 0)
                    frame = draw_emotion(frame, face["bbox"], emotion, confidence)

            activities = result.get("activities", [])
            if activities:
                frame = draw_activity(frame, activities[0])

            time_sec = frame_num / reader.fps
            label = f"Frame: {frame_num} | Time: {time_sec:.1f}s"
            cv2.putText(frame, label, (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

            output_path = os.path.join(frames_dir, f"frame_{frame_num:06d}.jpg")
            cv2.imwrite(output_path, frame)

    return frames_dir


def save_annotated_video(input_path: str, output_path: str, frame_results: list, frame_skip: int):
    """Save video with annotations overlaid."""
    results_by_frame = {fr["frame_number"]: fr for fr in frame_results}

    with VideoReader(input_path) as reader:
        with VideoWriter(output_path, reader.fps, reader.width, reader.height) as writer:
            frame_idx = 0
            last_result = None

            while True:
                frame = reader.read_frame(frame_idx)
                if frame is None:
                    break

                analyzed_frame = (frame_idx // frame_skip) * frame_skip
                result = results_by_frame.get(analyzed_frame, last_result)

                if result:
                    last_result = result
                    for face, emotion_data in zip(
                            result.get("faces", []), result.get("emotions", [])):
                        frame = draw_face_box(frame, face["bbox"], face["id"])
                        if emotion_data:
                            emotion = emotion_data.get("emotion", "unknown")
                            confidence = emotion_data.get("confidence", 0)
                            frame = draw_emotion(frame, face["bbox"],
                                                 emotion, confidence)

                    activities = result.get("activities", [])
                    if activities:
                        frame = draw_activity(frame, activities[0])

                    anomalies = result.get("anomalies", [])
                    if anomalies:
                        frame = draw_anomaly_indicator(frame, anomalies[0].get("type", "anomaly"))

                writer.write_frame(frame)
                frame_idx += 1
