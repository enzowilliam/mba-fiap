"""Component detection module using YOLOv8."""

from .component import Component, DataFlow, DetectionResult, TrustBoundary
from .yolo_detector import YOLODetector

__all__ = ["Component", "DetectionResult", "DataFlow", "TrustBoundary", "YOLODetector"]
