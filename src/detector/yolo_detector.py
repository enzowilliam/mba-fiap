"""YOLOv8-based component detector for architecture diagrams."""

import logging
import uuid
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .component import (
    COMPONENT_NAMES,
    CLASS_ID_TO_TYPE,
    BoundingBox,
    Component,
    ComponentType,
    DataFlow,
    DetectionResult,
    TrustBoundary,
)

logger = logging.getLogger(__name__)


class YOLODetector:
    """Detects architecture components using YOLOv8 model."""

    def __init__(
        self,
        model_path: str | None = None,
        confidence_threshold: float = 0.5,
    ) -> None:
        """Initialize the detector.

        Args:
            model_path: Path to trained YOLOv8 weights. If None, uses default model.
            confidence_threshold: Minimum confidence for detections.
        """
        self.confidence_threshold = confidence_threshold
        self.model_path = model_path
        self.model = None
        self._load_model()

    def _load_model(self) -> None:
        """Load the YOLOv8 model."""
        try:
            from ultralytics import YOLO

            if self.model_path and Path(self.model_path).exists():
                logger.info(f"Loading custom model from: {self.model_path}")
                self.model = YOLO(self.model_path)
            else:
                raise FileNotFoundError(
                    f"Model not found: {self.model_path}. "
                    "Please train the model first or set MODEL_PATH in .env"
                )
        except ImportError:
            logger.error("ultralytics package not installed")
            raise
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            raise

    def detect(self, image_path: str) -> DetectionResult:
        """Detect components in an architecture diagram.

        Args:
            image_path: Path to the image file.

        Returns:
            DetectionResult containing all detected components.
        """
        logger.info(f"Analyzing image: {image_path}")

        # Validate image path
        path = Path(image_path)
        if not path.exists():
            raise FileNotFoundError(f"Image not found: {image_path}")

        # Get image dimensions
        with Image.open(image_path) as img:
            image_width, image_height = img.size

        # Run detection
        if self.model is None:
            raise RuntimeError("Model not loaded")

        results = self.model(image_path, conf=self.confidence_threshold, verbose=False)

        components: list[Component] = []
        data_flows: list[DataFlow] = []
        trust_boundaries: list[TrustBoundary] = []

        # Process detection results
        for result in results:
            boxes = result.boxes
            if boxes is None:
                continue

            for i in range(len(boxes)):
                # Get detection info
                box = boxes.xyxy[i].cpu().numpy()
                conf = float(boxes.conf[i].cpu().numpy())
                cls_id = int(boxes.cls[i].cpu().numpy())

                # Create bounding box
                bbox = BoundingBox(
                    x1=float(box[0]),
                    y1=float(box[1]),
                    x2=float(box[2]),
                    y2=float(box[3]),
                )

                # Get component type
                component_type = CLASS_ID_TO_TYPE.get(cls_id)
                if component_type is None:
                    logger.warning(f"Unknown class ID: {cls_id}")
                    continue

                # Generate unique ID
                unique_id = str(uuid.uuid4())[:8]

                # Create appropriate object based on type
                if component_type == ComponentType.DATA_FLOW:
                    data_flows.append(
                        DataFlow(
                            id=f"flow_{unique_id}",
                            confidence=conf,
                            bbox=bbox,
                        )
                    )
                elif component_type == ComponentType.TRUST_BOUNDARY:
                    trust_boundaries.append(
                        TrustBoundary(
                            id=f"boundary_{unique_id}",
                            confidence=conf,
                            bbox=bbox,
                        )
                    )
                else:
                    components.append(
                        Component(
                            id=f"{component_type.value}_{unique_id}",
                            type=component_type,
                            confidence=conf,
                            bbox=bbox,
                        )
                    )

        # Link data flows to components
        self._link_data_flows(components, data_flows)

        # Identify components within trust boundaries
        self._assign_trust_boundaries(components, trust_boundaries)

        logger.info(
            f"Detection complete: {len(components)} components, "
            f"{len(data_flows)} data flows, {len(trust_boundaries)} trust boundaries"
        )

        return DetectionResult(
            image_path=str(path.absolute()),
            image_width=image_width,
            image_height=image_height,
            components=components,
            data_flows=data_flows,
            trust_boundaries=trust_boundaries,
        )

    def _link_data_flows(
        self, components: list[Component], data_flows: list[DataFlow]
    ) -> None:
        """Link data flows to source and target components based on proximity.

        Args:
            components: List of detected components.
            data_flows: List of detected data flows to update.
        """
        for flow in data_flows:
            flow_left = (flow.bbox.x1, (flow.bbox.y1 + flow.bbox.y2) / 2)
            flow_right = (flow.bbox.x2, (flow.bbox.y1 + flow.bbox.y2) / 2)

            # Find nearest components to flow endpoints
            nearest_to_left = self._find_nearest_component(flow_left, components)
            nearest_to_right = self._find_nearest_component(flow_right, components)

            if nearest_to_left and nearest_to_right and nearest_to_left != nearest_to_right:
                flow.source_id = nearest_to_left.id
                flow.target_id = nearest_to_right.id

    def _find_nearest_component(
        self, point: tuple[float, float], components: list[Component]
    ) -> Component | None:
        """Find the component nearest to a given point.

        Args:
            point: (x, y) coordinates.
            components: List of components to search.

        Returns:
            Nearest component or None if no components.
        """
        if not components:
            return None

        min_distance = float("inf")
        nearest = None

        for component in components:
            center = component.bbox.center
            distance = np.sqrt(
                (point[0] - center[0]) ** 2 + (point[1] - center[1]) ** 2
            )
            if distance < min_distance:
                min_distance = distance
                nearest = component

        return nearest

    def _assign_trust_boundaries(
        self, components: list[Component], trust_boundaries: list[TrustBoundary]
    ) -> None:
        """Assign components to their containing trust boundaries.

        Args:
            components: List of detected components.
            trust_boundaries: List of trust boundaries to update.
        """
        for boundary in trust_boundaries:
            for component in components:
                # Check if component center is within boundary
                cx, cy = component.bbox.center
                if (
                    boundary.bbox.x1 <= cx <= boundary.bbox.x2
                    and boundary.bbox.y1 <= cy <= boundary.bbox.y2
                ):
                    boundary.component_ids.append(component.id)

    def detect_mock(self, image_path: str) -> DetectionResult:
        """Generate mock detection results for testing without a trained model.

        Args:
            image_path: Path to the image file.

        Returns:
            Mock DetectionResult with sample components.
        """
        logger.info(f"Generating mock detection for: {image_path}")

        # Validate image path
        path = Path(image_path)
        if not path.exists():
            raise FileNotFoundError(f"Image not found: {image_path}")

        # Get image dimensions
        with Image.open(image_path) as img:
            image_width, image_height = img.size

        # Generate mock components
        mock_components = [
            Component(
                id="user_001",
                type=ComponentType.USER,
                confidence=0.92,
                bbox=BoundingBox(x1=50, y1=200, x2=150, y2=300),
            ),
            Component(
                id="api_001",
                type=ComponentType.API,
                confidence=0.89,
                bbox=BoundingBox(x1=250, y1=180, x2=350, y2=280),
            ),
            Component(
                id="server_001",
                type=ComponentType.SERVER,
                confidence=0.94,
                bbox=BoundingBox(x1=450, y1=100, x2=550, y2=200),
            ),
            Component(
                id="server_002",
                type=ComponentType.SERVER,
                confidence=0.91,
                bbox=BoundingBox(x1=450, y1=250, x2=550, y2=350),
            ),
            Component(
                id="database_001",
                type=ComponentType.DATABASE,
                confidence=0.95,
                bbox=BoundingBox(x1=650, y1=175, x2=750, y2=275),
            ),
            Component(
                id="load_balancer_001",
                type=ComponentType.LOAD_BALANCER,
                confidence=0.88,
                bbox=BoundingBox(x1=350, y1=160, x2=400, y2=210),
            ),
        ]

        mock_data_flows = [
            DataFlow(
                id="flow_001",
                source_id="user_001",
                target_id="api_001",
                confidence=0.85,
                bbox=BoundingBox(x1=150, y1=240, x2=250, y2=250),
            ),
            DataFlow(
                id="flow_002",
                source_id="api_001",
                target_id="load_balancer_001",
                confidence=0.83,
                bbox=BoundingBox(x1=350, y1=220, x2=400, y2=230),
            ),
            DataFlow(
                id="flow_003",
                source_id="load_balancer_001",
                target_id="server_001",
                confidence=0.87,
                bbox=BoundingBox(x1=400, y1=180, x2=450, y2=190),
            ),
            DataFlow(
                id="flow_004",
                source_id="server_001",
                target_id="database_001",
                confidence=0.86,
                bbox=BoundingBox(x1=550, y1=190, x2=650, y2=200),
            ),
        ]

        mock_trust_boundaries = [
            TrustBoundary(
                id="boundary_001",
                confidence=0.82,
                bbox=BoundingBox(x1=200, y1=50, x2=800, y2=400),
                component_ids=["api_001", "server_001", "server_002", "database_001", "load_balancer_001"],
                name="Internal Network",
            ),
        ]

        return DetectionResult(
            image_path=str(path.absolute()),
            image_width=image_width,
            image_height=image_height,
            components=mock_components,
            data_flows=mock_data_flows,
            trust_boundaries=mock_trust_boundaries,
        )

    def save_annotated_image(
        self,
        detection_result: DetectionResult,
        output_path: str,
    ) -> str:
        """Save image with bounding boxes and labels drawn.

        Args:
            detection_result: Detection result containing components.
            output_path: Path to save the annotated image.

        Returns:
            Path to the saved annotated image.
        """
        # Color palette for different component types
        colors = {
            "user": "#3498db",           # Blue
            "server": "#2ecc71",          # Green
            "database": "#9b59b6",        # Purple
            "api": "#e74c3c",             # Red
            "load_balancer": "#f39c12",   # Orange
            "firewall": "#c0392b",        # Dark red
            "cloud_service": "#1abc9c",   # Teal
            "storage": "#34495e",         # Dark gray
            "cache": "#e67e22",           # Dark orange
            "queue": "#16a085",           # Dark teal
            "container": "#2980b9",       # Dark blue
            "lambda": "#8e44ad",          # Dark purple
            "cdn": "#27ae60",             # Dark green
            "data_flow": "#95a5a6",       # Gray
            "trust_boundary": "#7f8c8d",  # Dark gray
        }

        # Open original image
        img = Image.open(detection_result.image_path)
        draw = ImageDraw.Draw(img)

        # Try to load a font, fall back to default
        try:
            font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 14)
        except (OSError, IOError):
            try:
                font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 14)
            except (OSError, IOError):
                font = ImageFont.load_default()

        # Draw trust boundaries first (behind components)
        for boundary in detection_result.trust_boundaries:
            color = colors.get("trust_boundary", "#7f8c8d")
            bbox = boundary.bbox
            draw.rectangle(
                [bbox.x1, bbox.y1, bbox.x2, bbox.y2],
                outline=color,
                width=3,
            )
            # Add dashed effect with inner rectangle
            draw.rectangle(
                [bbox.x1 + 5, bbox.y1 + 5, bbox.x2 - 5, bbox.y2 - 5],
                outline=color,
                width=1,
            )
            label = f"Trust Boundary ({boundary.confidence:.0%})"
            draw.text((bbox.x1 + 10, bbox.y1 + 10), label, fill=color, font=font)

        # Draw data flows
        for flow in detection_result.data_flows:
            color = colors.get("data_flow", "#95a5a6")
            bbox = flow.bbox
            # Draw as a line with arrow
            mid_y = (bbox.y1 + bbox.y2) / 2
            draw.line(
                [(bbox.x1, mid_y), (bbox.x2, mid_y)],
                fill=color,
                width=2,
            )
            # Draw arrowhead
            draw.polygon(
                [
                    (bbox.x2, mid_y),
                    (bbox.x2 - 10, mid_y - 5),
                    (bbox.x2 - 10, mid_y + 5),
                ],
                fill=color,
            )

        # Draw components
        for component in detection_result.components:
            comp_type = component.type.value
            color = colors.get(comp_type, "#3498db")
            bbox = component.bbox

            # Draw bounding box
            draw.rectangle(
                [bbox.x1, bbox.y1, bbox.x2, bbox.y2],
                outline=color,
                width=3,
            )

            # Get display name
            display_name = COMPONENT_NAMES.get(component.type, comp_type)
            label = f"{display_name} ({component.confidence:.0%})"

            # Draw label background
            text_bbox = draw.textbbox((0, 0), label, font=font)
            text_width = text_bbox[2] - text_bbox[0]
            text_height = text_bbox[3] - text_bbox[1]

            label_x = bbox.x1
            label_y = bbox.y1 - text_height - 6
            if label_y < 0:
                label_y = bbox.y2 + 2

            draw.rectangle(
                [label_x, label_y, label_x + text_width + 6, label_y + text_height + 4],
                fill=color,
            )
            draw.text((label_x + 3, label_y + 2), label, fill="white", font=font)

        # Ensure output directory exists
        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)

        # Save the annotated image
        img.save(output_file)
        logger.info(f"Annotated image saved to: {output_file}")

        return str(output_file)
