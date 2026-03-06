"""Tests for the component detector module."""

from pathlib import Path

import pytest

from src.detector.component import (
    CLASS_ID_TO_TYPE,
    COMPONENT_NAMES,
    BoundingBox,
    Component,
    ComponentType,
    DataFlow,
    DetectionResult,
    TrustBoundary,
)


class TestBoundingBox:
    """Tests for BoundingBox class."""

    def test_create_bounding_box(self) -> None:
        """Test creating a bounding box."""
        bbox = BoundingBox(x1=10, y1=20, x2=110, y2=120)
        assert bbox.x1 == 10
        assert bbox.y1 == 20
        assert bbox.x2 == 110
        assert bbox.y2 == 120

    def test_bounding_box_width(self) -> None:
        """Test bounding box width calculation."""
        bbox = BoundingBox(x1=10, y1=20, x2=110, y2=120)
        assert bbox.width == 100

    def test_bounding_box_height(self) -> None:
        """Test bounding box height calculation."""
        bbox = BoundingBox(x1=10, y1=20, x2=110, y2=120)
        assert bbox.height == 100

    def test_bounding_box_center(self) -> None:
        """Test bounding box center calculation."""
        bbox = BoundingBox(x1=0, y1=0, x2=100, y2=100)
        assert bbox.center == (50, 50)


class TestComponent:
    """Tests for Component class."""

    def test_create_component(self) -> None:
        """Test creating a component."""
        bbox = BoundingBox(x1=10, y1=20, x2=110, y2=120)
        component = Component(
            id="server_001",
            type=ComponentType.SERVER,
            confidence=0.95,
            bbox=bbox,
        )
        assert component.id == "server_001"
        assert component.type == ComponentType.SERVER
        assert component.confidence == 0.95

    def test_component_display_name(self) -> None:
        """Test component display name property."""
        bbox = BoundingBox(x1=10, y1=20, x2=110, y2=120)
        component = Component(
            id="db_001",
            type=ComponentType.DATABASE,
            confidence=0.9,
            bbox=bbox,
        )
        assert component.display_name == "Database"

    def test_component_with_label(self) -> None:
        """Test component with optional label."""
        bbox = BoundingBox(x1=10, y1=20, x2=110, y2=120)
        component = Component(
            id="api_001",
            type=ComponentType.API,
            confidence=0.85,
            bbox=bbox,
            label="User API",
        )
        assert component.label == "User API"


class TestDataFlow:
    """Tests for DataFlow class."""

    def test_create_data_flow(self) -> None:
        """Test creating a data flow."""
        bbox = BoundingBox(x1=100, y1=50, x2=200, y2=60)
        flow = DataFlow(
            id="flow_001",
            source_id="server_001",
            target_id="database_001",
            confidence=0.8,
            bbox=bbox,
        )
        assert flow.id == "flow_001"
        assert flow.source_id == "server_001"
        assert flow.target_id == "database_001"
        assert flow.bidirectional is False

    def test_bidirectional_data_flow(self) -> None:
        """Test bidirectional data flow."""
        bbox = BoundingBox(x1=100, y1=50, x2=200, y2=60)
        flow = DataFlow(
            id="flow_002",
            confidence=0.75,
            bbox=bbox,
            bidirectional=True,
        )
        assert flow.bidirectional is True


class TestTrustBoundary:
    """Tests for TrustBoundary class."""

    def test_create_trust_boundary(self) -> None:
        """Test creating a trust boundary."""
        bbox = BoundingBox(x1=0, y1=0, x2=500, y2=400)
        boundary = TrustBoundary(
            id="boundary_001",
            confidence=0.9,
            bbox=bbox,
            component_ids=["server_001", "database_001"],
            name="Internal Network",
        )
        assert boundary.id == "boundary_001"
        assert boundary.name == "Internal Network"
        assert len(boundary.component_ids) == 2


class TestDetectionResult:
    """Tests for DetectionResult class."""

    @pytest.fixture
    def sample_detection_result(self) -> DetectionResult:
        """Create a sample detection result for testing."""
        bbox = BoundingBox(x1=10, y1=20, x2=110, y2=120)
        components = [
            Component(
                id="server_001",
                type=ComponentType.SERVER,
                confidence=0.9,
                bbox=bbox,
            ),
            Component(
                id="server_002",
                type=ComponentType.SERVER,
                confidence=0.85,
                bbox=bbox,
            ),
            Component(
                id="database_001",
                type=ComponentType.DATABASE,
                confidence=0.95,
                bbox=bbox,
            ),
        ]
        data_flows = [
            DataFlow(
                id="flow_001",
                source_id="server_001",
                target_id="database_001",
                confidence=0.8,
                bbox=bbox,
            ),
        ]
        return DetectionResult(
            image_path="/test/image.png",
            image_width=800,
            image_height=600,
            components=components,
            data_flows=data_flows,
            trust_boundaries=[],
        )

    def test_component_count(self, sample_detection_result: DetectionResult) -> None:
        """Test component count property."""
        assert sample_detection_result.component_count == 3

    def test_data_flow_count(self, sample_detection_result: DetectionResult) -> None:
        """Test data flow count property."""
        assert sample_detection_result.data_flow_count == 1

    def test_get_components_by_type(
        self, sample_detection_result: DetectionResult
    ) -> None:
        """Test filtering components by type."""
        servers = sample_detection_result.get_components_by_type(ComponentType.SERVER)
        assert len(servers) == 2

        databases = sample_detection_result.get_components_by_type(
            ComponentType.DATABASE
        )
        assert len(databases) == 1

    def test_get_component_by_id(
        self, sample_detection_result: DetectionResult
    ) -> None:
        """Test getting component by ID."""
        component = sample_detection_result.get_component_by_id("server_001")
        assert component is not None
        assert component.type == ComponentType.SERVER

        # Test non-existent ID
        component = sample_detection_result.get_component_by_id("nonexistent")
        assert component is None


class TestClassMappings:
    """Tests for class ID mappings."""

    def test_all_class_ids_mapped(self) -> None:
        """Test that all expected class IDs are mapped."""
        expected_ids = list(range(15))  # 0-14
        for class_id in expected_ids:
            assert class_id in CLASS_ID_TO_TYPE

    def test_all_component_types_have_names(self) -> None:
        """Test that all component types have display names."""
        for component_type in ComponentType:
            if component_type not in (
                ComponentType.DATA_FLOW,
                ComponentType.TRUST_BOUNDARY,
            ):
                assert component_type in COMPONENT_NAMES


class TestYOLODetector:
    """Tests for YOLODetector class."""

    def test_detector_mock_detection(self, tmp_path: Path) -> None:
        """Test mock detection generates valid results."""
        from unittest.mock import patch

        from PIL import Image

        test_image = tmp_path / "test_image.png"
        img = Image.new("RGB", (800, 600), color="white")
        img.save(test_image)

        from src.detector.yolo_detector import YOLODetector

        # Mock the _load_model to avoid needing a real model file
        with patch.object(YOLODetector, "_load_model"):
            detector = YOLODetector(confidence_threshold=0.5)
            result = detector.detect_mock(str(test_image))

        assert result.image_width == 800
        assert result.image_height == 600
        assert result.component_count > 0
        assert result.data_flow_count > 0

    def test_detector_invalid_image_path(self) -> None:
        """Test detector raises error for invalid image path."""
        from unittest.mock import patch

        from src.detector.yolo_detector import YOLODetector

        # Mock the _load_model to avoid needing a real model file
        with patch.object(YOLODetector, "_load_model"):
            detector = YOLODetector(confidence_threshold=0.5)

            with pytest.raises(FileNotFoundError):
                detector.detect_mock("/nonexistent/image.png")

    def test_detector_confidence_threshold(self) -> None:
        """Test detector respects confidence threshold setting."""
        from unittest.mock import patch

        from src.detector.yolo_detector import YOLODetector

        # Mock the _load_model to avoid needing a real model file
        with patch.object(YOLODetector, "_load_model"):
            detector = YOLODetector(confidence_threshold=0.7)
            assert detector.confidence_threshold == 0.7

    def test_detector_requires_model_path(self) -> None:
        """Test detector raises error when model not found."""
        from src.detector.yolo_detector import YOLODetector

        with pytest.raises(FileNotFoundError, match="Model not found"):
            YOLODetector(model_path="/nonexistent/model.pt")
