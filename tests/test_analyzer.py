"""Tests for the threat analyzer module."""

from unittest.mock import patch

import pytest

from src.analyzer.stride import (
    STRIDE_DESCRIPTIONS,
    STRIDE_NAMES,
    STRIDE_SECURITY_PROPERTIES,
    Countermeasure,
    STRIDEAnalyzer,
    STRIDECategory,
    Threat,
)
from src.detector.component import (
    BoundingBox,
    Component,
    ComponentType,
    DataFlow,
    DetectionResult,
    TrustBoundary,
)


class TestSTRIDECategory:
    """Tests for STRIDE category enumeration."""

    def test_all_categories_exist(self) -> None:
        """Test that all STRIDE categories are defined."""
        categories = [
            STRIDECategory.SPOOFING,
            STRIDECategory.TAMPERING,
            STRIDECategory.REPUDIATION,
            STRIDECategory.INFORMATION_DISCLOSURE,
            STRIDECategory.DENIAL_OF_SERVICE,
            STRIDECategory.ELEVATION_OF_PRIVILEGE,
        ]
        assert len(categories) == 6

    def test_categories_have_names(self) -> None:
        """Test that all categories have human-readable names."""
        for category in STRIDECategory:
            assert category in STRIDE_NAMES
            assert len(STRIDE_NAMES[category]) > 0

    def test_categories_have_descriptions(self) -> None:
        """Test that all categories have descriptions."""
        for category in STRIDECategory:
            assert category in STRIDE_DESCRIPTIONS
            assert len(STRIDE_DESCRIPTIONS[category]) > 0

    def test_categories_have_security_properties(self) -> None:
        """Test that all categories have security properties."""
        for category in STRIDECategory:
            assert category in STRIDE_SECURITY_PROPERTIES


class TestThreat:
    """Tests for Threat class."""

    def test_create_threat(self) -> None:
        """Test creating a threat."""
        threat = Threat(
            id="TEST-001",
            category=STRIDECategory.SPOOFING,
            title="Test Threat",
            description="This is a test threat.",
            component_id="server_001",
            component_type=ComponentType.SERVER,
            impact="high",
            likelihood="medium",
        )
        assert threat.id == "TEST-001"
        assert threat.category == STRIDECategory.SPOOFING
        assert threat.title == "Test Threat"

    def test_threat_category_name(self) -> None:
        """Test threat category name property."""
        threat = Threat(
            id="TEST-001",
            category=STRIDECategory.INFORMATION_DISCLOSURE,
            title="Test Threat",
            description="Test description",
        )
        assert threat.category_name == "Information Disclosure"

    def test_threat_risk_level_critical(self) -> None:
        """Test critical risk level calculation."""
        threat = Threat(
            id="TEST-001",
            category=STRIDECategory.TAMPERING,
            title="Test Threat",
            description="Test description",
            impact="critical",
            likelihood="high",
        )
        assert threat.risk_level == "Critical"

    def test_threat_risk_level_high(self) -> None:
        """Test high risk level calculation."""
        threat = Threat(
            id="TEST-001",
            category=STRIDECategory.TAMPERING,
            title="Test Threat",
            description="Test description",
            impact="high",
            likelihood="high",
        )
        assert threat.risk_level == "Critical"

    def test_threat_risk_level_medium(self) -> None:
        """Test medium risk level calculation."""
        threat = Threat(
            id="TEST-001",
            category=STRIDECategory.TAMPERING,
            title="Test Threat",
            description="Test description",
            impact="medium",
            likelihood="medium",
        )
        assert threat.risk_level == "Medium"

    def test_threat_risk_level_low(self) -> None:
        """Test low risk level calculation."""
        threat = Threat(
            id="TEST-001",
            category=STRIDECategory.TAMPERING,
            title="Test Threat",
            description="Test description",
            impact="low",
            likelihood="low",
        )
        assert threat.risk_level == "Low"


class TestCountermeasure:
    """Tests for Countermeasure class."""

    def test_create_countermeasure(self) -> None:
        """Test creating a countermeasure."""
        cm = Countermeasure(
            id="CM-001",
            title="Implement MFA",
            description="Use multi-factor authentication.",
            priority="high",
            implementation="Configure TOTP-based MFA.",
        )
        assert cm.id == "CM-001"
        assert cm.title == "Implement MFA"
        assert cm.priority == "high"


class TestSTRIDEAnalyzer:
    """Tests for STRIDEAnalyzer class."""

    def test_get_applicable_categories_server(self) -> None:
        """Test getting applicable categories for server component."""
        categories = STRIDEAnalyzer.get_applicable_categories(ComponentType.SERVER)
        assert len(categories) == 6  # Server is vulnerable to all STRIDE categories

    def test_get_applicable_categories_load_balancer(self) -> None:
        """Test getting applicable categories for load balancer."""
        categories = STRIDEAnalyzer.get_applicable_categories(
            ComponentType.LOAD_BALANCER
        )
        assert STRIDECategory.DENIAL_OF_SERVICE in categories
        # Load balancer mainly vulnerable to DoS

    def test_get_applicable_categories_user(self) -> None:
        """Test getting applicable categories for user component."""
        categories = STRIDEAnalyzer.get_applicable_categories(ComponentType.USER)
        assert STRIDECategory.SPOOFING in categories
        assert STRIDECategory.REPUDIATION in categories

    def test_get_all_categories(self) -> None:
        """Test getting all STRIDE categories."""
        categories = STRIDEAnalyzer.get_all_categories()
        assert len(categories) == 6

    def test_get_category_info(self) -> None:
        """Test getting category information."""
        info = STRIDEAnalyzer.get_category_info(STRIDECategory.SPOOFING)
        assert "name" in info
        assert "description" in info
        assert "security_property" in info
        assert info["name"] == "Spoofing"
        assert info["security_property"] == "Authentication"


class TestThreatAnalyzer:
    """Tests for ThreatAnalyzer class."""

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
        trust_boundaries = [
            TrustBoundary(
                id="boundary_001",
                confidence=0.85,
                bbox=BoundingBox(x1=0, y1=0, x2=500, y2=400),
                component_ids=["server_001", "database_001"],
                name="Internal Network",
            ),
        ]
        return DetectionResult(
            image_path="/test/image.png",
            image_width=800,
            image_height=600,
            components=components,
            data_flows=data_flows,
            trust_boundaries=trust_boundaries,
        )

    def test_analyze_generates_threats(
        self, sample_detection_result: DetectionResult
    ) -> None:
        """Test that analysis generates threats."""
        from src.analyzer.threat_analyzer import ThreatAnalyzer

        analyzer = ThreatAnalyzer(use_llm=False)
        result = analyzer.analyze(sample_detection_result)

        assert result.total_threats > 0

    def test_analyze_generates_executive_summary(
        self, sample_detection_result: DetectionResult
    ) -> None:
        """Test that analysis generates executive summary."""
        from src.analyzer.threat_analyzer import ThreatAnalyzer

        analyzer = ThreatAnalyzer(use_llm=False)
        result = analyzer.analyze(sample_detection_result)

        assert result.executive_summary is not None
        assert len(result.executive_summary) > 0

    def test_analyze_generates_architecture_overview(
        self, sample_detection_result: DetectionResult
    ) -> None:
        """Test that analysis generates architecture overview."""
        from src.analyzer.threat_analyzer import ThreatAnalyzer

        analyzer = ThreatAnalyzer(use_llm=False)
        result = analyzer.analyze(sample_detection_result)

        assert result.architecture_overview is not None
        assert len(result.architecture_overview) > 0

    def test_get_threats_by_category(
        self, sample_detection_result: DetectionResult
    ) -> None:
        """Test filtering threats by category."""
        from src.analyzer.threat_analyzer import ThreatAnalyzer

        analyzer = ThreatAnalyzer(use_llm=False)
        result = analyzer.analyze(sample_detection_result)

        # Should have at least some tampering threats from server and database
        tampering_threats = result.get_threats_by_category(STRIDECategory.TAMPERING)
        assert len(tampering_threats) > 0

    def test_get_threats_by_component(
        self, sample_detection_result: DetectionResult
    ) -> None:
        """Test filtering threats by component."""
        from src.analyzer.threat_analyzer import ThreatAnalyzer

        analyzer = ThreatAnalyzer(use_llm=False)
        result = analyzer.analyze(sample_detection_result)

        server_threats = result.get_threats_by_component("server_001")
        assert len(server_threats) > 0

    def test_threats_have_countermeasures(
        self, sample_detection_result: DetectionResult
    ) -> None:
        """Test that threats include countermeasures."""
        from src.analyzer.threat_analyzer import ThreatAnalyzer

        analyzer = ThreatAnalyzer(use_llm=False)
        result = analyzer.analyze(sample_detection_result)

        # At least some threats should have countermeasures
        threats_with_countermeasures = [
            t for t in result.threats if len(t.countermeasures) > 0
        ]
        assert len(threats_with_countermeasures) > 0


class TestGeminiClient:
    """Tests for GeminiClient class."""

    def test_client_without_api_key(self) -> None:
        """Test client initializes without API key."""
        from src.analyzer.gemini_client import GeminiClient

        with patch.dict("os.environ", {}, clear=True):
            client = GeminiClient(api_key=None)
            assert client.is_available is False

    def test_client_with_invalid_api_key(self) -> None:
        """Test client handles invalid API key gracefully."""
        from src.analyzer.gemini_client import GeminiClient

        # Mock the genai module to simulate initialization failure
        with patch("src.analyzer.gemini_client.GeminiClient._initialize_client"):
            GeminiClient(api_key="invalid_key")
            # Should not crash, just mark as unavailable

    def test_generate_threat_analysis_unavailable(self) -> None:
        """Test threat analysis returns None when client unavailable."""
        from src.analyzer.gemini_client import GeminiClient

        client = GeminiClient(api_key=None)
        result = client.generate_threat_analysis(
            component_type="Server",
            component_context="Web server",
            threat_category="Spoofing",
            existing_threat="Test threat",
        )
        assert result is None

    def test_generate_countermeasure_unavailable(self) -> None:
        """Test countermeasure generation returns None when client unavailable."""
        from src.analyzer.gemini_client import GeminiClient

        client = GeminiClient(api_key=None)
        result = client.generate_countermeasure(
            component_type="Server",
            threat_description="Test threat",
            existing_countermeasure="Test countermeasure",
        )
        assert result is None
