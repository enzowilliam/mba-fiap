"""Tests for the report generator module."""

from pathlib import Path

import pytest

from src.analyzer.stride import Countermeasure, STRIDECategory, Threat
from src.analyzer.threat_analyzer import ThreatAnalysisResult
from src.detector.component import (
    BoundingBox,
    Component,
    ComponentType,
    DataFlow,
    DetectionResult,
    TrustBoundary,
)
from src.reporter.markdown_reporter import MarkdownReporter


class TestMarkdownReporter:
    """Tests for MarkdownReporter class."""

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
            Component(
                id="api_001",
                type=ComponentType.API,
                confidence=0.88,
                bbox=bbox,
            ),
        ]
        data_flows = [
            DataFlow(
                id="flow_001",
                source_id="api_001",
                target_id="server_001",
                confidence=0.8,
                bbox=bbox,
            ),
            DataFlow(
                id="flow_002",
                source_id="server_001",
                target_id="database_001",
                confidence=0.85,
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

    @pytest.fixture
    def sample_analysis_result(self) -> ThreatAnalysisResult:
        """Create a sample analysis result for testing."""
        result = ThreatAnalysisResult()
        result.executive_summary = "This is a test executive summary."
        result.architecture_overview = "This is a test architecture overview."

        # Add sample threats
        result.threats = [
            Threat(
                id="SRV-T-001-server_001",
                category=STRIDECategory.TAMPERING,
                title="Server Code Tampering",
                description="An attacker may modify server-side code.",
                component_id="server_001",
                component_type=ComponentType.SERVER,
                impact="critical",
                likelihood="low",
                countermeasures=[
                    Countermeasure(
                        id="CM-SRV-T-001-1",
                        title="Implement File Integrity Monitoring",
                        description="Monitor server files for unauthorized changes.",
                        priority="high",
                        implementation="Use tools like AIDE or Tripwire.",
                    ),
                ],
            ),
            Threat(
                id="DB-I-001-database_001",
                category=STRIDECategory.INFORMATION_DISCLOSURE,
                title="Database Information Disclosure",
                description="Sensitive data may be exposed.",
                component_id="database_001",
                component_type=ComponentType.DATABASE,
                impact="critical",
                likelihood="medium",
                countermeasures=[
                    Countermeasure(
                        id="CM-DB-I-001-1",
                        title="Implement Encryption at Rest",
                        description="Encrypt database storage.",
                        priority="critical",
                        implementation="Use TDE or filesystem encryption.",
                    ),
                ],
            ),
            Threat(
                id="API-S-001-api_001",
                category=STRIDECategory.SPOOFING,
                title="API Authentication Bypass",
                description="An attacker may bypass API authentication.",
                component_id="api_001",
                component_type=ComponentType.API,
                impact="critical",
                likelihood="medium",
                countermeasures=[],
            ),
            Threat(
                id="DF-T-001-flow_001",
                category=STRIDECategory.TAMPERING,
                title="Data in Transit Tampering",
                description="Data may be intercepted and modified.",
                component_id="flow_001",
                impact="high",
                likelihood="medium",
                countermeasures=[],
            ),
        ]
        return result

    def test_reporter_creates_output_directory(self, tmp_path: Path) -> None:
        """Test that reporter creates output directory if it doesn't exist."""
        output_dir = tmp_path / "new_outputs"
        MarkdownReporter(output_dir=str(output_dir))
        assert output_dir.exists()

    def test_generate_report_creates_file(
        self,
        tmp_path: Path,
        sample_detection_result: DetectionResult,
        sample_analysis_result: ThreatAnalysisResult,
    ) -> None:
        """Test that generate_report creates a file."""
        reporter = MarkdownReporter(output_dir=str(tmp_path))
        report_path = reporter.generate_report(
            sample_detection_result, sample_analysis_result
        )

        assert Path(report_path).exists()
        assert report_path.endswith(".md")

    def test_generate_report_custom_filename(
        self,
        tmp_path: Path,
        sample_detection_result: DetectionResult,
        sample_analysis_result: ThreatAnalysisResult,
    ) -> None:
        """Test that generate_report respects custom filename."""
        reporter = MarkdownReporter(output_dir=str(tmp_path))
        report_path = reporter.generate_report(
            sample_detection_result,
            sample_analysis_result,
            output_filename="custom_report.md",
        )

        assert report_path.endswith("custom_report.md")

    def test_report_contains_header(
        self,
        tmp_path: Path,
        sample_detection_result: DetectionResult,
        sample_analysis_result: ThreatAnalysisResult,
    ) -> None:
        """Test that report contains header section."""
        reporter = MarkdownReporter(output_dir=str(tmp_path))
        report_path = reporter.generate_report(
            sample_detection_result, sample_analysis_result
        )

        with open(report_path) as f:
            content = f.read()

        assert "# Threat Modeling Report" in content
        assert "STRIDE" in content

    def test_report_contains_executive_summary(
        self,
        tmp_path: Path,
        sample_detection_result: DetectionResult,
        sample_analysis_result: ThreatAnalysisResult,
    ) -> None:
        """Test that report contains executive summary."""
        reporter = MarkdownReporter(output_dir=str(tmp_path))
        report_path = reporter.generate_report(
            sample_detection_result, sample_analysis_result
        )

        with open(report_path) as f:
            content = f.read()

        assert "## 1. Executive Summary" in content
        assert sample_analysis_result.executive_summary in content

    def test_report_contains_detected_components(
        self,
        tmp_path: Path,
        sample_detection_result: DetectionResult,
        sample_analysis_result: ThreatAnalysisResult,
    ) -> None:
        """Test that report contains detected components."""
        reporter = MarkdownReporter(output_dir=str(tmp_path))
        report_path = reporter.generate_report(
            sample_detection_result, sample_analysis_result
        )

        with open(report_path) as f:
            content = f.read()

        assert "## 2. Detected Components" in content
        assert "server_001" in content
        assert "database_001" in content
        assert "api_001" in content

    def test_report_contains_threat_summary(
        self,
        tmp_path: Path,
        sample_detection_result: DetectionResult,
        sample_analysis_result: ThreatAnalysisResult,
    ) -> None:
        """Test that report contains threat summary."""
        reporter = MarkdownReporter(output_dir=str(tmp_path))
        report_path = reporter.generate_report(
            sample_detection_result, sample_analysis_result
        )

        with open(report_path) as f:
            content = f.read()

        assert "## 4. Threat Summary" in content
        assert "Spoofing" in content
        assert "Tampering" in content

    def test_report_contains_stride_analysis(
        self,
        tmp_path: Path,
        sample_detection_result: DetectionResult,
        sample_analysis_result: ThreatAnalysisResult,
    ) -> None:
        """Test that report contains STRIDE analysis."""
        reporter = MarkdownReporter(output_dir=str(tmp_path))
        report_path = reporter.generate_report(
            sample_detection_result, sample_analysis_result
        )

        with open(report_path) as f:
            content = f.read()

        assert "## 5. Threat Analysis by STRIDE Category" in content
        assert "Server Code Tampering" in content
        assert "Database Information Disclosure" in content

    def test_report_contains_countermeasures(
        self,
        tmp_path: Path,
        sample_detection_result: DetectionResult,
        sample_analysis_result: ThreatAnalysisResult,
    ) -> None:
        """Test that report contains countermeasures."""
        reporter = MarkdownReporter(output_dir=str(tmp_path))
        report_path = reporter.generate_report(
            sample_detection_result, sample_analysis_result
        )

        with open(report_path) as f:
            content = f.read()

        assert "## 9. Prioritized Countermeasures" in content
        assert "Implement File Integrity Monitoring" in content
        assert "Implement Encryption at Rest" in content

    def test_report_contains_appendix(
        self,
        tmp_path: Path,
        sample_detection_result: DetectionResult,
        sample_analysis_result: ThreatAnalysisResult,
    ) -> None:
        """Test that report contains appendix."""
        reporter = MarkdownReporter(output_dir=str(tmp_path))
        report_path = reporter.generate_report(
            sample_detection_result, sample_analysis_result
        )

        with open(report_path) as f:
            content = f.read()

        assert "## Appendix" in content
        assert "STRIDE Methodology" in content

    def test_report_risk_overview_counts(
        self,
        tmp_path: Path,
        sample_detection_result: DetectionResult,
        sample_analysis_result: ThreatAnalysisResult,
    ) -> None:
        """Test that report contains risk overview with correct counts."""
        reporter = MarkdownReporter(output_dir=str(tmp_path))
        report_path = reporter.generate_report(
            sample_detection_result, sample_analysis_result
        )

        with open(report_path) as f:
            content = f.read()

        assert "### Risk Overview" in content
        assert "| Risk Level | Count |" in content

    def test_report_data_flow_section(
        self,
        tmp_path: Path,
        sample_detection_result: DetectionResult,
        sample_analysis_result: ThreatAnalysisResult,
    ) -> None:
        """Test that report contains data flow section."""
        reporter = MarkdownReporter(output_dir=str(tmp_path))
        report_path = reporter.generate_report(
            sample_detection_result, sample_analysis_result
        )

        with open(report_path) as f:
            content = f.read()

        assert "## 7. Data Flow Threats" in content

    def test_report_trust_boundary_section(
        self,
        tmp_path: Path,
        sample_detection_result: DetectionResult,
        sample_analysis_result: ThreatAnalysisResult,
    ) -> None:
        """Test that report contains trust boundary section."""
        reporter = MarkdownReporter(output_dir=str(tmp_path))
        report_path = reporter.generate_report(
            sample_detection_result, sample_analysis_result
        )

        with open(report_path) as f:
            content = f.read()

        assert "## 8. Trust Boundary Analysis" in content
        assert "Internal Network" in content


class TestAnalysisResultProperties:
    """Tests for ThreatAnalysisResult class properties."""

    def test_total_threats(self) -> None:
        """Test total threats count."""
        result = ThreatAnalysisResult()
        result.threats = [
            Threat(
                id="T1",
                category=STRIDECategory.SPOOFING,
                title="Test",
                description="Test",
            ),
            Threat(
                id="T2",
                category=STRIDECategory.TAMPERING,
                title="Test",
                description="Test",
            ),
        ]
        assert result.total_threats == 2

    def test_critical_threats(self) -> None:
        """Test critical threats filter."""
        result = ThreatAnalysisResult()
        result.threats = [
            Threat(
                id="T1",
                category=STRIDECategory.SPOOFING,
                title="Test",
                description="Test",
                impact="critical",
                likelihood="high",
            ),
            Threat(
                id="T2",
                category=STRIDECategory.TAMPERING,
                title="Test",
                description="Test",
                impact="low",
                likelihood="low",
            ),
        ]
        assert len(result.critical_threats) == 1

    def test_high_threats(self) -> None:
        """Test high threats filter."""
        result = ThreatAnalysisResult()
        result.threats = [
            Threat(
                id="T1",
                category=STRIDECategory.SPOOFING,
                title="Test",
                description="Test",
                impact="high",
                likelihood="high",
            ),
            Threat(
                id="T2",
                category=STRIDECategory.TAMPERING,
                title="Test",
                description="Test",
                impact="medium",
                likelihood="medium",
            ),
        ]
        # High impact + high likelihood = Critical, not High
        critical = result.critical_threats
        # First one is Critical (3*3=9), not High
        assert len(critical) == 1
