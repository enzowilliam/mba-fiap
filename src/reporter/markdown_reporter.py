"""Markdown report generator for threat analysis results."""

import logging
from datetime import datetime
from pathlib import Path

from src.analyzer.stride import (
    STRIDE_DESCRIPTIONS,
    STRIDE_NAMES,
    STRIDE_SECURITY_PROPERTIES,
    STRIDECategory,
)
from src.analyzer.threat_analyzer import ThreatAnalysisResult
from src.detector.component import DetectionResult

logger = logging.getLogger(__name__)


class MarkdownReporter:
    """Generates Markdown threat reports."""

    def __init__(self, output_dir: str = "./outputs") -> None:
        """Initialize the reporter.

        Args:
            output_dir: Directory for output reports.
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def generate_report(
        self,
        detection_result: DetectionResult,
        analysis_result: ThreatAnalysisResult,
        output_filename: str | None = None,
    ) -> str:
        """Generate a complete threat report in Markdown format.

        Args:
            detection_result: Results from component detection.
            analysis_result: Results from threat analysis.
            output_filename: Optional custom filename for the report.

        Returns:
            Path to the generated report file.
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = output_filename or f"threat_report_{timestamp}.md"
        output_path = self.output_dir / filename

        report_content = self._build_report(detection_result, analysis_result)

        with open(output_path, "w", encoding="utf-8") as f:
            f.write(report_content)

        logger.info(f"Report generated: {output_path}")
        return str(output_path)

    def _build_report(
        self,
        detection_result: DetectionResult,
        analysis_result: ThreatAnalysisResult,
    ) -> str:
        """Build the complete report content.

        Args:
            detection_result: Results from component detection.
            analysis_result: Results from threat analysis.

        Returns:
            Complete Markdown report content.
        """
        sections = [
            self._build_header(),
            self._build_executive_summary(analysis_result),
            self._build_detected_components(detection_result),
            self._build_architecture_overview(detection_result, analysis_result),
            self._build_threat_summary(analysis_result),
            self._build_stride_analysis(analysis_result),
            self._build_component_threats(detection_result, analysis_result),
            self._build_data_flow_threats(detection_result, analysis_result),
            self._build_trust_boundary_analysis(detection_result, analysis_result),
            self._build_countermeasures(analysis_result),
            self._build_appendix(),
        ]

        return "\n\n".join(sections)

    def _build_header(self) -> str:
        """Build report header section."""
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        return f"""# Threat Modeling Report

**Generated:** {timestamp}
**Methodology:** STRIDE
**Tool:** AI-Based Threat Modeling System

---"""

    def _build_executive_summary(self, analysis_result: ThreatAnalysisResult) -> str:
        """Build executive summary section."""
        summary = analysis_result.executive_summary or "No executive summary available."

        critical_count = len(analysis_result.critical_threats)
        high_count = len(analysis_result.high_threats)
        medium_count = len(
            [t for t in analysis_result.threats if t.risk_level == "Medium"]
        )
        low_count = len([t for t in analysis_result.threats if t.risk_level == "Low"])

        return f"""## 1. Executive Summary

{summary}

### Risk Overview

| Risk Level | Count |
|------------|-------|
| Critical | {critical_count} |
| High | {high_count} |
| Medium | {medium_count} |
| Low | {low_count} |
| **Total** | **{analysis_result.total_threats}** |"""

    def _build_detected_components(self, detection_result: DetectionResult) -> str:
        """Build detected components section."""
        lines = ["## 2. Detected Components", ""]
        lines.append(
            f"**Total Components:** {detection_result.component_count}  "
        )
        lines.append(f"**Data Flows:** {detection_result.data_flow_count}  ")
        lines.append(
            f"**Trust Boundaries:** {detection_result.trust_boundary_count}"
        )
        lines.append("")
        lines.append("### Component List")
        lines.append("")
        lines.append("| ID | Type | Confidence |")
        lines.append("|----|----|------------|")

        for component in detection_result.components:
            confidence_pct = f"{component.confidence * 100:.1f}%"
            lines.append(
                f"| `{component.id}` | {component.display_name} | {confidence_pct} |"
            )

        return "\n".join(lines)

    def _build_architecture_overview(
        self,
        detection_result: DetectionResult,
        analysis_result: ThreatAnalysisResult,
    ) -> str:
        """Build architecture overview section."""
        overview = (
            analysis_result.architecture_overview or "No architecture overview available."
        )

        lines = ["## 3. Architecture Overview", "", overview, ""]

        # Add data flow information
        if detection_result.data_flows:
            lines.append("### Data Flows")
            lines.append("")
            for flow in detection_result.data_flows:
                source = flow.source_id or "Unknown"
                target = flow.target_id or "Unknown"
                direction = "<-->" if flow.bidirectional else "-->"
                lines.append(f"- `{source}` {direction} `{target}`")

        # Add trust boundary information
        if detection_result.trust_boundaries:
            lines.append("")
            lines.append("### Trust Boundaries")
            lines.append("")
            for boundary in detection_result.trust_boundaries:
                name = boundary.name or f"Boundary {boundary.id}"
                lines.append(f"**{name}**")
                if boundary.component_ids:
                    lines.append(f"- Components: {', '.join(boundary.component_ids)}")
                lines.append("")

        return "\n".join(lines)

    def _build_threat_summary(self, analysis_result: ThreatAnalysisResult) -> str:
        """Build threat summary section."""
        lines = ["## 4. Threat Summary", ""]

        # Count by category
        category_counts: dict[STRIDECategory, int] = {}
        for threat in analysis_result.threats:
            category_counts[threat.category] = (
                category_counts.get(threat.category, 0) + 1
            )

        lines.append("### Threats by STRIDE Category")
        lines.append("")
        lines.append("| Category | Count | Security Property |")
        lines.append("|----------|-------|-------------------|")

        for category in STRIDECategory:
            count = category_counts.get(category, 0)
            name = STRIDE_NAMES[category]
            prop = STRIDE_SECURITY_PROPERTIES[category]
            lines.append(f"| {name} | {count} | {prop} |")

        return "\n".join(lines)

    def _build_stride_analysis(self, analysis_result: ThreatAnalysisResult) -> str:
        """Build detailed STRIDE analysis section."""
        lines = ["## 5. Threat Analysis by STRIDE Category"]

        for category in STRIDECategory:
            threats = analysis_result.get_threats_by_category(category)
            if not threats:
                continue

            name = STRIDE_NAMES[category]
            description = STRIDE_DESCRIPTIONS[category]

            lines.append("")
            lines.append(f"### {name}")
            lines.append("")
            lines.append(f"*{description}*")
            lines.append("")

            for threat in threats:
                lines.append(f"#### {threat.title}")
                lines.append("")
                lines.append(f"- **Threat ID:** `{threat.id}`")
                lines.append(f"- **Risk Level:** {threat.risk_level}")
                lines.append(f"- **Impact:** {threat.impact.title()}")
                lines.append(f"- **Likelihood:** {threat.likelihood.title()}")
                if threat.component_id:
                    lines.append(f"- **Affected Component:** `{threat.component_id}`")
                lines.append("")
                lines.append(f"**Description:** {threat.description}")
                lines.append("")

        return "\n".join(lines)

    def _build_component_threats(
        self,
        detection_result: DetectionResult,
        analysis_result: ThreatAnalysisResult,
    ) -> str:
        """Build component-specific threats section."""
        lines = ["## 6. Component-Specific Threats"]

        for component in detection_result.components:
            threats = analysis_result.get_threats_by_component(component.id)
            if not threats:
                continue

            lines.append("")
            lines.append(f"### {component.display_name} (`{component.id}`)")
            lines.append("")
            lines.append(f"**Confidence:** {component.confidence * 100:.1f}%")
            lines.append("")
            lines.append("| Threat | Category | Risk |")
            lines.append("|--------|----------|------|")

            for threat in threats:
                lines.append(
                    f"| {threat.title} | {threat.category_name} | {threat.risk_level} |"
                )

        return "\n".join(lines)

    def _build_data_flow_threats(
        self,
        detection_result: DetectionResult,
        analysis_result: ThreatAnalysisResult,
    ) -> str:
        """Build data flow threats section."""
        lines = ["## 7. Data Flow Threats"]

        if not detection_result.data_flows:
            lines.append("")
            lines.append("*No data flows detected.*")
            return "\n".join(lines)

        for flow in detection_result.data_flows:
            threats = analysis_result.get_threats_by_component(flow.id)
            if not threats:
                continue

            source = flow.source_id or "Unknown"
            target = flow.target_id or "Unknown"

            lines.append("")
            lines.append(f"### Data Flow: `{source}` -> `{target}`")
            lines.append("")

            for threat in threats:
                lines.append(f"- **{threat.title}** ({threat.risk_level})")
                lines.append(f"  - {threat.description}")

        return "\n".join(lines)

    def _build_trust_boundary_analysis(
        self,
        detection_result: DetectionResult,
        analysis_result: ThreatAnalysisResult,
    ) -> str:
        """Build trust boundary analysis section."""
        lines = ["## 8. Trust Boundary Analysis"]

        if not detection_result.trust_boundaries:
            lines.append("")
            lines.append("*No trust boundaries detected.*")
            return "\n".join(lines)

        for boundary in detection_result.trust_boundaries:
            threats = analysis_result.get_threats_by_component(boundary.id)
            name = boundary.name or f"Trust Boundary {boundary.id}"

            lines.append("")
            lines.append(f"### {name}")
            lines.append("")
            lines.append(
                f"**Components within boundary:** {len(boundary.component_ids)}"
            )

            if boundary.component_ids:
                lines.append("")
                lines.append("Components:")
                for comp_id in boundary.component_ids:
                    lines.append(f"- `{comp_id}`")

            if threats:
                lines.append("")
                lines.append("**Associated Threats:**")
                for threat in threats:
                    lines.append(f"- {threat.title} ({threat.risk_level})")

        return "\n".join(lines)

    def _build_countermeasures(self, analysis_result: ThreatAnalysisResult) -> str:
        """Build prioritized countermeasures section."""
        lines = ["## 9. Prioritized Countermeasures"]

        # Collect all unique countermeasures with priority
        countermeasures_by_priority: dict[str, list] = {
            "critical": [],
            "high": [],
            "medium": [],
            "low": [],
        }

        seen_ids: set[str] = set()
        for threat in analysis_result.threats:
            for cm in threat.countermeasures:
                if cm.id not in seen_ids:
                    seen_ids.add(cm.id)
                    priority = cm.priority.lower()
                    if priority in countermeasures_by_priority:
                        countermeasures_by_priority[priority].append(
                            (cm, threat.title)
                        )

        for priority in ["critical", "high", "medium", "low"]:
            cms = countermeasures_by_priority[priority]
            if not cms:
                continue

            lines.append("")
            lines.append(f"### {priority.title()} Priority")
            lines.append("")

            for cm, threat_title in cms:
                lines.append(f"#### {cm.title}")
                lines.append("")
                lines.append(f"*For threat: {threat_title}*")
                lines.append("")
                lines.append(f"**Description:** {cm.description}")
                lines.append("")
                if cm.implementation:
                    lines.append(f"**Implementation:** {cm.implementation}")
                    lines.append("")

        return "\n".join(lines)

    def _build_appendix(self) -> str:
        """Build appendix section."""
        return """## Appendix

### STRIDE Methodology

STRIDE is a threat modeling methodology developed by Microsoft that categorizes threats into six categories:

| Category | Description | Security Property |
|----------|-------------|-------------------|
| **S**poofing | Impersonating something or someone else | Authentication |
| **T**ampering | Modifying data or code | Integrity |
| **R**epudiation | Claiming to have not performed an action | Non-repudiation |
| **I**nformation Disclosure | Exposing information to unauthorized parties | Confidentiality |
| **D**enial of Service | Deny or degrade service to users | Availability |
| **E**levation of Privilege | Gain capabilities without proper authorization | Authorization |

### Risk Level Calculation

Risk levels are calculated based on the combination of Impact and Likelihood:

- **Critical:** High impact threats with high likelihood
- **High:** Critical impact or high impact with medium likelihood
- **Medium:** Medium impact threats
- **Low:** Low impact threats with low likelihood

### References

- [Microsoft STRIDE Model](https://docs.microsoft.com/en-us/azure/security/develop/threat-modeling-tool-threats)
- [OWASP Threat Modeling](https://owasp.org/www-community/Threat_Modeling)

---

*Report generated by AI-Based Threat Modeling System*
*FIAP PosTech Hackathon 2026*"""
