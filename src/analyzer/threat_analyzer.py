"""Main threat analysis orchestrator."""

import logging

from src.detector.component import (
    Component,
    DataFlow,
    DetectionResult,
    TrustBoundary,
)
from src.knowledge import load_countermeasures, load_threats

from .gemini_client import GeminiClient
from .stride import Countermeasure, STRIDECategory, Threat

logger = logging.getLogger(__name__)


class ThreatAnalysisResult:
    """Results of threat analysis for an architecture."""

    def __init__(self) -> None:
        """Initialize empty analysis result."""
        self.threats: list[Threat] = []
        self.executive_summary: str | None = None
        self.architecture_overview: str | None = None

    @property
    def total_threats(self) -> int:
        """Total number of threats identified."""
        return len(self.threats)

    @property
    def critical_threats(self) -> list[Threat]:
        """Get all critical risk threats."""
        return [t for t in self.threats if t.risk_level == "Critical"]

    @property
    def high_threats(self) -> list[Threat]:
        """Get all high risk threats."""
        return [t for t in self.threats if t.risk_level == "High"]

    def get_threats_by_category(self, category: STRIDECategory) -> list[Threat]:
        """Get threats filtered by STRIDE category."""
        return [t for t in self.threats if t.category == category]

    def get_threats_by_component(self, component_id: str) -> list[Threat]:
        """Get threats filtered by component ID."""
        return [t for t in self.threats if t.component_id == component_id]


class ThreatAnalyzer:
    """Orchestrates threat analysis using STRIDE methodology and LLM."""

    def __init__(
        self,
        gemini_client: GeminiClient | None = None,
        use_llm: bool = True,
    ) -> None:
        """Initialize the threat analyzer.

        Args:
            gemini_client: Optional Gemini client for LLM enhancement.
            use_llm: Whether to use LLM for enhanced analysis.
        """
        self.use_llm = use_llm
        self.gemini_client = gemini_client if use_llm else None

        # Load knowledge bases
        self.threats_kb = load_threats()
        self.countermeasures_kb = load_countermeasures()

        logger.info(
            f"ThreatAnalyzer initialized (LLM: {'enabled' if use_llm and self.gemini_client else 'disabled'})"
        )

    def analyze(self, detection_result: DetectionResult) -> ThreatAnalysisResult:
        """Analyze detection results and generate threat report.

        Args:
            detection_result: Results from component detection.

        Returns:
            ThreatAnalysisResult containing all identified threats.
        """
        logger.info(
            f"Starting threat analysis for {detection_result.component_count} components"
        )

        result = ThreatAnalysisResult()

        # Analyze each component
        for component in detection_result.components:
            component_threats = self._analyze_component(component)
            result.threats.extend(component_threats)

        # Analyze data flows
        for data_flow in detection_result.data_flows:
            flow_threats = self._analyze_data_flow(data_flow, detection_result)
            result.threats.extend(flow_threats)

        # Analyze trust boundaries
        for boundary in detection_result.trust_boundaries:
            boundary_threats = self._analyze_trust_boundary(boundary, detection_result)
            result.threats.extend(boundary_threats)

        # Generate LLM-enhanced summaries if available
        if self.use_llm and self.gemini_client and self.gemini_client.is_available:
            result.executive_summary = self._generate_executive_summary(
                detection_result, result
            )
            result.architecture_overview = self._generate_architecture_overview(
                detection_result
            )
        else:
            result.executive_summary = self._generate_static_executive_summary(
                detection_result, result
            )
            result.architecture_overview = self._generate_static_architecture_overview(
                detection_result
            )

        logger.info(f"Analysis complete: {result.total_threats} threats identified")
        return result

    def _analyze_component(self, component: Component) -> list[Threat]:
        """Analyze a single component for threats.

        Args:
            component: The component to analyze.

        Returns:
            List of threats for this component.
        """
        threats: list[Threat] = []
        component_type_str = component.type.value

        # Get threats from knowledge base
        kb_threats = self.threats_kb.get("component_threats", {}).get(
            component_type_str, {}
        )
        threat_list = kb_threats.get("threats", [])

        for threat_data in threat_list:
            # Get countermeasures for this threat
            countermeasures = self._get_countermeasures(threat_data["id"])

            # Optionally enhance with LLM
            description = threat_data["description"]
            if self.use_llm and self.gemini_client and self.gemini_client.is_available:
                enhanced_description = self.gemini_client.generate_threat_analysis(
                    component_type=component.display_name,
                    component_context=f"Component ID: {component.id}",
                    threat_category=threat_data["category"],
                    existing_threat=description,
                )
                if enhanced_description:
                    description = enhanced_description

            threat = Threat(
                id=f"{threat_data['id']}-{component.id}",
                category=STRIDECategory(threat_data["category"]),
                title=threat_data["title"],
                description=description,
                component_id=component.id,
                component_type=component.type,
                impact=threat_data.get("impact", "medium"),
                likelihood=threat_data.get("likelihood", "medium"),
                countermeasures=countermeasures,
            )
            threats.append(threat)

        return threats

    def _analyze_data_flow(
        self, data_flow: DataFlow, detection_result: DetectionResult
    ) -> list[Threat]:
        """Analyze a data flow for threats.

        Args:
            data_flow: The data flow to analyze.
            detection_result: Full detection results for context.

        Returns:
            List of threats for this data flow.
        """
        threats: list[Threat] = []
        flow_threats = self.threats_kb.get("data_flow_threats", [])

        for threat_data in flow_threats:
            countermeasures = self._get_countermeasures(threat_data["id"])

            description = threat_data["description"]

            # Add context about connected components
            source = detection_result.get_component_by_id(data_flow.source_id or "")
            target = detection_result.get_component_by_id(data_flow.target_id or "")

            if source and target:
                context = f" (between {source.display_name} and {target.display_name})"
                description = description.rstrip(".") + context + "."

            threat = Threat(
                id=f"{threat_data['id']}-{data_flow.id}",
                category=STRIDECategory(threat_data["category"]),
                title=threat_data["title"],
                description=description,
                component_id=data_flow.id,
                impact=threat_data.get("impact", "medium"),
                likelihood=threat_data.get("likelihood", "medium"),
                countermeasures=countermeasures,
            )
            threats.append(threat)

        return threats

    def _analyze_trust_boundary(
        self, boundary: TrustBoundary, detection_result: DetectionResult
    ) -> list[Threat]:
        """Analyze a trust boundary for threats.

        Args:
            boundary: The trust boundary to analyze.
            detection_result: Full detection results for context.

        Returns:
            List of threats for this trust boundary.
        """
        threats: list[Threat] = []
        boundary_threats = self.threats_kb.get("trust_boundary_threats", [])

        for threat_data in boundary_threats:
            countermeasures = self._get_countermeasures(threat_data["id"])

            description = threat_data["description"]

            # Add context about boundary
            if boundary.name:
                description = description.replace(
                    "trust boundaries", f"the '{boundary.name}' trust boundary"
                )

            threat = Threat(
                id=f"{threat_data['id']}-{boundary.id}",
                category=STRIDECategory(threat_data["category"]),
                title=threat_data["title"],
                description=description,
                component_id=boundary.id,
                impact=threat_data.get("impact", "critical"),
                likelihood=threat_data.get("likelihood", "medium"),
                countermeasures=countermeasures,
            )
            threats.append(threat)

        return threats

    def _get_countermeasures(self, threat_id: str) -> list[Countermeasure]:
        """Get countermeasures for a specific threat.

        Args:
            threat_id: The threat ID to get countermeasures for.

        Returns:
            List of countermeasures.
        """
        countermeasures: list[Countermeasure] = []
        cm_data = self.countermeasures_kb.get("countermeasures", {}).get(threat_id, [])

        for cm in cm_data:
            countermeasures.append(
                Countermeasure(
                    id=cm["id"],
                    title=cm["title"],
                    description=cm["description"],
                    priority=cm.get("priority", "medium"),
                    implementation=cm.get("implementation", ""),
                )
            )

        return countermeasures

    def _generate_executive_summary(
        self, detection_result: DetectionResult, analysis_result: ThreatAnalysisResult
    ) -> str:
        """Generate executive summary using LLM.

        Args:
            detection_result: Detection results.
            analysis_result: Analysis results.

        Returns:
            Executive summary text.
        """
        if not self.gemini_client:
            return self._generate_static_executive_summary(detection_result, analysis_result)

        component_types = list(
            {c.display_name for c in detection_result.components}
        )
        top_threats = [t.title for t in analysis_result.critical_threats[:5]]
        if not top_threats:
            top_threats = [t.title for t in analysis_result.high_threats[:5]]

        summary = self.gemini_client.generate_executive_summary(
            component_count=detection_result.component_count,
            threat_count=analysis_result.total_threats,
            high_risk_count=len(analysis_result.critical_threats)
            + len(analysis_result.high_threats),
            component_types=component_types,
            top_threats=top_threats,
        )

        return summary or self._generate_static_executive_summary(
            detection_result, analysis_result
        )

    def _generate_architecture_overview(
        self, detection_result: DetectionResult
    ) -> str:
        """Generate architecture overview using LLM.

        Args:
            detection_result: Detection results.

        Returns:
            Architecture overview text.
        """
        if not self.gemini_client:
            return self._generate_static_architecture_overview(detection_result)

        components = [
            {"id": c.id, "type": c.display_name} for c in detection_result.components
        ]
        data_flows = [
            {"id": f.id, "source": f.source_id, "target": f.target_id}
            for f in detection_result.data_flows
        ]
        trust_boundaries = [
            {"id": b.id, "name": b.name, "components": b.component_ids}
            for b in detection_result.trust_boundaries
        ]

        overview = self.gemini_client.generate_architecture_overview(
            components=components,
            data_flows=data_flows,
            trust_boundaries=trust_boundaries,
        )

        return overview or self._generate_static_architecture_overview(detection_result)

    def _generate_static_executive_summary(
        self, detection_result: DetectionResult, analysis_result: ThreatAnalysisResult
    ) -> str:
        """Generate static executive summary without LLM.

        Args:
            detection_result: Detection results.
            analysis_result: Analysis results.

        Returns:
            Executive summary text.
        """
        critical_count = len(analysis_result.critical_threats)
        high_count = len(analysis_result.high_threats)
        total_high_risk = critical_count + high_count

        summary = f"Analysis identified {detection_result.component_count} architectural components "
        summary += f"with {analysis_result.total_threats} potential security threats. "

        if total_high_risk > 0:
            summary += f"Of these, {total_high_risk} are classified as high or critical risk "
            summary += "and require immediate attention. "
        else:
            summary += "No critical or high-risk threats were identified, but "
            summary += "the recommended countermeasures should still be reviewed. "

        summary += "This report provides detailed threat descriptions and "
        summary += "specific countermeasures for each identified risk."

        return summary

    def _generate_static_architecture_overview(
        self, detection_result: DetectionResult
    ) -> str:
        """Generate static architecture overview without LLM.

        Args:
            detection_result: Detection results.

        Returns:
            Architecture overview text.
        """
        component_types = {}
        for component in detection_result.components:
            display_name = component.display_name
            component_types[display_name] = component_types.get(display_name, 0) + 1

        type_descriptions = [
            f"{count} {name}{'s' if count > 1 else ''}"
            for name, count in component_types.items()
        ]

        overview = f"The analyzed architecture consists of {detection_result.component_count} components: "
        overview += ", ".join(type_descriptions) + ". "

        if detection_result.data_flow_count > 0:
            overview += f"{detection_result.data_flow_count} data flows were identified "
            overview += "connecting these components. "

        if detection_result.trust_boundary_count > 0:
            overview += f"The architecture includes {detection_result.trust_boundary_count} "
            overview += "trust boundary(ies) defining security zones."

        return overview
