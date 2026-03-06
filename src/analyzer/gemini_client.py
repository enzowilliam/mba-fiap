"""Gemini LLM client for enhanced threat analysis."""

import logging
import os

from pydantic import BaseModel

logger = logging.getLogger(__name__)


class GeminiAnalysisRequest(BaseModel):
    """Request for Gemini threat analysis."""

    architecture_description: str
    components: list[str]
    data_flows: list[str]
    trust_boundaries: list[str]


class GeminiClient:
    """Client for Google Gemini API integration."""

    def __init__(self, api_key: str | None = None) -> None:
        """Initialize Gemini client.

        Args:
            api_key: Gemini API key. If None, reads from GEMINI_API_KEY env var.
        """
        self.api_key = api_key or os.getenv("GEMINI_API_KEY")
        self.model = None
        self._initialized = False

        if self.api_key:
            self._initialize_client()
        else:
            logger.warning("No Gemini API key provided. LLM enhancement disabled.")

    def _initialize_client(self) -> None:
        """Initialize the Gemini client."""
        try:
            import google.generativeai as genai

            genai.configure(api_key=self.api_key)
            self.model = genai.GenerativeModel("gemini-1.5-flash")
            self._initialized = True
            logger.info("Gemini client initialized successfully")
        except ImportError:
            logger.error("google-generativeai package not installed")
            self._initialized = False
        except Exception as e:
            logger.error(f"Failed to initialize Gemini client: {e}")
            self._initialized = False

    @property
    def is_available(self) -> bool:
        """Check if Gemini client is available."""
        return self._initialized and self.model is not None

    def generate_threat_analysis(
        self,
        component_type: str,
        component_context: str,
        threat_category: str,
        existing_threat: str,
    ) -> str | None:
        """Generate enhanced threat description using Gemini.

        Args:
            component_type: Type of the component.
            component_context: Context about the component's role.
            threat_category: STRIDE threat category.
            existing_threat: Base threat description to enhance.

        Returns:
            Enhanced threat description or None if unavailable.
        """
        if not self.is_available:
            return None

        prompt = f"""You are a security expert performing threat modeling using STRIDE methodology.

Given the following context:
- Component Type: {component_type}
- Component Context: {component_context}
- Threat Category: {threat_category}
- Base Threat: {existing_threat}

Provide a concise, specific threat description (2-3 sentences) that:
1. Describes the specific attack vector for this component
2. Explains the potential impact
3. Is actionable for developers to understand

Respond with only the threat description, no additional formatting or explanation."""

        try:
            response = self.model.generate_content(prompt)
            return response.text.strip()
        except Exception as e:
            logger.error(f"Gemini API error: {e}")
            return None

    def generate_countermeasure(
        self,
        component_type: str,
        threat_description: str,
        existing_countermeasure: str,
    ) -> str | None:
        """Generate enhanced countermeasure using Gemini.

        Args:
            component_type: Type of the component.
            threat_description: Description of the threat.
            existing_countermeasure: Base countermeasure to enhance.

        Returns:
            Enhanced countermeasure description or None if unavailable.
        """
        if not self.is_available:
            return None

        prompt = f"""You are a security expert providing countermeasures for threats.

Given the following context:
- Component Type: {component_type}
- Threat: {threat_description}
- Base Countermeasure: {existing_countermeasure}

Provide a specific, actionable countermeasure (2-3 sentences) that:
1. Addresses the specific threat
2. Includes implementation guidance
3. References specific technologies or standards when applicable

Respond with only the countermeasure description, no additional formatting or explanation."""

        try:
            response = self.model.generate_content(prompt)
            return response.text.strip()
        except Exception as e:
            logger.error(f"Gemini API error: {e}")
            return None

    def generate_executive_summary(
        self,
        component_count: int,
        threat_count: int,
        high_risk_count: int,
        component_types: list[str],
        top_threats: list[str],
    ) -> str | None:
        """Generate executive summary for the threat report.

        Args:
            component_count: Total number of components detected.
            threat_count: Total number of threats identified.
            high_risk_count: Number of high/critical risk threats.
            component_types: List of component types detected.
            top_threats: List of top threat descriptions.

        Returns:
            Executive summary text or None if unavailable.
        """
        if not self.is_available:
            return None

        prompt = f"""You are a security expert writing an executive summary for a threat modeling report.

Given the following analysis results:
- Components Detected: {component_count}
- Component Types: {', '.join(component_types)}
- Total Threats Identified: {threat_count}
- High/Critical Risk Threats: {high_risk_count}
- Top Threats: {'; '.join(top_threats[:5])}

Write a concise executive summary (3-4 sentences) that:
1. Summarizes the architecture's security posture
2. Highlights the most significant risks
3. Provides a high-level recommendation

Respond with only the executive summary, no additional formatting."""

        try:
            response = self.model.generate_content(prompt)
            return response.text.strip()
        except Exception as e:
            logger.error(f"Gemini API error: {e}")
            return None

    def generate_architecture_overview(
        self,
        components: list[dict],
        data_flows: list[dict],
        trust_boundaries: list[dict],
    ) -> str | None:
        """Generate architecture overview description.

        Args:
            components: List of detected components.
            data_flows: List of detected data flows.
            trust_boundaries: List of detected trust boundaries.

        Returns:
            Architecture overview text or None if unavailable.
        """
        if not self.is_available:
            return None

        component_summary = ", ".join(
            [f"{c.get('type', 'unknown')} ({c.get('id', 'N/A')})" for c in components[:10]]
        )
        flow_count = len(data_flows)
        boundary_count = len(trust_boundaries)

        prompt = f"""You are a security expert describing a software architecture.

Given the following detected elements:
- Components: {component_summary}
- Data Flows: {flow_count} connections detected
- Trust Boundaries: {boundary_count} boundaries detected

Write a brief architecture overview (2-3 sentences) that:
1. Describes the type of architecture (web app, microservices, etc.)
2. Identifies the key components and their relationships
3. Notes any security-relevant architectural patterns

Respond with only the overview, no additional formatting."""

        try:
            response = self.model.generate_content(prompt)
            return response.text.strip()
        except Exception as e:
            logger.error(f"Gemini API error: {e}")
            return None
