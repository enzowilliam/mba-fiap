"""STRIDE threat modeling methodology implementation."""

from enum import Enum

from pydantic import BaseModel, Field

from src.detector.component import ComponentType


class STRIDECategory(str, Enum):
    """STRIDE threat categories."""

    SPOOFING = "spoofing"
    TAMPERING = "tampering"
    REPUDIATION = "repudiation"
    INFORMATION_DISCLOSURE = "information_disclosure"
    DENIAL_OF_SERVICE = "denial_of_service"
    ELEVATION_OF_PRIVILEGE = "elevation_of_privilege"


# Human-readable names for STRIDE categories
STRIDE_NAMES: dict[STRIDECategory, str] = {
    STRIDECategory.SPOOFING: "Spoofing",
    STRIDECategory.TAMPERING: "Tampering",
    STRIDECategory.REPUDIATION: "Repudiation",
    STRIDECategory.INFORMATION_DISCLOSURE: "Information Disclosure",
    STRIDECategory.DENIAL_OF_SERVICE: "Denial of Service",
    STRIDECategory.ELEVATION_OF_PRIVILEGE: "Elevation of Privilege",
}

# Descriptions for each STRIDE category
STRIDE_DESCRIPTIONS: dict[STRIDECategory, str] = {
    STRIDECategory.SPOOFING: "Impersonating something or someone else",
    STRIDECategory.TAMPERING: "Modifying data or code",
    STRIDECategory.REPUDIATION: "Claiming to have not performed an action",
    STRIDECategory.INFORMATION_DISCLOSURE: "Exposing information to unauthorized parties",
    STRIDECategory.DENIAL_OF_SERVICE: "Deny or degrade service to users",
    STRIDECategory.ELEVATION_OF_PRIVILEGE: "Gain capabilities without proper authorization",
}

# Security properties affected by each category
STRIDE_SECURITY_PROPERTIES: dict[STRIDECategory, str] = {
    STRIDECategory.SPOOFING: "Authentication",
    STRIDECategory.TAMPERING: "Integrity",
    STRIDECategory.REPUDIATION: "Non-repudiation",
    STRIDECategory.INFORMATION_DISCLOSURE: "Confidentiality",
    STRIDECategory.DENIAL_OF_SERVICE: "Availability",
    STRIDECategory.ELEVATION_OF_PRIVILEGE: "Authorization",
}


class Countermeasure(BaseModel):
    """A security countermeasure for a threat."""

    id: str = Field(..., description="Unique identifier for the countermeasure")
    title: str = Field(..., description="Short title describing the countermeasure")
    description: str = Field(..., description="Detailed description of the countermeasure")
    priority: str = Field(..., description="Priority level (critical, high, medium, low)")
    implementation: str = Field(..., description="Implementation guidance")


class Threat(BaseModel):
    """A security threat identified through STRIDE analysis."""

    id: str = Field(..., description="Unique identifier for the threat")
    category: STRIDECategory = Field(..., description="STRIDE category")
    title: str = Field(..., description="Short title describing the threat")
    description: str = Field(..., description="Detailed description of the threat")
    component_id: str | None = Field(None, description="ID of affected component")
    component_type: ComponentType | None = Field(None, description="Type of affected component")
    impact: str = Field("medium", description="Impact level (critical, high, medium, low)")
    likelihood: str = Field("medium", description="Likelihood level (high, medium, low)")
    countermeasures: list[Countermeasure] = Field(
        default_factory=list, description="Recommended countermeasures"
    )

    @property
    def category_name(self) -> str:
        """Human-readable name for the threat category."""
        return STRIDE_NAMES.get(self.category, self.category.value)

    @property
    def risk_level(self) -> str:
        """Calculate risk level based on impact and likelihood."""
        impact_scores = {"critical": 4, "high": 3, "medium": 2, "low": 1}
        likelihood_scores = {"high": 3, "medium": 2, "low": 1}

        impact_score = impact_scores.get(self.impact.lower(), 2)
        likelihood_score = likelihood_scores.get(self.likelihood.lower(), 2)

        risk_score = impact_score * likelihood_score

        if risk_score >= 9:
            return "Critical"
        elif risk_score >= 6:
            return "High"
        elif risk_score >= 3:
            return "Medium"
        else:
            return "Low"


class STRIDEAnalyzer:
    """Analyzes components using STRIDE methodology."""

    # Mapping of component types to applicable STRIDE categories
    COMPONENT_STRIDE_MAPPING: dict[ComponentType, list[STRIDECategory]] = {
        ComponentType.USER: [
            STRIDECategory.SPOOFING,
            STRIDECategory.REPUDIATION,
        ],
        ComponentType.SERVER: [
            STRIDECategory.SPOOFING,
            STRIDECategory.TAMPERING,
            STRIDECategory.REPUDIATION,
            STRIDECategory.INFORMATION_DISCLOSURE,
            STRIDECategory.DENIAL_OF_SERVICE,
            STRIDECategory.ELEVATION_OF_PRIVILEGE,
        ],
        ComponentType.DATABASE: [
            STRIDECategory.TAMPERING,
            STRIDECategory.REPUDIATION,
            STRIDECategory.INFORMATION_DISCLOSURE,
            STRIDECategory.DENIAL_OF_SERVICE,
            STRIDECategory.ELEVATION_OF_PRIVILEGE,
        ],
        ComponentType.API: [
            STRIDECategory.SPOOFING,
            STRIDECategory.TAMPERING,
            STRIDECategory.REPUDIATION,
            STRIDECategory.INFORMATION_DISCLOSURE,
            STRIDECategory.DENIAL_OF_SERVICE,
            STRIDECategory.ELEVATION_OF_PRIVILEGE,
        ],
        ComponentType.LOAD_BALANCER: [
            STRIDECategory.DENIAL_OF_SERVICE,
        ],
        ComponentType.FIREWALL: [
            STRIDECategory.SPOOFING,
            STRIDECategory.TAMPERING,
            STRIDECategory.DENIAL_OF_SERVICE,
            STRIDECategory.ELEVATION_OF_PRIVILEGE,
        ],
        ComponentType.CLOUD_SERVICE: [
            STRIDECategory.SPOOFING,
            STRIDECategory.TAMPERING,
            STRIDECategory.INFORMATION_DISCLOSURE,
            STRIDECategory.DENIAL_OF_SERVICE,
            STRIDECategory.ELEVATION_OF_PRIVILEGE,
        ],
        ComponentType.STORAGE: [
            STRIDECategory.TAMPERING,
            STRIDECategory.INFORMATION_DISCLOSURE,
            STRIDECategory.DENIAL_OF_SERVICE,
        ],
        ComponentType.CACHE: [
            STRIDECategory.TAMPERING,
            STRIDECategory.INFORMATION_DISCLOSURE,
            STRIDECategory.DENIAL_OF_SERVICE,
        ],
        ComponentType.QUEUE: [
            STRIDECategory.TAMPERING,
            STRIDECategory.REPUDIATION,
            STRIDECategory.INFORMATION_DISCLOSURE,
            STRIDECategory.DENIAL_OF_SERVICE,
        ],
        ComponentType.CONTAINER: [
            STRIDECategory.TAMPERING,
            STRIDECategory.INFORMATION_DISCLOSURE,
            STRIDECategory.DENIAL_OF_SERVICE,
            STRIDECategory.ELEVATION_OF_PRIVILEGE,
        ],
        ComponentType.LAMBDA: [
            STRIDECategory.TAMPERING,
            STRIDECategory.INFORMATION_DISCLOSURE,
            STRIDECategory.DENIAL_OF_SERVICE,
            STRIDECategory.ELEVATION_OF_PRIVILEGE,
        ],
        ComponentType.CDN: [
            STRIDECategory.TAMPERING,
            STRIDECategory.INFORMATION_DISCLOSURE,
            STRIDECategory.DENIAL_OF_SERVICE,
        ],
    }

    @classmethod
    def get_applicable_categories(
        cls, component_type: ComponentType
    ) -> list[STRIDECategory]:
        """Get STRIDE categories applicable to a component type.

        Args:
            component_type: The type of component.

        Returns:
            List of applicable STRIDE categories.
        """
        return cls.COMPONENT_STRIDE_MAPPING.get(component_type, [])

    @classmethod
    def get_all_categories(cls) -> list[STRIDECategory]:
        """Get all STRIDE categories.

        Returns:
            List of all STRIDE categories.
        """
        return list(STRIDECategory)

    @classmethod
    def get_category_info(cls, category: STRIDECategory) -> dict[str, str]:
        """Get information about a STRIDE category.

        Args:
            category: The STRIDE category.

        Returns:
            Dictionary with name, description, and security property.
        """
        return {
            "name": STRIDE_NAMES[category],
            "description": STRIDE_DESCRIPTIONS[category],
            "security_property": STRIDE_SECURITY_PROPERTIES[category],
        }
