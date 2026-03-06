"""Data classes for detected architecture components."""

from enum import Enum

from pydantic import BaseModel, Field


class ComponentType(str, Enum):
    """Types of detectable architecture components."""

    USER = "user"
    SERVER = "server"
    DATABASE = "database"
    API = "api"
    LOAD_BALANCER = "load_balancer"
    FIREWALL = "firewall"
    CLOUD_SERVICE = "cloud_service"
    STORAGE = "storage"
    CACHE = "cache"
    QUEUE = "queue"
    CONTAINER = "container"
    LAMBDA = "lambda"
    CDN = "cdn"
    DATA_FLOW = "data_flow"
    TRUST_BOUNDARY = "trust_boundary"


# Mapping from class ID to component type
CLASS_ID_TO_TYPE: dict[int, ComponentType] = {
    0: ComponentType.USER,
    1: ComponentType.SERVER,
    2: ComponentType.DATABASE,
    3: ComponentType.API,
    4: ComponentType.LOAD_BALANCER,
    5: ComponentType.FIREWALL,
    6: ComponentType.CLOUD_SERVICE,
    7: ComponentType.STORAGE,
    8: ComponentType.CACHE,
    9: ComponentType.QUEUE,
    10: ComponentType.CONTAINER,
    11: ComponentType.LAMBDA,
    12: ComponentType.CDN,
    13: ComponentType.DATA_FLOW,
    14: ComponentType.TRUST_BOUNDARY,
}

# Component type names for display
COMPONENT_NAMES: dict[ComponentType, str] = {
    ComponentType.USER: "User",
    ComponentType.SERVER: "Server",
    ComponentType.DATABASE: "Database",
    ComponentType.API: "API Gateway",
    ComponentType.LOAD_BALANCER: "Load Balancer",
    ComponentType.FIREWALL: "Firewall",
    ComponentType.CLOUD_SERVICE: "Cloud Service",
    ComponentType.STORAGE: "Storage",
    ComponentType.CACHE: "Cache",
    ComponentType.QUEUE: "Message Queue",
    ComponentType.CONTAINER: "Container",
    ComponentType.LAMBDA: "Serverless Function",
    ComponentType.CDN: "CDN",
    ComponentType.DATA_FLOW: "Data Flow",
    ComponentType.TRUST_BOUNDARY: "Trust Boundary",
}


class BoundingBox(BaseModel):
    """Bounding box coordinates for detected component."""

    x1: float = Field(..., description="Left x coordinate")
    y1: float = Field(..., description="Top y coordinate")
    x2: float = Field(..., description="Right x coordinate")
    y2: float = Field(..., description="Bottom y coordinate")

    @property
    def width(self) -> float:
        """Width of bounding box."""
        return self.x2 - self.x1

    @property
    def height(self) -> float:
        """Height of bounding box."""
        return self.y2 - self.y1

    @property
    def center(self) -> tuple[float, float]:
        """Center point of bounding box."""
        return ((self.x1 + self.x2) / 2, (self.y1 + self.y2) / 2)


class Component(BaseModel):
    """A detected architecture component."""

    id: str = Field(..., description="Unique identifier for the component")
    type: ComponentType = Field(..., description="Type of component")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Detection confidence")
    bbox: BoundingBox = Field(..., description="Bounding box location")
    label: str | None = Field(None, description="Optional label from diagram")

    @property
    def display_name(self) -> str:
        """Human-readable name for the component."""
        return COMPONENT_NAMES.get(self.type, self.type.value)


class DataFlow(BaseModel):
    """A detected data flow between components."""

    id: str = Field(..., description="Unique identifier for the data flow")
    source_id: str | None = Field(None, description="Source component ID")
    target_id: str | None = Field(None, description="Target component ID")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Detection confidence")
    bbox: BoundingBox = Field(..., description="Bounding box of the flow arrow")
    bidirectional: bool = Field(False, description="Whether flow is bidirectional")


class TrustBoundary(BaseModel):
    """A detected trust boundary in the architecture."""

    id: str = Field(..., description="Unique identifier for the trust boundary")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Detection confidence")
    bbox: BoundingBox = Field(..., description="Bounding box of the boundary")
    component_ids: list[str] = Field(
        default_factory=list, description="IDs of components within this boundary"
    )
    name: str | None = Field(None, description="Name of the trust zone")


class DetectionResult(BaseModel):
    """Complete detection results for an architecture diagram."""

    image_path: str = Field(..., description="Path to the analyzed image")
    image_width: int = Field(..., description="Image width in pixels")
    image_height: int = Field(..., description="Image height in pixels")
    components: list[Component] = Field(
        default_factory=list, description="Detected components"
    )
    data_flows: list[DataFlow] = Field(
        default_factory=list, description="Detected data flows"
    )
    trust_boundaries: list[TrustBoundary] = Field(
        default_factory=list, description="Detected trust boundaries"
    )

    @property
    def component_count(self) -> int:
        """Total number of detected components (excluding flows and boundaries)."""
        return len(self.components)

    @property
    def data_flow_count(self) -> int:
        """Total number of detected data flows."""
        return len(self.data_flows)

    @property
    def trust_boundary_count(self) -> int:
        """Total number of detected trust boundaries."""
        return len(self.trust_boundaries)

    def get_components_by_type(self, component_type: ComponentType) -> list[Component]:
        """Get all components of a specific type."""
        return [c for c in self.components if c.type == component_type]

    def get_component_by_id(self, component_id: str) -> Component | None:
        """Get a component by its ID."""
        for component in self.components:
            if component.id == component_id:
                return component
        return None
