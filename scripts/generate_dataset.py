"""
Synthetic Architecture Diagram Dataset Generator

Generates architecture diagrams with automatic YOLO annotations for training.
Creates varied diagrams with different layouts, colors, positions, and complexity.
"""

import random
import json
from pathlib import Path
from dataclasses import dataclass
from PIL import Image, ImageDraw, ImageFont
from typing import Optional
import math

# Component class mapping (same as training/data.yaml)
CLASSES = {
    0: "user",
    1: "server",
    2: "database",
    3: "api",
    4: "load_balancer",
    5: "firewall",
    6: "cloud_service",
    7: "storage",
    8: "cache",
    9: "queue",
    10: "container",
    11: "lambda",
    12: "cdn",
    13: "data_flow",
    14: "trust_boundary",
}

# Reverse mapping
CLASS_TO_ID = {v: k for k, v in CLASSES.items()}


@dataclass
class Component:
    """Represents a component in the diagram."""
    class_id: int
    x: int
    y: int
    width: int
    height: int
    label: str
    color: str


@dataclass
class DataFlow:
    """Represents a connection between components."""
    start_x: int
    start_y: int
    end_x: int
    end_y: int


class DiagramGenerator:
    """Generates synthetic architecture diagrams with annotations."""

    # Color palettes for variation
    COLOR_PALETTES = [
        # AWS-like colors
        {"user": "#232F3E", "server": "#FF9900", "database": "#3B48CC",
         "api": "#FF4F8B", "load_balancer": "#8C4FFF", "firewall": "#DD344C",
         "storage": "#7AA116", "cache": "#C925D1", "queue": "#FF9900",
         "container": "#FF9900", "lambda": "#FF9900", "cdn": "#8C4FFF",
         "cloud_service": "#FF9900", "bg": "#FFFFFF", "boundary": "#232F3E"},
        # Azure-like colors
        {"user": "#0078D4", "server": "#0078D4", "database": "#0078D4",
         "api": "#50E6FF", "load_balancer": "#773ADC", "firewall": "#ED1C24",
         "storage": "#0078D4", "cache": "#FF8C00", "queue": "#0078D4",
         "container": "#326CE5", "lambda": "#0078D4", "cdn": "#0078D4",
         "cloud_service": "#0078D4", "bg": "#FFFFFF", "boundary": "#0078D4"},
        # GCP-like colors
        {"user": "#4285F4", "server": "#4285F4", "database": "#4285F4",
         "api": "#EA4335", "load_balancer": "#FBBC04", "firewall": "#EA4335",
         "storage": "#34A853", "cache": "#EA4335", "queue": "#4285F4",
         "container": "#4285F4", "lambda": "#4285F4", "cdn": "#4285F4",
         "cloud_service": "#4285F4", "bg": "#FFFFFF", "boundary": "#5F6368"},
        # Grayscale
        {"user": "#333333", "server": "#666666", "database": "#444444",
         "api": "#555555", "load_balancer": "#777777", "firewall": "#222222",
         "storage": "#888888", "cache": "#999999", "queue": "#666666",
         "container": "#555555", "lambda": "#666666", "cdn": "#777777",
         "cloud_service": "#666666", "bg": "#FFFFFF", "boundary": "#333333"},
        # Colorful
        {"user": "#2196F3", "server": "#4CAF50", "database": "#9C27B0",
         "api": "#FF5722", "load_balancer": "#00BCD4", "firewall": "#F44336",
         "storage": "#8BC34A", "cache": "#E91E63", "queue": "#3F51B5",
         "container": "#009688", "lambda": "#FFEB3B", "cdn": "#795548",
         "cloud_service": "#607D8B", "bg": "#FAFAFA", "boundary": "#212121"},
    ]

    # Component shapes and icons (simplified drawing)
    COMPONENT_CONFIGS = {
        "user": {"shape": "person", "min_size": 40, "max_size": 60},
        "server": {"shape": "rect", "min_size": 50, "max_size": 80},
        "database": {"shape": "cylinder", "min_size": 45, "max_size": 70},
        "api": {"shape": "hexagon", "min_size": 45, "max_size": 70},
        "load_balancer": {"shape": "diamond", "min_size": 40, "max_size": 60},
        "firewall": {"shape": "rect_border", "min_size": 50, "max_size": 70},
        "storage": {"shape": "folder", "min_size": 45, "max_size": 65},
        "cache": {"shape": "rect", "min_size": 40, "max_size": 60},
        "queue": {"shape": "arrow_rect", "min_size": 50, "max_size": 70},
        "container": {"shape": "rect_dashed", "min_size": 50, "max_size": 75},
        "lambda": {"shape": "lambda", "min_size": 40, "max_size": 60},
        "cdn": {"shape": "cloud", "min_size": 50, "max_size": 70},
        "cloud_service": {"shape": "cloud", "min_size": 55, "max_size": 80},
    }

    # Architecture templates
    TEMPLATES = [
        "three_tier",      # User -> Server -> Database
        "microservices",   # Multiple services with API gateway
        "serverless",      # Lambda functions with API
        "web_app",         # CDN -> LB -> Servers -> DB
        "data_pipeline",   # Queue -> Lambda -> Storage
        "secure_app",      # Firewall -> LB -> Servers
        "cache_layer",     # Server -> Cache -> Database
        "random",          # Random placement
    ]

    def __init__(self, output_dir: str, image_size: tuple = (640, 640)):
        self.output_dir = Path(output_dir)
        self.image_size = image_size
        self.images_dir = self.output_dir / "images"
        self.labels_dir = self.output_dir / "labels"

        # Create directories
        for split in ["train", "val", "test"]:
            (self.images_dir / split).mkdir(parents=True, exist_ok=True)
            (self.labels_dir / split).mkdir(parents=True, exist_ok=True)

    def generate_dataset(self,
                         num_train: int = 700,
                         num_val: int = 200,
                         num_test: int = 100) -> dict:
        """Generate complete dataset with train/val/test splits."""

        stats = {"train": 0, "val": 0, "test": 0, "total_components": 0}

        print(f"Generating {num_train + num_val + num_test} synthetic diagrams...")
        print()

        # Generate training set
        print(f"Generating {num_train} training images...")
        for i in range(num_train):
            components = self._generate_diagram(f"train_{i:04d}", "train")
            stats["total_components"] += len(components)
            stats["train"] += 1
            if (i + 1) % 100 == 0:
                print(f"  {i + 1}/{num_train} complete")

        # Generate validation set
        print(f"Generating {num_val} validation images...")
        for i in range(num_val):
            components = self._generate_diagram(f"val_{i:04d}", "val")
            stats["total_components"] += len(components)
            stats["val"] += 1
            if (i + 1) % 50 == 0:
                print(f"  {i + 1}/{num_val} complete")

        # Generate test set
        print(f"Generating {num_test} test images...")
        for i in range(num_test):
            components = self._generate_diagram(f"test_{i:04d}", "test")
            stats["total_components"] += len(components)
            stats["test"] += 1
            if (i + 1) % 50 == 0:
                print(f"  {i + 1}/{num_test} complete")

        print()
        print(f"Dataset generation complete!")
        print(f"  Training images: {stats['train']}")
        print(f"  Validation images: {stats['val']}")
        print(f"  Test images: {stats['test']}")
        print(f"  Total components: {stats['total_components']}")

        return stats

    def _generate_diagram(self, name: str, split: str) -> list[Component]:
        """Generate a single diagram with annotations."""

        # Random configuration
        palette = random.choice(self.COLOR_PALETTES)
        template = random.choice(self.TEMPLATES)
        complexity = random.choice(["simple", "medium", "complex"])

        # Create image
        bg_color = palette["bg"]
        img = Image.new("RGB", self.image_size, bg_color)
        draw = ImageDraw.Draw(img)

        # Generate components based on template
        components = self._create_components(template, complexity, palette)

        # Draw trust boundary (optional, 40% chance)
        boundaries = []
        if random.random() < 0.4 and len(components) > 2:
            boundaries = self._draw_trust_boundaries(draw, components, palette)

        # Draw data flows (connections)
        flows = self._draw_data_flows(draw, components, palette)

        # Draw components
        for comp in components:
            self._draw_component(draw, comp)

        # Save image
        img_path = self.images_dir / split / f"{name}.png"
        img.save(img_path)

        # Generate YOLO annotations
        annotations = self._generate_annotations(components, boundaries)
        label_path = self.labels_dir / split / f"{name}.txt"
        with open(label_path, "w") as f:
            f.write("\n".join(annotations))

        return components

    def _create_components(self, template: str, complexity: str, palette: dict) -> list[Component]:
        """Create component list based on template and complexity."""

        components = []
        w, h = self.image_size
        margin = 50

        # Number of components based on complexity
        if complexity == "simple":
            num_components = random.randint(3, 5)
        elif complexity == "medium":
            num_components = random.randint(5, 8)
        else:
            num_components = random.randint(8, 12)

        if template == "three_tier":
            # Classic 3-tier: User -> Server -> Database
            components.append(self._create_component("user", w//2, 80, palette))
            components.append(self._create_component("server", w//2, h//2, palette))
            components.append(self._create_component("database", w//2, h - 100, palette))

            # Add extras based on complexity
            if complexity in ["medium", "complex"]:
                components.append(self._create_component("load_balancer", w//2, 180, palette))
            if complexity == "complex":
                components.append(self._create_component("cache", w - 120, h//2, palette))
                components.append(self._create_component("server", w//4, h//2, palette))

        elif template == "microservices":
            # API Gateway + multiple services
            components.append(self._create_component("user", 80, h//2, palette))
            components.append(self._create_component("api", 200, h//2, palette))

            # Multiple services
            num_services = min(num_components - 2, 5)
            for i in range(num_services):
                y_pos = 100 + (i * (h - 200) // max(num_services - 1, 1))
                service_type = random.choice(["server", "container", "lambda"])
                components.append(self._create_component(service_type, 400, y_pos, palette))

            # Database
            components.append(self._create_component("database", w - 100, h//2, palette))

        elif template == "serverless":
            # Lambda-based architecture
            components.append(self._create_component("api", 100, h//2, palette))
            components.append(self._create_component("lambda", 250, h//3, palette))
            components.append(self._create_component("lambda", 250, 2*h//3, palette))
            components.append(self._create_component("database", 400, h//3, palette))
            components.append(self._create_component("storage", 400, 2*h//3, palette))

            if complexity == "complex":
                components.append(self._create_component("queue", 550, h//2, palette))
                components.append(self._create_component("lambda", 550, h//3, palette))

        elif template == "web_app":
            # Full web application
            components.append(self._create_component("user", 80, h//2, palette))
            components.append(self._create_component("cdn", 180, h//2, palette))
            components.append(self._create_component("load_balancer", 300, h//2, palette))
            components.append(self._create_component("server", 420, h//3, palette))
            components.append(self._create_component("server", 420, 2*h//3, palette))
            components.append(self._create_component("database", 540, h//2, palette))

        elif template == "data_pipeline":
            # Data processing pipeline
            components.append(self._create_component("queue", 100, h//2, palette))
            components.append(self._create_component("lambda", 220, h//2, palette))
            components.append(self._create_component("storage", 340, h//3, palette))
            components.append(self._create_component("database", 340, 2*h//3, palette))

            if complexity in ["medium", "complex"]:
                components.append(self._create_component("cache", 460, h//2, palette))

        elif template == "secure_app":
            # Security-focused architecture
            components.append(self._create_component("user", 80, h//2, palette))
            components.append(self._create_component("firewall", 180, h//2, palette))
            components.append(self._create_component("load_balancer", 300, h//2, palette))
            components.append(self._create_component("server", 420, h//2, palette))
            components.append(self._create_component("database", 540, h//2, palette))

        elif template == "cache_layer":
            # Caching architecture
            components.append(self._create_component("server", 150, h//2, palette))
            components.append(self._create_component("cache", 300, h//3, palette))
            components.append(self._create_component("database", 450, h//2, palette))
            components.append(self._create_component("storage", 300, 2*h//3, palette))

        else:  # random
            # Random placement
            placed = []
            for _ in range(num_components):
                comp_type = random.choice(list(self.COMPONENT_CONFIGS.keys()))

                # Find non-overlapping position
                for _ in range(20):  # Max attempts
                    x = random.randint(margin + 50, w - margin - 50)
                    y = random.randint(margin + 50, h - margin - 50)

                    # Check overlap
                    overlap = False
                    for px, py in placed:
                        if abs(x - px) < 100 and abs(y - py) < 100:
                            overlap = True
                            break

                    if not overlap:
                        placed.append((x, y))
                        components.append(self._create_component(comp_type, x, y, palette))
                        break

        return components

    def _create_component(self, comp_type: str, x: int, y: int, palette: dict) -> Component:
        """Create a single component."""
        config = self.COMPONENT_CONFIGS[comp_type]
        size = random.randint(config["min_size"], config["max_size"])

        # Add some position randomness
        x += random.randint(-20, 20)
        y += random.randint(-20, 20)

        return Component(
            class_id=CLASS_TO_ID[comp_type],
            x=x,
            y=y,
            width=size,
            height=size,
            label=comp_type,
            color=palette.get(comp_type, "#666666")
        )

    def _draw_component(self, draw: ImageDraw.Draw, comp: Component) -> None:
        """Draw a component on the image."""

        x, y, w, h = comp.x, comp.y, comp.width, comp.height
        color = comp.color
        label = comp.label

        # Bounding box
        x1, y1 = x - w//2, y - h//2
        x2, y2 = x + w//2, y + h//2

        config = self.COMPONENT_CONFIGS.get(label, {"shape": "rect"})
        shape = config["shape"]

        if shape == "person":
            # Simple person icon
            head_r = w // 4
            draw.ellipse([x - head_r, y1, x + head_r, y1 + head_r*2], fill=color)
            draw.polygon([
                (x, y1 + head_r*2),
                (x - w//3, y2),
                (x + w//3, y2)
            ], fill=color)

        elif shape == "cylinder":
            # Database cylinder
            ellipse_h = h // 5
            draw.ellipse([x1, y1, x2, y1 + ellipse_h], fill=color)
            draw.rectangle([x1, y1 + ellipse_h//2, x2, y2 - ellipse_h//2], fill=color)
            draw.ellipse([x1, y2 - ellipse_h, x2, y2], fill=color)
            # Top ellipse outline
            draw.ellipse([x1, y1, x2, y1 + ellipse_h], outline="white", width=2)

        elif shape == "hexagon":
            # API hexagon
            points = []
            for i in range(6):
                angle = i * 60 - 30
                px = x + w//2 * math.cos(math.radians(angle))
                py = y + h//2 * math.sin(math.radians(angle))
                points.append((px, py))
            draw.polygon(points, fill=color, outline="white")

        elif shape == "diamond":
            # Load balancer diamond
            points = [(x, y1), (x2, y), (x, y2), (x1, y)]
            draw.polygon(points, fill=color, outline="white")

        elif shape == "cloud":
            # Cloud shape (simplified)
            r = w // 3
            draw.ellipse([x - r, y - r//2, x + r, y + r], fill=color)
            draw.ellipse([x1, y - r//3, x1 + r*1.5, y + r], fill=color)
            draw.ellipse([x2 - r*1.5, y - r//3, x2, y + r], fill=color)

        elif shape == "lambda":
            # Lambda symbol in box
            draw.rectangle([x1, y1, x2, y2], fill=color, outline="white")
            # Draw lambda symbol
            draw.text((x - 5, y - 8), "λ", fill="white")

        elif shape == "folder":
            # Folder/storage
            tab_w = w // 3
            tab_h = h // 5
            draw.rectangle([x1, y1 + tab_h, x2, y2], fill=color)
            draw.rectangle([x1, y1, x1 + tab_w, y1 + tab_h], fill=color)

        elif shape == "arrow_rect":
            # Queue with arrow
            draw.rectangle([x1, y1, x2, y2], fill=color, outline="white")
            # Arrow inside
            arrow_y = y
            draw.line([(x1 + 5, arrow_y), (x2 - 10, arrow_y)], fill="white", width=2)
            draw.polygon([(x2 - 10, arrow_y - 5), (x2 - 5, arrow_y), (x2 - 10, arrow_y + 5)], fill="white")

        elif shape == "rect_dashed":
            # Container with dashed border
            draw.rectangle([x1, y1, x2, y2], fill=color)
            # Dashed border effect
            for i in range(0, w, 8):
                draw.line([(x1 + i, y1), (x1 + i + 4, y1)], fill="white", width=2)
                draw.line([(x1 + i, y2), (x1 + i + 4, y2)], fill="white", width=2)

        elif shape == "rect_border":
            # Firewall with thick border
            draw.rectangle([x1, y1, x2, y2], fill=color, outline="white", width=3)
            # X pattern
            draw.line([(x1 + 5, y1 + 5), (x2 - 5, y2 - 5)], fill="white", width=2)
            draw.line([(x2 - 5, y1 + 5), (x1 + 5, y2 - 5)], fill="white", width=2)

        else:  # rect
            draw.rectangle([x1, y1, x2, y2], fill=color, outline="white", width=2)

        # Add label below component (50% chance)
        if random.random() < 0.5:
            try:
                draw.text((x - 15, y2 + 5), label[:6], fill="#333333")
            except:
                pass

    def _draw_data_flows(self, draw: ImageDraw.Draw, components: list[Component], palette: dict) -> list:
        """Draw connections between components."""
        flows = []

        if len(components) < 2:
            return flows

        # Connect sequential components
        for i in range(len(components) - 1):
            if random.random() < 0.8:  # 80% chance of connection
                c1, c2 = components[i], components[i + 1]
                self._draw_arrow(draw, c1.x, c1.y, c2.x, c2.y, palette)
                flows.append(DataFlow(c1.x, c1.y, c2.x, c2.y))

        # Add some random connections
        if len(components) > 3 and random.random() < 0.3:
            c1 = random.choice(components)
            c2 = random.choice(components)
            if c1 != c2:
                self._draw_arrow(draw, c1.x, c1.y, c2.x, c2.y, palette)
                flows.append(DataFlow(c1.x, c1.y, c2.x, c2.y))

        return flows

    def _draw_arrow(self, draw: ImageDraw.Draw, x1: int, y1: int, x2: int, y2: int, palette: dict) -> None:
        """Draw an arrow between two points."""
        color = "#666666"

        # Main line
        draw.line([(x1, y1), (x2, y2)], fill=color, width=2)

        # Arrowhead
        angle = math.atan2(y2 - y1, x2 - x1)
        arrow_len = 10
        arrow_angle = math.pi / 6

        ax1 = x2 - arrow_len * math.cos(angle - arrow_angle)
        ay1 = y2 - arrow_len * math.sin(angle - arrow_angle)
        ax2 = x2 - arrow_len * math.cos(angle + arrow_angle)
        ay2 = y2 - arrow_len * math.sin(angle + arrow_angle)

        draw.polygon([(x2, y2), (ax1, ay1), (ax2, ay2)], fill=color)

    def _draw_trust_boundaries(self, draw: ImageDraw.Draw, components: list[Component], palette: dict) -> list:
        """Draw trust boundary boxes around groups of components."""
        boundaries = []

        if len(components) < 3:
            return boundaries

        # Select subset of components for boundary
        boundary_components = random.sample(components, k=random.randint(2, min(len(components), 5)))

        # Calculate bounding box
        min_x = min(c.x - c.width//2 for c in boundary_components) - 20
        max_x = max(c.x + c.width//2 for c in boundary_components) + 20
        min_y = min(c.y - c.height//2 for c in boundary_components) - 20
        max_y = max(c.y + c.height//2 for c in boundary_components) + 20

        # Draw dashed rectangle
        boundary_color = palette.get("boundary", "#333333")

        # Draw dashed lines
        dash_len = 10
        for i in range(int(min_x), int(max_x), dash_len * 2):
            draw.line([(i, min_y), (min(i + dash_len, max_x), min_y)], fill=boundary_color, width=2)
            draw.line([(i, max_y), (min(i + dash_len, max_x), max_y)], fill=boundary_color, width=2)
        for i in range(int(min_y), int(max_y), dash_len * 2):
            draw.line([(min_x, i), (min_x, min(i + dash_len, max_y))], fill=boundary_color, width=2)
            draw.line([(max_x, i), (max_x, min(i + dash_len, max_y))], fill=boundary_color, width=2)

        # Create boundary component for annotation
        boundaries.append(Component(
            class_id=CLASS_TO_ID["trust_boundary"],
            x=int((min_x + max_x) / 2),
            y=int((min_y + max_y) / 2),
            width=int(max_x - min_x),
            height=int(max_y - min_y),
            label="trust_boundary",
            color=boundary_color
        ))

        return boundaries

    def _generate_annotations(self, components: list[Component], boundaries: list[Component] = None) -> list[str]:
        """Generate YOLO format annotations."""
        annotations = []
        w, h = self.image_size

        all_components = components + (boundaries or [])

        for comp in all_components:
            # YOLO format: class_id center_x center_y width height (normalized)
            center_x = comp.x / w
            center_y = comp.y / h
            box_w = comp.width / w
            box_h = comp.height / h

            # Clamp values
            center_x = max(0, min(1, center_x))
            center_y = max(0, min(1, center_y))
            box_w = max(0, min(1, box_w))
            box_h = max(0, min(1, box_h))

            annotations.append(f"{comp.class_id} {center_x:.6f} {center_y:.6f} {box_w:.6f} {box_h:.6f}")

        return annotations


def main():
    """Generate the synthetic dataset."""
    import argparse

    parser = argparse.ArgumentParser(description="Generate synthetic architecture diagram dataset")
    parser.add_argument("--output", "-o", default="data/dataset", help="Output directory")
    parser.add_argument("--train", type=int, default=700, help="Number of training images")
    parser.add_argument("--val", type=int, default=200, help="Number of validation images")
    parser.add_argument("--test", type=int, default=100, help="Number of test images")
    parser.add_argument("--size", type=int, default=640, help="Image size (square)")

    args = parser.parse_args()

    print("=" * 60)
    print("Synthetic Architecture Diagram Dataset Generator")
    print("=" * 60)
    print()

    generator = DiagramGenerator(
        output_dir=args.output,
        image_size=(args.size, args.size)
    )

    stats = generator.generate_dataset(
        num_train=args.train,
        num_val=args.val,
        num_test=args.test
    )

    print()
    print(f"Dataset saved to: {args.output}")
    print()
    print("Next steps:")
    print("  1. Review generated images in data/dataset/images/")
    print("  2. Train the model: python -m training.train")


if __name__ == "__main__":
    main()
