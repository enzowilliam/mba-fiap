#!/usr/bin/env python3
"""Generate synthetic architecture diagrams using REAL cloud provider icons."""

import argparse
import random
from pathlib import Path

from PIL import Image, ImageDraw

# Component types matching the detector
COMPONENT_TYPES = [
    "user",           # 0
    "server",         # 1
    "database",       # 2
    "api",            # 3
    "load_balancer",  # 4
    "firewall",       # 5
    "cloud_service",  # 6
    "storage",        # 7
    "cache",          # 8
    "queue",          # 9
    "container",      # 10
    "lambda",         # 11
    "cdn",            # 12
    "data_flow",      # 13 - drawn, not icon
    "trust_boundary", # 14 - drawn, not icon
]

# Icon directory
ICONS_DIR = Path(__file__).parent.parent / "data" / "icons" / "organized"


class RealIconDatasetGenerator:
    """Generates training dataset using real cloud provider icons."""

    def __init__(
        self,
        output_dir: str = "data/dataset",
        image_size: tuple[int, int] = (640, 640),
        icon_size: tuple[int, int] = (48, 48),
    ):
        self.output_dir = Path(output_dir)
        self.image_size = image_size
        self.icon_size = icon_size
        self.icons: dict[str, list[Image.Image]] = {}
        self._load_icons()

    def _load_icons(self) -> None:
        """Load all icons from organized directory."""
        print("Loading icons...")
        for comp_type in COMPONENT_TYPES[:13]:  # Skip data_flow and trust_boundary
            icon_dir = ICONS_DIR / comp_type
            if not icon_dir.exists():
                print(f"  Warning: No icons for {comp_type}")
                self.icons[comp_type] = []
                continue

            icons = []
            for icon_path in icon_dir.glob("*.png"):
                try:
                    icon = Image.open(icon_path).convert("RGBA")
                    # Resize to standard size
                    icon = icon.resize(self.icon_size, Image.Resampling.LANCZOS)
                    icons.append(icon)
                except Exception as e:
                    print(f"  Error loading {icon_path}: {e}")

            self.icons[comp_type] = icons
            print(f"  Loaded {len(icons)} icons for {comp_type}")

    def _get_random_icon(self, comp_type: str) -> Image.Image | None:
        """Get a random icon for a component type."""
        if comp_type not in self.icons or not self.icons[comp_type]:
            return None
        return random.choice(self.icons[comp_type]).copy()

    def _draw_trust_boundary(
        self,
        draw: ImageDraw.Draw,
        x: int,
        y: int,
        width: int,
        height: int,
    ) -> tuple[int, int, int, int]:
        """Draw a trust boundary rectangle."""
        color = random.choice(["#3498db", "#e74c3c", "#2ecc71", "#9b59b6"])
        # Dashed rectangle effect
        draw.rectangle([x, y, x + width, y + height], outline=color, width=2)
        draw.rectangle([x + 3, y + 3, x + width - 3, y + height - 3], outline=color, width=1)
        return (x, y, x + width, y + height)

    def _draw_data_flow(
        self,
        draw: ImageDraw.Draw,
        start: tuple[int, int],
        end: tuple[int, int],
    ) -> tuple[int, int, int, int]:
        """Draw a data flow arrow."""
        color = random.choice(["#34495e", "#7f8c8d", "#2c3e50"])
        draw.line([start, end], fill=color, width=2)

        # Arrowhead
        dx = end[0] - start[0]
        dy = end[1] - start[1]
        length = (dx**2 + dy**2) ** 0.5
        if length > 0:
            dx, dy = dx / length, dy / length
            arrow_size = 8
            draw.polygon(
                [
                    end,
                    (end[0] - arrow_size * dx + arrow_size * dy / 2, end[1] - arrow_size * dy - arrow_size * dx / 2),
                    (end[0] - arrow_size * dx - arrow_size * dy / 2, end[1] - arrow_size * dy + arrow_size * dx / 2),
                ],
                fill=color,
            )

        # Return bounding box of the flow
        min_x = min(start[0], end[0]) - 5
        min_y = min(start[1], end[1]) - 5
        max_x = max(start[0], end[0]) + 5
        max_y = max(start[1], end[1]) + 5
        return (min_x, min_y, max_x, max_y)

    def generate_diagram(self) -> tuple[Image.Image, list[tuple[int, float, float, float, float]]]:
        """Generate a single diagram with labels."""
        # Create white background
        bg_color = random.choice(["#ffffff", "#f5f5f5", "#fafafa", "#f0f0f0"])
        img = Image.new("RGBA", self.image_size, bg_color)
        draw = ImageDraw.Draw(img)

        labels: list[tuple[int, float, float, float, float]] = []
        placed_positions: list[tuple[int, int, int, int]] = []

        # Choose template
        template = random.choice([
            "three_tier",
            "microservices",
            "serverless",
            "web_app",
            "data_pipeline",
            "random",
        ])

        # Generate components based on template
        if template == "three_tier":
            components = self._template_three_tier()
        elif template == "microservices":
            components = self._template_microservices()
        elif template == "serverless":
            components = self._template_serverless()
        elif template == "web_app":
            components = self._template_web_app()
        elif template == "data_pipeline":
            components = self._template_data_pipeline()
        else:
            components = self._template_random()

        # Add trust boundaries (40% chance)
        if random.random() < 0.4:
            num_boundaries = random.randint(1, 3)
            for _ in range(num_boundaries):
                bw = random.randint(150, 400)
                bh = random.randint(150, 300)
                bx = random.randint(20, self.image_size[0] - bw - 20)
                by = random.randint(20, self.image_size[1] - bh - 20)
                bbox = self._draw_trust_boundary(draw, bx, by, bw, bh)
                # Add label for trust boundary
                labels.append(self._to_yolo_format(14, bbox))

        # Place components
        data_flow_connections: list[tuple[tuple[int, int], tuple[int, int]]] = []

        for comp_type, positions in components:
            for x, y in positions:
                # Get icon
                icon = self._get_random_icon(comp_type)
                if icon is None:
                    continue

                # Apply random variations
                if random.random() < 0.3:
                    # Random scale
                    scale = random.uniform(0.8, 1.3)
                    new_size = (int(self.icon_size[0] * scale), int(self.icon_size[1] * scale))
                    icon = icon.resize(new_size, Image.Resampling.LANCZOS)

                if random.random() < 0.2:
                    # Random rotation
                    angle = random.uniform(-15, 15)
                    icon = icon.rotate(angle, expand=True, resample=Image.Resampling.BICUBIC)

                # Calculate position
                iw, ih = icon.size
                px = max(0, min(x - iw // 2, self.image_size[0] - iw))
                py = max(0, min(y - ih // 2, self.image_size[1] - ih))

                # Check for overlap
                overlap = False
                new_bbox = (px, py, px + iw, py + ih)
                for placed in placed_positions:
                    if self._boxes_overlap(new_bbox, placed):
                        overlap = True
                        break

                if overlap:
                    continue

                # Paste icon
                img.paste(icon, (px, py), icon)
                placed_positions.append(new_bbox)

                # Add label
                class_id = COMPONENT_TYPES.index(comp_type)
                labels.append(self._to_yolo_format(class_id, new_bbox))

                # Store center for data flow connections
                center = (px + iw // 2, py + ih // 2)
                if len(placed_positions) > 1 and random.random() < 0.5:
                    # Connect to previous component
                    prev_bbox = placed_positions[-2]
                    prev_center = (
                        (prev_bbox[0] + prev_bbox[2]) // 2,
                        (prev_bbox[1] + prev_bbox[3]) // 2,
                    )
                    data_flow_connections.append((prev_center, center))

        # Draw data flows
        for start, end in data_flow_connections:
            bbox = self._draw_data_flow(draw, start, end)
            labels.append(self._to_yolo_format(13, bbox))

        # Convert to RGB
        img = img.convert("RGB")

        return img, labels

    def _boxes_overlap(self, box1: tuple, box2: tuple, margin: int = 5) -> bool:
        """Check if two boxes overlap."""
        return not (
            box1[2] + margin < box2[0] or
            box1[0] > box2[2] + margin or
            box1[3] + margin < box2[1] or
            box1[1] > box2[3] + margin
        )

    def _to_yolo_format(
        self,
        class_id: int,
        bbox: tuple[int, int, int, int],
    ) -> tuple[int, float, float, float, float]:
        """Convert bbox to YOLO format (normalized center x, y, width, height)."""
        x1, y1, x2, y2 = bbox
        cx = (x1 + x2) / 2 / self.image_size[0]
        cy = (y1 + y2) / 2 / self.image_size[1]
        w = (x2 - x1) / self.image_size[0]
        h = (y2 - y1) / self.image_size[1]
        return (class_id, cx, cy, w, h)

    def _template_three_tier(self) -> list[tuple[str, list[tuple[int, int]]]]:
        """Three-tier architecture: User -> API -> Server -> Database."""
        return [
            ("user", [(100, 320)]),
            ("api", [(250, 320)]),
            ("load_balancer", [(400, 250)]),
            ("server", [(500, 200), (500, 350), (500, 500)]),
            ("database", [(600, 320)]),
        ]

    def _template_microservices(self) -> list[tuple[str, list[tuple[int, int]]]]:
        """Microservices architecture."""
        return [
            ("user", [(80, 320)]),
            ("cdn", [(180, 320)]),
            ("api", [(280, 320)]),
            ("load_balancer", [(380, 320)]),
            ("container", [(480, 150), (480, 320), (480, 490)]),
            ("database", [(580, 150)]),
            ("cache", [(580, 320)]),
            ("queue", [(580, 490)]),
        ]

    def _template_serverless(self) -> list[tuple[str, list[tuple[int, int]]]]:
        """Serverless architecture."""
        return [
            ("user", [(80, 320)]),
            ("api", [(200, 320)]),
            ("lambda", [(350, 150), (350, 320), (350, 490)]),
            ("database", [(500, 200)]),
            ("storage", [(500, 440)]),
            ("queue", [(200, 150)]),
        ]

    def _template_web_app(self) -> list[tuple[str, list[tuple[int, int]]]]:
        """Web application architecture."""
        return [
            ("user", [(80, 320)]),
            ("firewall", [(180, 320)]),
            ("cdn", [(280, 320)]),
            ("load_balancer", [(380, 320)]),
            ("server", [(480, 200), (480, 440)]),
            ("cache", [(560, 320)]),
            ("database", [(560, 200), (560, 440)]),
        ]

    def _template_data_pipeline(self) -> list[tuple[str, list[tuple[int, int]]]]:
        """Data pipeline architecture."""
        return [
            ("storage", [(100, 320)]),
            ("lambda", [(220, 320)]),
            ("queue", [(340, 320)]),
            ("lambda", [(460, 320)]),
            ("database", [(580, 320)]),
        ]

    def _template_random(self) -> list[tuple[str, list[tuple[int, int]]]]:
        """Random placement of components."""
        components = []
        comp_types = random.sample(COMPONENT_TYPES[:13], k=random.randint(4, 8))

        for comp_type in comp_types:
            num = random.randint(1, 3)
            positions = [
                (
                    random.randint(60, self.image_size[0] - 60),
                    random.randint(60, self.image_size[1] - 60),
                )
                for _ in range(num)
            ]
            components.append((comp_type, positions))

        return components

    def generate_dataset(
        self,
        num_train: int = 700,
        num_val: int = 200,
        num_test: int = 100,
    ) -> None:
        """Generate full dataset."""
        # Create directories
        for split in ["train", "val", "test"]:
            (self.output_dir / "images" / split).mkdir(parents=True, exist_ok=True)
            (self.output_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

        splits = [
            ("train", num_train),
            ("val", num_val),
            ("test", num_test),
        ]

        for split, count in splits:
            print(f"\nGenerating {count} {split} images...")
            for i in range(count):
                img, labels = self.generate_diagram()

                # Save image
                img_path = self.output_dir / "images" / split / f"{split}_{i:04d}.png"
                img.save(img_path)

                # Save labels
                label_path = self.output_dir / "labels" / split / f"{split}_{i:04d}.txt"
                with open(label_path, "w") as f:
                    for label in labels:
                        f.write(f"{label[0]} {label[1]:.6f} {label[2]:.6f} {label[3]:.6f} {label[4]:.6f}\n")

                if (i + 1) % 100 == 0:
                    print(f"  Generated {i + 1}/{count}")

        # Create data.yaml
        yaml_content = f"""# Dataset configuration for YOLOv8
path: {self.output_dir.absolute()}
train: images/train
val: images/val
test: images/test

nc: {len(COMPONENT_TYPES)}
names: {COMPONENT_TYPES}
"""
        yaml_path = self.output_dir / "data.yaml"
        with open(yaml_path, "w") as f:
            f.write(yaml_content)

        print(f"\nDataset generated at: {self.output_dir}")
        print(f"Total images: {num_train + num_val + num_test}")
        print(f"Configuration: {yaml_path}")


def main():
    parser = argparse.ArgumentParser(description="Generate dataset with real icons")
    parser.add_argument("--output", default="data/dataset_real", help="Output directory")
    parser.add_argument("--train", type=int, default=700, help="Training images")
    parser.add_argument("--val", type=int, default=200, help="Validation images")
    parser.add_argument("--test", type=int, default=100, help="Test images")
    parser.add_argument("--size", type=int, default=640, help="Image size")
    parser.add_argument("--icon-size", type=int, default=48, help="Icon size")

    args = parser.parse_args()

    generator = RealIconDatasetGenerator(
        output_dir=args.output,
        image_size=(args.size, args.size),
        icon_size=(args.icon_size, args.icon_size),
    )

    generator.generate_dataset(
        num_train=args.train,
        num_val=args.val,
        num_test=args.test,
    )


if __name__ == "__main__":
    main()
