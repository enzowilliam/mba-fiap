import logging
import os
import sys
from pathlib import Path

import click
from dotenv import load_dotenv

load_dotenv()


def setup_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    log_level = os.getenv("LOG_LEVEL", "INFO").upper()
    if not verbose:
        level = getattr(logging, log_level, logging.INFO)

    logging.basicConfig(
        level=level,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        handlers=[logging.StreamHandler(sys.stdout)],
    )


def print_banner() -> None:
    click.echo(click.style("""
╔═══════════════════════════════════════════════════════════╗
║      AI-Based Threat Modeling System (STRIDE)             ║
║              FIAP PosTech Hackathon 2026                  ║
╚═══════════════════════════════════════════════════════════╝
""", fg="cyan"))


@click.group()
@click.version_option(version="1.0.0")
def cli() -> None:
    pass


@cli.command()
@click.argument("image_path", type=click.Path(exists=True))
@click.option(
    "--output", "-o",
    type=click.Path(),
    default=None,
    help="Output directory for the report (default: ./outputs)",
)
@click.option(
    "--confidence", "-c",
    type=float,
    default=None,
    help="Detection confidence threshold (default: 0.5)",
)
@click.option(
    "--model", "-m",
    type=click.Path(),
    default=None,
    help="Path to custom model weights",
)
@click.option(
    "--verbose", "-v",
    is_flag=True,
    default=False,
    help="Enable verbose output",
)
@click.option(
    "--no-llm",
    is_flag=True,
    default=False,
    help="Skip LLM enhancement (use static threats only)",
)
@click.option(
    "--mock",
    is_flag=True,
    default=False,
    help="Use mock detection (for testing without trained model)",
)
def analyze(
    image_path: str,
    output: str | None,
    confidence: float | None,
    model: str | None,
    verbose: bool,
    no_llm: bool,
    mock: bool,
) -> None:
    print_banner()
    setup_logging(verbose)
    logger = logging.getLogger(__name__)

    # Validate image path
    image_file = Path(image_path)
    if not image_file.exists():
        click.echo(click.style(f"Error: Image not found: {image_path}", fg="red"))
        sys.exit(1)

    valid_extensions = {".png", ".jpg", ".jpeg"}
    if image_file.suffix.lower() not in valid_extensions:
        click.echo(
            click.style(
                f"Error: Invalid image format. Supported: {', '.join(valid_extensions)}",
                fg="red",
            )
        )
        sys.exit(1)

    # Get configuration from environment or arguments
    output_dir = output or os.getenv("OUTPUT_DIR", "./outputs")
    confidence_threshold = confidence or float(os.getenv("CONFIDENCE_THRESHOLD", "0.5"))
    model_path = model or os.getenv("MODEL_PATH")

    click.echo(f"Analyzing: {click.style(str(image_file), fg='yellow')}")
    click.echo("")

    # Import modules (after banner to show quickly)
    from src.analyzer.gemini_client import GeminiClient
    from src.analyzer.threat_analyzer import ThreatAnalyzer
    from src.detector.yolo_detector import YOLODetector
    from src.reporter.markdown_reporter import MarkdownReporter

    try:
        # Step 1: Component Detection
        click.echo(click.style("Step 1/3: Detecting Components...", fg="blue"))

        detector = YOLODetector(
            model_path=model_path,
            confidence_threshold=confidence_threshold,
        )

        if mock:
            click.echo("  Using mock detection mode")
            detection_result = detector.detect_mock(str(image_file))
        else:
            detection_result = detector.detect(str(image_file))

        click.echo(
            click.style(
                f"  Detected {detection_result.component_count} components",
                fg="green",
            )
        )

        # Save annotated image
        from datetime import datetime
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        annotated_filename = f"annotated_{image_file.stem}_{timestamp}.png"
        annotated_path = Path(output_dir) / annotated_filename
        detector.save_annotated_image(detection_result, str(annotated_path))
        click.echo(
            click.style(f"  Annotated image saved: {annotated_path}", fg="green")
        )

        # Display detected components
        click.echo("")
        click.echo(click.style("Detected Components:", fg="cyan"))
        for component in detection_result.components:
            confidence_str = f"{component.confidence * 100:.1f}%"
            click.echo(f"  - {component.display_name} ({confidence_str})")

        if detection_result.data_flows:
            click.echo(f"  Data Flows: {detection_result.data_flow_count}")
        if detection_result.trust_boundaries:
            click.echo(f"  Trust Boundaries: {detection_result.trust_boundary_count}")

        click.echo("")

        # Step 2: Threat Analysis
        click.echo(click.style("Step 2/3: Analyzing Threats (STRIDE)...", fg="blue"))

        gemini_client = None
        if not no_llm:
            gemini_client = GeminiClient()
            if gemini_client.is_available:
                click.echo("  LLM enhancement enabled")
            else:
                click.echo("  LLM not available, using static analysis")

        analyzer = ThreatAnalyzer(
            gemini_client=gemini_client,
            use_llm=not no_llm,
        )

        analysis_result = analyzer.analyze(detection_result)

        click.echo(
            click.style(
                f"  Identified {analysis_result.total_threats} threats",
                fg="green",
            )
        )

        # Display threat summary
        critical_count = len(analysis_result.critical_threats)
        high_count = len(analysis_result.high_threats)

        if critical_count > 0:
            click.echo(
                click.style(f"  Critical threats: {critical_count}", fg="red")
            )
        if high_count > 0:
            click.echo(
                click.style(f"  High-risk threats: {high_count}", fg="yellow")
            )

        click.echo("")

        # Step 3: Report Generation
        click.echo(click.style("Step 3/3: Generating Report...", fg="blue"))

        reporter = MarkdownReporter(output_dir=output_dir)
        report_path = reporter.generate_report(detection_result, analysis_result)

        click.echo("")
        click.echo(click.style("=" * 50, fg="cyan"))
        click.echo(click.style("Analysis Complete!", fg="green", bold=True))
        click.echo(click.style("=" * 50, fg="cyan"))
        click.echo("")
        click.echo(f"Report saved to: {click.style(report_path, fg='yellow', bold=True)}")
        click.echo(f"Annotated image: {click.style(str(annotated_path), fg='yellow', bold=True)}")
        click.echo("")

        # Summary statistics
        click.echo(click.style("Summary:", fg="cyan"))
        click.echo(f"  Components detected: {detection_result.component_count}")
        click.echo(f"  Data flows: {detection_result.data_flow_count}")
        click.echo(f"  Trust boundaries: {detection_result.trust_boundary_count}")
        click.echo(f"  Total threats: {analysis_result.total_threats}")
        click.echo(f"  Critical/High risks: {critical_count + high_count}")

    except FileNotFoundError as e:
        click.echo(click.style(f"Error: {e}", fg="red"))
        sys.exit(1)
    except Exception as e:
        logger.exception("Analysis failed")
        click.echo(click.style(f"Error: {e}", fg="red"))
        if verbose:
            import traceback
            traceback.print_exc()
        sys.exit(1)


@cli.command()
def info() -> None:
    """Display system information and configuration."""
    print_banner()

    click.echo(click.style("Configuration:", fg="cyan"))
    click.echo(f"  Model Path: {os.getenv('MODEL_PATH', 'Not set (using default)')}")
    click.echo(f"  Confidence Threshold: {os.getenv('CONFIDENCE_THRESHOLD', '0.5')}")
    click.echo(f"  Output Directory: {os.getenv('OUTPUT_DIR', './outputs')}")
    click.echo(f"  Log Level: {os.getenv('LOG_LEVEL', 'INFO')}")

    # Check Gemini API key
    api_key = os.getenv("GEMINI_API_KEY")
    if api_key:
        click.echo(
            click.style("  Gemini API Key: Configured", fg="green")
        )
    else:
        click.echo(
            click.style("  Gemini API Key: Not configured", fg="yellow")
        )

    click.echo("")
    click.echo(click.style("Supported Component Types:", fg="cyan"))
    from src.detector.component import COMPONENT_NAMES
    for component_type, name in COMPONENT_NAMES.items():
        click.echo(f"  - {name} ({component_type.value})")


@cli.command()
@click.argument("output_dir", type=click.Path(), default="./outputs")
def list_reports(output_dir: str) -> None:
    """List generated threat reports.

    OUTPUT_DIR: Directory containing reports (default: ./outputs)
    """
    output_path = Path(output_dir)

    if not output_path.exists():
        click.echo(f"Directory not found: {output_dir}")
        return

    reports = list(output_path.glob("threat_report_*.md"))

    if not reports:
        click.echo("No reports found.")
        return

    click.echo(click.style(f"Found {len(reports)} report(s):", fg="cyan"))
    click.echo("")

    for report in sorted(reports, reverse=True):
        stat = report.stat()
        size_kb = stat.st_size / 1024
        click.echo(f"  {report.name} ({size_kb:.1f} KB)")


if __name__ == "__main__":
    cli()
