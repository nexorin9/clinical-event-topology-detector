"""Clinical Event Topology Detector - Python CLI.

Command-line interface for end-to-end analysis of electronic medical records:
parsing -> event extraction -> relation extraction -> graph building -> anomaly detection -> reporting -> visualization.

Usage:
    python -m src.cli --input data/sample_emr.txt --output output/
    python -m src.cli --input data/sample_emr.txt --format json --no-viz
    python -m src.cli --input data/sample_emr.txt --api-key sk-xxx --verbose
"""
import argparse
import json
import sys
import traceback
from pathlib import Path
from typing import Optional

from tqdm import tqdm

from src.config import (
    OUTPUT_DIR,
    DEFAULT_REPORT_FORMAT,
    SUPPORTED_REPORT_FORMATS,
    setup_logger,
    LOG_LEVEL,
)
from src.emr_parser import EMRParser
from src.event_extractor import EventExtractor
from src.relation_extractor import RelationExtractor
from src.graph_builder import TopologyBuilder
from src.anomaly_detectors import detect_all_anomalies, AnomalyReport
from src.report_generator import AnomalyReporter
from src.visualizer import GraphVisualizer

logger = setup_logger(__name__)


# ============================================================================
# Argument Validation
# ============================================================================

def validate_args(args: argparse.Namespace) -> tuple[bool, str]:
    """Validate command-line arguments.

    Args:
        args: Parsed argument namespace

    Returns:
        Tuple of (is_valid, error_message)
    """
    # Check input file exists
    input_path = Path(args.input)
    if not input_path.exists():
        return False, f"Input file not found: {args.input}"

    if not input_path.is_file():
        return False, f"Input must be a file: {args.input}"

    # Check supported input formats
    suffix = input_path.suffix.lower()
    if suffix not in ['.txt', '.json']:
        return False, f"Unsupported input format: {suffix}. Use .txt or .json"

    # Check output format
    if args.format not in SUPPORTED_REPORT_FORMATS:
        return False, (
            f"Unsupported output format: {args.format}. "
            f"Use one of: {', '.join(SUPPORTED_REPORT_FORMATS)}"
        )

    # Check output directory is writable (try to create if not exists)
    output_path = Path(args.output)
    try:
        output_path.mkdir(parents=True, exist_ok=True)
    except PermissionError:
        return False, f"Cannot create output directory: {args.output}"

    # Validate input file content
    try:
        from src.emr_parser import EMRParser
        parser = EMRParser()

        if suffix == '.txt':
            with open(input_path, 'r', encoding='utf-8') as f:
                raw_text = f.read()
        else:
            import json
            with open(input_path, 'r', encoding='utf-8') as f:
                json.load(f)
            raw_text = None

        if raw_text:
            is_valid, errors = parser.validate_text(raw_text)
            if not is_valid:
                return False, f"Input validation failed: {'; '.join(errors)}"
    except UnicodeDecodeError as e:
        return False, f"File encoding error (expected UTF-8): {e}"
    except json.JSONDecodeError as e:
        return False, f"Invalid JSON file: {e}"
    except Exception as e:
        return False, f"Error reading input file: {e}"

    return True, ""


# ============================================================================
# Pipeline Steps
# ============================================================================

def step_parse_emr(input_path: str) -> "ParsedEMR":
    """Step 1: Parse EMR file.

    Args:
        input_path: Path to EMR input file

    Returns:
        ParsedEMR instance with parsed data
    """
    logger.info(f"[Step 1/6] Parsing EMR file: {input_path}")
    parser = EMRParser()
    parsed_emr = parser.parse_file(input_path)
    logger.info(f"  -> Parsed {len(parsed_emr.chapters)} chapters")
    return parsed_emr


def step_extract_events(parsed_emr, args: argparse.Namespace) -> "EventExtractor":
    """Step 2: Extract clinical events using LLM.

    Args:
        parser: EMRParser with parsed EMR
        args: Command-line arguments

    Returns:
        EventExtractor instance with extracted events
    """
    logger.info("[Step 2/6] Extracting clinical events with LLM")

    # Determine mock mode
    mock_mode = not args.api_key

    extractor = EventExtractor(
        api_key=args.api_key,
        use_cache=not args.no_cache,
        mock_mode=mock_mode,
    )

    # Extract from parsed EMR
    result = extractor.extract_from_parsed_emr(parsed_emr, deduplicate=True)
    logger.info(f"  -> Extracted {len(result.all_events)} unique events "
                f"({result.deduplicated_count} duplicates removed)")

    return extractor, result


def step_extract_relations(
    parsed_emr,
    event_result,
    args: argparse.Namespace
) -> "RelationExtractor":
    """Step 3: Extract event relations using LLM.

    Args:
        parser: EMRParser with parsed EMR
        event_result: BatchExtractionResult from event extraction
        args: Command-line arguments

    Returns:
        RelationExtractor instance with extracted relations
    """
    logger.info("[Step 3/6] Extracting event relations with LLM")

    # Determine mock mode
    mock_mode = not args.api_key

    extractor = RelationExtractor(
        api_key=args.api_key,
        use_cache=not args.no_cache,
        mock_mode=mock_mode,
    )

    # Extract and complete relations
    raw_text = parsed_emr.raw_text
    relation_result = extractor.extract_and_complete(
        emr_text=raw_text,
        events=event_result.all_events,
        complete_implicit=True,
    )

    logger.info(f"  -> Extracted {len(relation_result.extracted_relations)} direct relations, "
                f"{len(relation_result.completed_relations)} inferred relations")

    return extractor, relation_result


def step_build_graph(event_result, relation_result) -> "TopologyBuilder":
    """Step 4: Build topology graph from events and relations.

    Args:
        event_result: BatchExtractionResult from event extraction
        relation_result: BatchRelationResult from relation extraction

    Returns:
        TopologyBuilder with constructed graph
    """
    logger.info("[Step 4/6] Building topology graph")

    builder = TopologyBuilder()
    builder.add_events(event_result.all_events)
    builder.add_relations(relation_result.all_relations)

    logger.info(f"  -> Graph: {builder.node_count()} nodes, {builder.edge_count()} edges")

    return builder


def step_detect_anomalies(builder: TopologyBuilder) -> "AnomalyReport":
    """Step 5: Detect anomalies in topology graph.

    Args:
        builder: TopologyBuilder with constructed graph

    Returns:
        AnomalyReport with detected anomalies
    """
    logger.info("[Step 5/6] Detecting anomalies in topology graph")

    anomaly_report = detect_all_anomalies(builder.graph)
    total = anomaly_report.total_anomalies()

    logger.info(f"  -> Detected {total} anomalies:")
    logger.info(f"     - Cycles: {len(anomaly_report.cycle_anomalies)}")
    logger.info(f"     - Isolated nodes: {len(anomaly_report.isolated_node_anomalies)}")
    logger.info(f"     - Long paths: {len(anomaly_report.long_path_anomalies)}")
    logger.info(f"     - Anomalous relations: {len(anomaly_report.anomalous_relation_anomalies)}")

    return anomaly_report


def step_generate_report(
    anomaly_report: AnomalyReport,
    builder: TopologyBuilder,
    args: argparse.Namespace
) -> dict:
    """Step 6: Generate analysis report.

    Args:
        anomaly_report: AnomalyReport from detection
        builder: TopologyBuilder with constructed graph
        args: Command-line arguments

    Returns:
        Report dictionary
    """
    logger.info("[Step 6/6] Generating analysis report")

    # Aggregate anomalies
    reporter = AnomalyReporter.from_anomaly_report(anomaly_report)
    aggregated = reporter.aggregate_anomalies()

    # Generate full report
    full_report = reporter.generate_full_report()

    # Build output report
    report = {
        "metadata": {
            "input_file": str(args.input),
            "output_format": args.format,
            "graph_stats": {
                "nodes": builder.node_count(),
                "edges": builder.edge_count(),
            }
        },
        "graph": builder.to_dict(),
        "anomaly_report": anomaly_report.to_dict(),
        "aggregated_report": reporter.to_dict(),
        "summary": reporter.generate_summary(),
    }

    # Add narrative if available (placeholder for LLM narrative)
    if hasattr(args, 'generate_narrative') and args.generate_narrative:
        report["narrative"] = "See HTML report for LLM-generated narrative analysis."

    return report


# ============================================================================
# Output Writing
# ============================================================================

def write_outputs(
    report: dict,
    builder: TopologyBuilder,
    anomaly_report: AnomalyReport,
    args: argparse.Namespace
) -> None:
    """Write analysis outputs to files.

    Args:
        report: Complete report dictionary
        builder: TopologyBuilder with graph
        anomaly_report: AnomalyReport
        args: Command-line arguments
    """
    output_path = Path(args.output)
    output_path.mkdir(parents=True, exist_ok=True)

    input_name = Path(args.input).stem

    # Write JSON report
    json_path = output_path / f"{input_name}_report.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    logger.info(f"  -> JSON report: {json_path}")

    # Write graph JSON
    graph_path = output_path / f"{input_name}_graph.json"
    builder.to_json(str(graph_path))
    logger.info(f"  -> Graph JSON: {graph_path}")

    # Write visualizations if not disabled
    if not args.no_viz:
        visualizer = GraphVisualizer(builder)

        # HTML report
        html_path = output_path / f"{input_name}_report.html"
        visualizer.export_html(
            output_path=str(html_path),
            anomaly_report=anomaly_report,
            narrative=report.get("narrative")
        )
        logger.info(f"  -> HTML report: {html_path}")

        # PNG image
        png_path = output_path / f"{input_name}_graph.png"
        try:
            visualizer.export_png(
                output_path=str(png_path),
                anomaly_report=anomaly_report,
                title=f"Clinical Event Topology: {input_name}"
            )
            logger.info(f"  -> PNG image: {png_path}")
        except Exception as e:
            logger.warning(f"  -> PNG export failed: {e}")


# ============================================================================
# Main Pipeline
# ============================================================================

def run_pipeline(args: argparse.Namespace) -> int:
    """Run the complete analysis pipeline.

    Args:
        args: Parsed command-line arguments

    Returns:
        Exit code (0 for success, 1 for error)
    """
    try:
        # Update log level if verbose
        if args.verbose:
            global logger
            logger = setup_logger(__name__, level="DEBUG")

        logger.info("=" * 60)
        logger.info("Clinical Event Topology Detector")
        logger.info("=" * 60)
        logger.info(f"Input: {args.input}")
        logger.info(f"Output: {args.output}")
        logger.info(f"Format: {args.format}")
        logger.info(f"Visualization: {'enabled' if not args.no_viz else 'disabled'}")
        logger.info(f"Cache: {'enabled' if not args.no_cache else 'disabled'}")
        if args.api_key:
            logger.info(f"API Key: provided")
        else:
            logger.info(f"API Key: not provided (using mock mode)")
        logger.info("-" * 60)

        # Step 1: Parse EMR
        parsed_emr = step_parse_emr(args.input)

        # Step 2: Extract events
        event_extractor, event_result = step_extract_events(parsed_emr, args)

        if len(event_result.all_events) == 0:
            logger.warning("No events extracted. Check input file content.")
            return 1

        # Step 3: Extract relations
        relation_extractor, relation_result = step_extract_relations(
            parsed_emr, event_result, args
        )

        # Step 4: Build graph
        builder = step_build_graph(event_result, relation_result)

        if builder.node_count() == 0:
            logger.warning("Graph has no nodes. Check event extraction results.")
            return 1

        # Step 5: Detect anomalies
        anomaly_report = step_detect_anomalies(builder)

        # Step 6: Generate report
        report = step_generate_report(anomaly_report, builder, args)

        # Write outputs
        write_outputs(report, builder, anomaly_report, args)

        # Print summary
        summary = report.get("summary", {})
        logger.info("=" * 60)
        logger.info("Analysis Complete!")
        logger.info(f"Total anomalies: {summary.get('total_anomalies', 0)}")
        logger.info(f"Overall severity: {summary.get('overall_severity', 0.0):.3f}")

        findings = summary.get("key_findings", [])
        if findings:
            logger.info("Key findings:")
            for finding in findings:
                logger.info(f"  - {finding}")

        return 0

    except Exception as e:
        logger.error(f"Pipeline failed: {e}")
        if args.verbose:
            traceback.print_exc()
        return 1


# ============================================================================
# CLI Entry Point
# ============================================================================

def create_parser() -> argparse.ArgumentParser:
    """Create and configure the argument parser.

    Returns:
        Configured ArgumentParser
    """
    parser = argparse.ArgumentParser(
        prog="python -m src.cli",
        description="Clinical Event Topology Detector - "
                    "Analyze EMR records to detect structural anomalies in clinical event graphs.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic analysis with mock LLM
  python -m src.cli --input data/sample_emr.txt --output output/

  # Use real LLM API
  python -m src.cli --input data/sample_emr.txt --output output/ --api-key sk-xxx

  # JSON only, no visualization
  python -m src.cli --input data/sample_emr.txt --output output/ --format json --no-viz

  # Verbose debug output
  python -m src.cli --input data/sample_emr.txt --output output/ --verbose

  # Disable cache for fresh analysis
  python -m src.cli --input data/sample_emr.txt --output output/ --no-cache
        """
    )

    parser.add_argument(
        "--input", "-i",
        required=True,
        metavar="FILE",
        help="Input EMR file (.txt or .json)"
    )

    parser.add_argument(
        "--output", "-o",
        default=str(OUTPUT_DIR),
        metavar="DIR",
        help=f"Output directory (default: {OUTPUT_DIR})"
    )

    parser.add_argument(
        "--format", "-f",
        choices=SUPPORTED_REPORT_FORMATS,
        default=DEFAULT_REPORT_FORMAT,
        help=f"Output format (default: {DEFAULT_REPORT_FORMAT})"
    )

    parser.add_argument(
        "--api-key", "-k",
        default=None,
        metavar="KEY",
        help="LLM API key (if not provided, uses mock mode)"
    )

    parser.add_argument(
        "--no-viz",
        action="store_true",
        help="Disable visualization output (HTML and PNG)"
    )

    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Disable caching of LLM extraction results"
    )

    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable verbose debug output"
    )

    return parser


def main() -> int:
    """Main entry point for the CLI.

    Returns:
        Exit code
    """
    parser = create_parser()
    args = parser.parse_args()

    is_valid, error_msg = validate_args(args)
    if not is_valid:
        print(f"Error: {error_msg}", file=sys.stderr)
        return 1

    return run_pipeline(args)


if __name__ == "__main__":
    sys.exit(main())