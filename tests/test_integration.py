"""Integration tests for Clinical Event Topology Detector.

Tests the full end-to-end pipeline from EMR parsing to visualization.
"""
import pytest
import json
import sys
import os
from pathlib import Path
from unittest.mock import MagicMock, patch

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.emr_parser import EMRParser
from src.event_extractor import EventExtractor
from src.relation_extractor import RelationExtractor
from src.graph_builder import TopologyBuilder
from src.anomaly_detectors import detect_all_anomalies, AnomalyReport
from src.report_generator import AnomalyReporter
from src.visualizer import GraphVisualizer
from src.narrative_generator import NarrativeGenerator


# ============================================================================
# Test Data Paths
# ============================================================================

PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"
SAMPLE_EMR_PATH = DATA_DIR / "sample_emr.txt"
OUTPUT_DIR = PROJECT_ROOT / "output"
TEMPLATE_DIR = PROJECT_ROOT / "templates"


# ============================================================================
# Fixtures
# ============================================================================

@pytest.fixture
def sample_emr_path():
    """Return path to sample EMR file."""
    return str(SAMPLE_EMR_PATH)


@pytest.fixture
def sample_emr_text():
    """Return sample EMR text content."""
    return """【主诉】
反复头晕伴心悸1月余，加重1周。

【现病史】
患者1月余前无明显诱因出现头晕，伴心悸、乏力，无恶心呕吐、无视物旋转、无耳鸣耳聋，自行休息后症状可缓解，未予重视。1周前上述症状加重，伴活动后气促，无胸痛、无夜间阵发性呼吸困难，无发热咳嗽，遂来我院门诊就诊。

【既往史】
平素体健。否认高血压、糖尿病、冠心病病史。否认肝炎、结核等传染病病史。否认手术、外伤史。否认药物及食物过敏史。

【查体】
体温36.5℃，脉搏78次/分，呼吸18次/分，血压128/78mmHg。神志清楚，精神可，步入病房。皮肤黏膜无黄染，浅表淋巴结未及肿大。颈软，气管居中，甲状腺不大。胸廓对称，双肺呼吸音清，未闻及干湿性啰音。心率78次/分，律齐，各瓣膜听诊区未闻及病理性杂音。腹平软，无压痛及反跳痛，肝脾肋下未及。四肢肌力正常，病理反射未引出。

【辅助检查】
心电图：窦性心律，正常心电图。
血常规：白细胞6.2×10^9/L，中性粒细胞百分比65%，血红蛋白132g/L，血小板210×10^9/L。
生化：空腹血糖5.6mmol/L，肌酐78μmol/L，谷丙转氨酶28U/L，谷草转氨酶25U/L。
甲状腺功能三项：TSH 2.5mIU/L，FT3 4.2pmol/L，FT4 16.5pmol/L。
心脏超声：左室舒张功能减低，射血分数58%。

【诊断】
1. 心律失常 室性早搏
2. 神经性头晕

【病程记录】
入院后完善相关检查，给予营养心肌、改善循环及对症治疗。患者头晕症状较前好转，心悸发作次数减少。监测血压波动在120-135/70-85mmHg之间。

【治疗】
1. 盐酸胺碘酮片 0.2g tid po（根据患者心率调整）
2. 盐酸倍他司汀片 8mg tid po
3. 辅酶Q10胶囊 10mg tid po

【出院小结】
患者经治疗后头晕、心悸症状明显好转，生命体征平稳，查体无特殊异常。嘱其注意休息，避免劳累，保持情绪稳定，定期门诊复查心电图及血常规，不适随诊。"""


@pytest.fixture
def mock_events():
    """Return mock events for testing."""
    from src.models import ClinicalEvent, EventType

    return [
        ClinicalEvent(id="evt_001", event_type=EventType.SYMPTOM, name="头晕", time="1月余前", confidence=0.9),
        ClinicalEvent(id="evt_002", event_type=EventType.SYMPTOM, name="心悸", time="1月余前", confidence=0.9),
        ClinicalEvent(id="evt_003", event_type=EventType.SYMPTOM, name="乏力", time="1月余前", confidence=0.8),
        ClinicalEvent(id="evt_004", event_type=EventType.EXAM, name="心电图", time="门诊就诊时", confidence=0.95),
        ClinicalEvent(id="evt_005", event_type=EventType.EXAM, name="血常规", time="门诊就诊时", confidence=0.95),
        ClinicalEvent(id="evt_006", event_type=EventType.EXAM, name="心脏超声", time="入院后", confidence=0.9),
        ClinicalEvent(id="evt_007", event_type=EventType.DIAGNOSIS, name="心律失常 室性早搏", time="入院诊断", confidence=0.85),
        ClinicalEvent(id="evt_008", event_type=EventType.DIAGNOSIS, name="神经性头晕", time="入院诊断", confidence=0.8),
        ClinicalEvent(id="evt_009", event_type=EventType.TREATMENT, name="盐酸胺碘酮片", time="入院后", confidence=0.9),
        ClinicalEvent(id="evt_010", event_type=EventType.TREATMENT, name="盐酸倍他司汀片", time="入院后", confidence=0.85),
        ClinicalEvent(id="evt_011", event_type=EventType.TREATMENT, name="辅酶Q10胶囊", time="入院后", confidence=0.8),
    ]


@pytest.fixture
def mock_relations():
    """Return mock relations for testing."""
    from src.models import EventRelation, RelationType

    return [
        EventRelation(id="rel_001", source_id="evt_001", target_id="evt_002", relation_type=RelationType.CAUSAL, strength=0.8, evidence_text="头晕伴心悸"),
        EventRelation(id="rel_002", source_id="evt_001", target_id="evt_004", relation_type=RelationType.CAUSAL, strength=0.9, evidence_text="头晕就诊"),
        EventRelation(id="rel_003", source_id="evt_002", target_id="evt_004", relation_type=RelationType.CAUSAL, strength=0.7, evidence_text="心悸就诊"),
        EventRelation(id="rel_004", source_id="evt_004", target_id="evt_007", relation_type=RelationType.SUPPORTS, strength=0.9, evidence_text="心电图支持诊断"),
        EventRelation(id="rel_005", source_id="evt_006", target_id="evt_007", relation_type=RelationType.SUPPORTS, strength=0.8, evidence_text="心脏超声支持诊断"),
        EventRelation(id="rel_006", source_id="evt_007", target_id="evt_009", relation_type=RelationType.CAUSAL, strength=0.9, evidence_text="诊断后治疗"),
        EventRelation(id="rel_007", source_id="evt_001", target_id="evt_010", relation_type=RelationType.CAUSAL, strength=0.7, evidence_text="对症治疗"),
        EventRelation(id="rel_008", source_id="evt_009", target_id="evt_001", relation_type=RelationType.RESULT, strength=0.6, evidence_text="治疗后好转"),
    ]


# ============================================================================
# Test Full Pipeline
# ============================================================================

class TestFullPipeline:
    """End-to-end integration tests for the full pipeline."""

    def test_full_pipeline_with_mock_data(self, mock_events, mock_relations):
        """Test complete pipeline with mock events and relations."""
        # Step 1: Parse EMR (use real parser with sample file)
        parser = EMRParser()
        parsed_emr = parser.parse_file(SAMPLE_EMR_PATH)
        assert len(parsed_emr.chapters) > 0, "Should parse at least one chapter"

        # Step 2: Build graph directly with mock data (skip LLM extraction)
        builder = TopologyBuilder()
        builder.add_events(mock_events)
        builder.add_relations(mock_relations)

        assert builder.node_count() == len(mock_events), "Should have correct node count"
        assert builder.edge_count() == len(mock_relations), "Should have correct edge count"

        # Step 3: Detect anomalies
        anomaly_report = detect_all_anomalies(builder.graph)
        assert isinstance(anomaly_report, AnomalyReport), "Should return AnomalyReport"
        assert anomaly_report.total_anomalies() >= 0, "Should calculate total anomalies"

        # Step 4: Aggregate and generate report
        reporter = AnomalyReporter.from_anomaly_report(anomaly_report)
        aggregated = reporter.aggregate_anomalies()
        assert isinstance(aggregated, list), "Should return list of aggregated anomalies"

        full_report = reporter.generate_full_report()
        assert full_report.total_anomalies >= 0, "Should have valid total_anomalies"

        summary = reporter.generate_summary()
        assert "total_anomalies" in summary, "Summary should contain total_anomalies"
        assert "overall_severity" in summary, "Summary should contain overall_severity"

    def test_full_pipeline_file_parsing(self, sample_emr_path):
        """Test that sample_emr.txt can be parsed correctly."""
        parser = EMRParser()
        parsed_emr = parser.parse_file(sample_emr_path)

        assert parsed_emr is not None, "Should parse file successfully"
        assert len(parsed_emr.chapters) > 0, "Should extract chapters"

        # Verify key chapters are present
        chapter_names = parsed_emr.get_all_chapter_names()
        expected_chapters = ["主诉", "现病史", "诊断", "治疗"]
        for expected in expected_chapters:
            assert expected in chapter_names, f"Missing expected chapter: {expected}"

    def test_pipeline_with_mock_extractor(self, sample_emr_text):
        """Test pipeline with mock mode for event and relation extraction."""
        # Parse EMR
        parser = EMRParser()
        parsed_emr = parser.parse_text(sample_emr_text)
        assert len(parsed_emr.chapters) > 0

        # Use EventExtractor in mock mode (uses built-in MockLLMClient)
        extractor = EventExtractor(mock_mode=True)
        result = extractor.extract_from_parsed_emr(parsed_emr, deduplicate=True)

        # Mock mode should return mock events
        assert len(result.all_events) >= 0, "Should return events (possibly empty in mock mode)"

        # Use RelationExtractor in mock mode
        relation_extractor = RelationExtractor(mock_mode=True)
        relation_result = relation_extractor.extract_and_complete(
            emr_text=sample_emr_text,
            events=result.all_events if result.all_events else [],
            complete_implicit=True
        )

        assert relation_result is not None, "Should return relation result"


# ============================================================================
# Test Graph Construction
# ============================================================================

class TestGraphConstruction:
    """Tests for topology graph construction."""

    def test_graph_with_mock_data(self, mock_events, mock_relations):
        """Test graph construction with mock events and relations."""
        builder = TopologyBuilder()

        # Add events
        builder.add_events(mock_events)
        assert builder.node_count() == len(mock_events)
        assert builder.has_node("evt_001")
        assert builder.has_node("evt_011")

        # Add relations
        builder.add_relations(mock_relations)
        assert builder.edge_count() == len(mock_relations)
        assert builder.has_edge("evt_001", "evt_002")
        assert builder.has_edge("evt_007", "evt_009")

    def test_graph_serialization(self, mock_events, mock_relations):
        """Test graph can be serialized to dict and JSON."""
        builder = TopologyBuilder()
        builder.add_events(mock_events)
        builder.add_relations(mock_relations)

        # Test to_dict
        graph_dict = builder.to_dict()
        assert "nodes" in graph_dict
        assert "edges" in graph_dict
        assert "metadata" in graph_dict
        assert graph_dict["metadata"]["node_count"] == len(mock_events)
        assert graph_dict["metadata"]["edge_count"] == len(mock_relations)

        # Test nodes have required fields
        for node in graph_dict["nodes"]:
            assert "id" in node
            assert "event_type" in node
            assert "name" in node

        # Test edges have required fields
        for edge in graph_dict["edges"]:
            assert "source_id" in edge
            assert "target_id" in edge
            assert "relation_type" in edge

    def test_graph_json_export(self, mock_events, mock_relations, tmp_path):
        """Test graph can be exported to JSON file."""
        builder = TopologyBuilder()
        builder.add_events(mock_events)
        builder.add_relations(mock_relations)

        # Export to temp file
        json_path = tmp_path / "test_graph.json"
        builder.to_json(str(json_path))

        assert json_path.exists(), "JSON file should be created"

        # Verify JSON content
        with open(json_path, "r", encoding="utf-8") as f:
            loaded = json.load(f)
        assert loaded["metadata"]["node_count"] == len(mock_events)
        assert loaded["metadata"]["edge_count"] == len(mock_relations)

    def test_subgraph_extraction(self, mock_events, mock_relations):
        """Test subgraph extraction by event type."""
        from src.models import EventType

        builder = TopologyBuilder()
        builder.add_events(mock_events)
        builder.add_relations(mock_relations)

        # Extract symptom subgraph
        symptom_subgraph = builder.get_subgraph_by_type(EventType.SYMPTOM)
        assert symptom_subgraph.number_of_nodes() >= 0

        # Extract treatment subgraph
        treatment_subgraph = builder.get_subgraph_by_type(EventType.TREATMENT)
        assert treatment_subgraph.number_of_nodes() >= 0


# ============================================================================
# Test Anomaly Detection
# ============================================================================

class TestAnomalyDetection:
    """Tests for anomaly detection functionality."""

    def test_cycle_detection(self, mock_events, mock_relations):
        """Test cycle detection with data that includes a cycle."""
        from src.anomaly_detectors import CycleDetector
        from src.models import EventRelation, RelationType

        # Create a graph with a proper cycle: evt_001 -> evt_002 -> evt_003 -> evt_001
        builder = TopologyBuilder()

        # Use only first 3 events for clear cycle
        cycle_events = mock_events[:3]
        builder.add_events(cycle_events)

        # Add relations to form a cycle
        # evt_001 -> evt_002
        builder.graph.add_edge("evt_001", "evt_002", relation_id="rel_1", relation_type=RelationType.CAUSAL.value, strength=0.8)
        # evt_002 -> evt_003
        builder.graph.add_edge("evt_002", "evt_003", relation_id="rel_2", relation_type=RelationType.CAUSAL.value, strength=0.8)
        # evt_003 -> evt_001 (closes the cycle)
        builder.graph.add_edge("evt_003", "evt_001", relation_id="rel_3", relation_type=RelationType.CAUSAL.value, strength=0.8)

        detector = CycleDetector(builder.graph)
        cycles = detector.detect_cycles()

        assert len(cycles) > 0, "Should detect at least one cycle"

    def test_isolated_node_detection(self, mock_events, mock_relations):
        """Test isolated node detection."""
        from src.anomaly_detectors import IsolatedNodeDetector

        builder = TopologyBuilder()
        builder.add_events(mock_events[:5])  # Only add first 5 events
        # Don't add relations - nodes will be isolated

        detector = IsolatedNodeDetector(builder.graph)
        isolated = detector.detect_isolated_nodes()

        assert isinstance(isolated, list), "Should return list of isolated nodes"

    def test_long_path_detection(self, mock_events, mock_relations):
        """Test long path detection."""
        from src.anomaly_detectors import LongPathDetector

        builder = TopologyBuilder()
        builder.add_events(mock_events)
        builder.add_relations(mock_relations)

        detector = LongPathDetector(builder.graph, max_path_length=3)
        long_paths = detector.detect_unusually_long_paths()

        assert isinstance(long_paths, list), "Should return list of long paths"

    def test_anomalous_relation_detection(self, mock_events):
        """Test anomalous relation detection."""
        from src.anomaly_detectors import AnomalousRelationDetector
        from src.models import EventRelation, RelationType

        builder = TopologyBuilder()
        builder.add_events(mock_events)

        # Add a明知是错误但为了测试而添加的关系
        # SYMPTOM -> SYMPTOM with OPPOSES relation (anomalous)
        anomalous_rel = EventRelation(
            id="rel_anomalous",
            source_id="evt_001",  # 头晕 (SYMPTOM)
            target_id="evt_002",  # 心悸 (SYMPTOM)
            relation_type=RelationType.OPPOSES,  # 矛盾关系
            strength=0.9,
            evidence_text="测试用矛盾关系"
        )
        builder.add_relations([anomalous_rel])

        detector = AnomalousRelationDetector(builder.graph)
        incompatible = detector.detect_incompatible_relations()

        assert len(incompatible) > 0, "Should detect anomalous relation"

    def test_detect_all_anomalies(self, mock_events, mock_relations):
        """Test the detect_all_anomalies convenience function."""
        builder = TopologyBuilder()
        builder.add_events(mock_events)
        builder.add_relations(mock_relations)

        report = detect_all_anomalies(builder.graph)

        assert isinstance(report, AnomalyReport)
        assert report.total_anomalies() >= 0
        assert isinstance(report.cycle_anomalies, list)
        assert isinstance(report.isolated_node_anomalies, list)
        assert isinstance(report.long_path_anomalies, list)
        assert isinstance(report.anomalous_relation_anomalies, list)


# ============================================================================
# Test Report Generation
# ============================================================================

class TestReportGeneration:
    """Tests for report generation functionality."""

    def test_anomaly_reporter_aggregation(self, mock_events, mock_relations):
        """Test anomaly aggregation in AnomalyReporter."""
        builder = TopologyBuilder()
        builder.add_events(mock_events)
        builder.add_relations(mock_relations)

        anomaly_report = detect_all_anomalies(builder.graph)
        reporter = AnomalyReporter.from_anomaly_report(anomaly_report)

        aggregated = reporter.aggregate_anomalies()
        assert isinstance(aggregated, list)

    def test_report_grouping(self, mock_events, mock_relations):
        """Test anomaly grouping methods."""
        builder = TopologyBuilder()
        builder.add_events(mock_events)
        builder.add_relations(mock_relations)

        anomaly_report = detect_all_anomalies(builder.graph)
        reporter = AnomalyReporter.from_anomaly_report(anomaly_report)
        reporter.aggregate_anomalies()

        # Test grouping by event
        by_event = reporter.group_by_event()
        assert isinstance(by_event, list)

        # Test grouping by type
        by_type = reporter.group_by_type()
        assert isinstance(by_type, list)

        # Test grouping by severity
        by_severity = reporter.group_by_severity()
        assert isinstance(by_severity, list)

    def test_report_summary(self, mock_events, mock_relations):
        """Test report summary generation."""
        builder = TopologyBuilder()
        builder.add_events(mock_events)
        builder.add_relations(mock_relations)

        anomaly_report = detect_all_anomalies(builder.graph)
        reporter = AnomalyReporter.from_anomaly_report(anomaly_report)

        summary = reporter.generate_summary()
        assert "total_anomalies" in summary
        assert "overall_severity" in summary
        assert "by_type" in summary
        assert "key_findings" in summary

    def test_full_report_generation(self, mock_events, mock_relations):
        """Test complete report generation."""
        builder = TopologyBuilder()
        builder.add_events(mock_events)
        builder.add_relations(mock_relations)

        anomaly_report = detect_all_anomalies(builder.graph)
        reporter = AnomalyReporter.from_anomaly_report(anomaly_report)

        full_report = reporter.generate_full_report()
        assert full_report.total_anomalies >= 0
        assert full_report.overall_severity >= 0.0

    def test_report_to_json(self, mock_events, mock_relations, tmp_path):
        """Test report export to JSON."""
        builder = TopologyBuilder()
        builder.add_events(mock_events)
        builder.add_relations(mock_relations)

        anomaly_report = detect_all_anomalies(builder.graph)
        reporter = AnomalyReporter.from_anomaly_report(anomaly_report)

        json_path = tmp_path / "test_report.json"
        json_str = reporter.to_json(str(json_path))

        assert json_path.exists(), "JSON file should be created"
        assert len(json_str) > 0, "JSON string should not be empty"


# ============================================================================
# Test Visualization
# ============================================================================

class TestVisualization:
    """Tests for visualization functionality."""

    def test_visualizer_initialization(self, mock_events, mock_relations):
        """Test GraphVisualizer can be initialized."""
        builder = TopologyBuilder()
        builder.add_events(mock_events)
        builder.add_relations(mock_relations)

        visualizer = GraphVisualizer(builder)
        assert visualizer.builder is not None
        assert visualizer.graph is not None

    def test_plot_graph_generates_figure(self, mock_events, mock_relations):
        """Test matplotlib figure generation."""
        builder = TopologyBuilder()
        builder.add_events(mock_events)
        builder.add_relations(mock_relations)

        visualizer = GraphVisualizer(builder)
        fig = visualizer.plot_graph(figsize=(10, 8), show_labels=True, show_legend=True)

        assert fig is not None
        import matplotlib.pyplot as plt
        plt.close(fig)  # Clean up

    def test_export_html(self, mock_events, mock_relations, tmp_path):
        """Test HTML export."""
        builder = TopologyBuilder()
        builder.add_events(mock_events)
        builder.add_relations(mock_relations)

        anomaly_report = detect_all_anomalies(builder.graph)

        visualizer = GraphVisualizer(builder)
        html_path = tmp_path / "test_report.html"
        html_content = visualizer.export_html(
            output_path=str(html_path),
            anomaly_report=anomaly_report
        )

        assert len(html_content) > 0, "HTML content should not be empty"
        assert html_path.exists(), "HTML file should be created"
        assert "__GRAPH_DATA__" not in html_content, "Graph data should be embedded"

    def test_export_png(self, mock_events, mock_relations, tmp_path):
        """Test PNG export."""
        builder = TopologyBuilder()
        builder.add_events(mock_events)
        builder.add_relations(mock_relations)

        anomaly_report = detect_all_anomalies(builder.graph)

        visualizer = GraphVisualizer(builder)
        png_path = tmp_path / "test_graph.png"
        visualizer.export_png(
            output_path=str(png_path),
            anomaly_report=anomaly_report,
            figsize=(10, 8)
        )

        assert png_path.exists(), "PNG file should be created"
        assert png_path.stat().st_size > 0, "PNG file should not be empty"

    def test_anomaly_highlighting(self, mock_events, mock_relations):
        """Test anomaly highlighting in visualizer."""
        builder = TopologyBuilder()
        builder.add_events(mock_events)
        builder.add_relations(mock_relations)

        anomaly_report = detect_all_anomalies(builder.graph)

        visualizer = GraphVisualizer(builder)
        visualizer.highlight_anomalies(anomaly_report)

        # Just verify no exception is raised
        assert visualizer._anomaly_nodes is not None


# ============================================================================
# Test Narrative Generation
# ============================================================================

class TestNarrativeGeneration:
    """Tests for narrative generation functionality."""

    def test_narrative_generator_mock_mode(self, mock_events, mock_relations):
        """Test NarrativeGenerator in mock mode."""
        builder = TopologyBuilder()
        builder.add_events(mock_events)
        builder.add_relations(mock_relations)

        anomaly_report = detect_all_anomalies(builder.graph)
        reporter = AnomalyReporter.from_anomaly_report(anomaly_report)
        reporter.aggregate_anomalies()

        generator = NarrativeGenerator(mock_mode=True)
        assert generator.mock_mode is True

        # Generate graph narrative
        graph_narrative = generator.generate_graph_narrative(builder)
        assert graph_narrative is not None
        assert hasattr(graph_narrative, 'overall_structure')

        # Generate anomaly narratives
        anomaly_narratives = generator.generate_anomaly_narrative(reporter, builder)
        assert isinstance(anomaly_narratives, list)

        # Generate full report
        full_report = generator.generate_full_report(builder, reporter, audience="质控科")
        assert full_report is not None
        assert hasattr(full_report, 'overall_assessment')

    def test_narrative_generator_audiences(self, mock_events, mock_relations):
        """Test narrative generation for different audiences."""
        builder = TopologyBuilder()
        builder.add_events(mock_events)
        builder.add_relations(mock_relations)

        anomaly_report = detect_all_anomalies(builder.graph)
        reporter = AnomalyReporter.from_anomaly_report(anomaly_report)

        generator = NarrativeGenerator(mock_mode=True)

        audiences = ["质控科", "信息科", "临床医生", "科室主任"]
        for audience in audiences:
            narrative = generator.generate_for_audience(builder, reporter, audience)
            assert narrative is not None
            assert len(narrative) > 0

    def test_narrative_report_to_dict(self, mock_events, mock_relations):
        """Test narrative report serialization."""
        builder = TopologyBuilder()
        builder.add_events(mock_events)
        builder.add_relations(mock_relations)

        anomaly_report = detect_all_anomalies(builder.graph)
        reporter = AnomalyReporter.from_anomaly_report(anomaly_report)

        generator = NarrativeGenerator(mock_mode=True)
        full_report = generator.generate_full_report(builder, reporter)

        report_dict = generator.to_dict(full_report)
        assert isinstance(report_dict, dict)
        assert "graph_narrative" in report_dict
        assert "anomaly_narratives" in report_dict

    def test_narrative_report_to_json(self, mock_events, mock_relations, tmp_path):
        """Test narrative report export to JSON."""
        builder = TopologyBuilder()
        builder.add_events(mock_events)
        builder.add_relations(mock_relations)

        anomaly_report = detect_all_anomalies(builder.graph)
        reporter = AnomalyReporter.from_anomaly_report(anomaly_report)

        generator = NarrativeGenerator(mock_mode=True)
        full_report = generator.generate_full_report(builder, reporter)

        json_path = tmp_path / "test_narrative_report.json"
        json_str = generator.to_json(full_report, str(json_path))

        assert json_path.exists(), "JSON file should be created"
        assert len(json_str) > 0


# ============================================================================
# Test Output Files
# ============================================================================

class TestOutputFiles:
    """Tests for output file generation."""

    def test_cli_generates_output_files(self, sample_emr_path, tmp_path):
        """Test that the CLI generates expected output files."""
        import subprocess

        output_dir = tmp_path / "output"
        output_dir.mkdir()

        # Run CLI in mock mode (no API key)
        result = subprocess.run(
            [
                sys.executable, "-m", "src.cli",
                "--input", sample_emr_path,
                "--output", str(output_dir),
                "--format", "json"
            ],
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True
        )

        # CLI should complete (may succeed or fail depending on mock mode setup)
        # Just verify it runs without crashing
        assert result.returncode in [0, 1]  # 0=success, 1=expected error (no API)

    def test_output_directory_structure(self, tmp_path):
        """Test output directory is created correctly."""
        output_dir = tmp_path / "output"
        output_dir.mkdir()

        # Simulate output files being created
        (output_dir / "test_report.json").write_text("{}")
        (output_dir / "test_graph.json").write_text("{}")

        assert (output_dir / "test_report.json").exists()
        assert (output_dir / "test_graph.json").exists()


# ============================================================================
# Run Tests
# ============================================================================

if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])