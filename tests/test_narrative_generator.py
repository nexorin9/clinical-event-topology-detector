"""Test module for NarrativeGenerator."""
import pytest
import json
from src.narrative_generator import (
    NarrativeGenerator,
    GraphNarrative,
    AnomalyNarrative,
    FullNarrativeReport,
    MockLLMClient,
    AUDIENCE_PROFILES,
)
from src.graph_builder import TopologyBuilder
from src.report_generator import AnomalyReporter
from src.models import ClinicalEvent, EventRelation, EventType, RelationType
from src.anomaly_detectors import (
    CycleAnomaly,
    IsolatedNodeAnomaly,
    LongPathAnomaly,
    AnomalousRelationAnomaly,
)


class TestMockLLMClient:
    """Test MockLLMClient."""

    def test_complete_returns_text(self):
        """Test that complete returns text."""
        client = MockLLMClient()
        result = client.complete("test prompt")
        assert isinstance(result, str)
        assert len(result) > 0


class TestNarrativeGenerator:
    """Test NarrativeGenerator class."""

    @pytest.fixture
    def sample_builder(self):
        """Create a sample TopologyBuilder with test data."""
        builder = TopologyBuilder()

        # Add events
        events = [
            ClinicalEvent(
                id="evt_001",
                event_type=EventType.SYMPTOM,
                name="头晕",
                time="1月余前",
                text_span="反复头晕",
                confidence=0.95
            ),
            ClinicalEvent(
                id="evt_002",
                event_type=EventType.SYMPTOM,
                name="心悸",
                time="1月余前",
                text_span="伴心悸",
                confidence=0.95
            ),
            ClinicalEvent(
                id="evt_003",
                event_type=EventType.EXAM,
                name="心电图",
                time=None,
                text_span="窦性心律",
                confidence=0.98
            ),
            ClinicalEvent(
                id="evt_004",
                event_type=EventType.DIAGNOSIS,
                name="心律失常",
                time=None,
                text_span="心律失常 室性早搏",
                confidence=0.95
            ),
            ClinicalEvent(
                id="evt_005",
                event_type=EventType.TREATMENT,
                name="盐酸胺碘酮片",
                time=None,
                text_span="盐酸胺碘酮片 0.2g tid po",
                confidence=0.95
            ),
        ]
        builder.add_events(events)

        # Add relations
        relations = [
            EventRelation(
                id="rel_001",
                source_id="evt_001",
                target_id="evt_003",
                relation_type=RelationType.CAUSAL,
                strength=0.9,
                evidence_text="因头晕行心电图检查"
            ),
            EventRelation(
                id="rel_002",
                source_id="evt_002",
                target_id="evt_003",
                relation_type=RelationType.CAUSAL,
                strength=0.9,
                evidence_text="因心悸行心电图检查"
            ),
            EventRelation(
                id="rel_003",
                source_id="evt_003",
                target_id="evt_004",
                relation_type=RelationType.CAUSAL,
                strength=0.85,
                evidence_text="心电图提示心律失常"
            ),
            EventRelation(
                id="rel_004",
                source_id="evt_004",
                target_id="evt_005",
                relation_type=RelationType.CAUSAL,
                strength=0.95,
                evidence_text="诊断后给予胺碘酮治疗"
            ),
        ]
        builder.add_relations(relations)

        return builder

    @pytest.fixture
    def sample_reporter(self):
        """Create a sample AnomalyReporter with test anomalies."""
        cycle_anomalies = [
            CycleAnomaly(
                cycle_id="cycle_001",
                nodes=["evt_001", "evt_003", "evt_004"],
                edges=[("evt_001", "evt_003"), ("evt_003", "evt_004"), ("evt_004", "evt_001")],
                severity=0.75,
                cycle_type="simple",
                causal_strength=0.85,
                explanation="检测到环状结构"
            )
        ]

        isolated_anomalies = [
            IsolatedNodeAnomaly(
                node_id="evt_006",
                event_type="DIAGNOSIS",
                event_name="护理记录",
                severity=0.6,
                isolation_type="isolated",
                degree_in=0,
                degree_out=0,
                explanation="孤立节点"
            )
        ]

        long_path_anomalies = [
            LongPathAnomaly(
                path=["evt_001", "evt_002", "evt_003", "evt_004", "evt_005"],
                path_length=5,
                severity=0.6,
                path_type="symptom_to_treatment",
                critical_nodes=["evt_004", "evt_005"],
                explanation="路径较长"
            )
        ]

        anomalous_relations = [
            AnomalousRelationAnomaly(
                relation_id="rel_005",
                source_id="evt_003",
                target_id="evt_004",
                relation_type="OPPOSES",
                source_type="EXAM",
                target_type="DIAGNOSIS",
                severity=0.65,
                reason="检查结果与诊断矛盾",
                explanation=None
            )
        ]

        reporter = AnomalyReporter(
            cycle_anomalies=cycle_anomalies,
            isolated_node_anomalies=isolated_anomalies,
            long_path_anomalies=long_path_anomalies,
            anomalous_relation_anomalies=anomalous_relations
        )
        reporter.generate_full_report()

        return reporter

    def test_init_with_mock_mode(self):
        """Test initialization with mock mode."""
        generator = NarrativeGenerator(mock_mode=True)
        assert generator.mock_mode is True
        assert isinstance(generator.llm_client, MockLLMClient)

    def test_init_without_api_key(self):
        """Test initialization without API key falls back to mock."""
        generator = NarrativeGenerator()
        assert isinstance(generator.llm_client, MockLLMClient)

    def test_build_graph_context(self, sample_builder):
        """Test graph context building."""
        generator = NarrativeGenerator(mock_mode=True)
        context = generator._build_graph_context(sample_builder)

        assert context["node_count"] == 5
        assert context["edge_count"] == 4
        assert "SYMPTOM" in context["event_type_counts"]
        assert "EXAM" in context["event_type_counts"]
        assert "DIAGNOSIS" in context["event_type_counts"]
        assert "TREATMENT" in context["event_type_counts"]
        assert "CAUSAL" in context["relation_type_counts"]

    def test_build_anomaly_context(self, sample_builder, sample_reporter):
        """Test anomaly context building."""
        generator = NarrativeGenerator(mock_mode=True)
        graph_context = generator._build_graph_context(sample_builder)
        context = generator._build_anomaly_context(sample_reporter, graph_context)

        assert context["cycle_count"] == 1
        assert context["isolated_count"] == 1
        assert context["long_path_count"] == 1
        assert context["anomalous_relation_count"] == 1
        assert context["overall_severity"] > 0

    def test_generate_graph_narrative(self, sample_builder):
        """Test graph narrative generation."""
        generator = NarrativeGenerator(mock_mode=True)
        narrative = generator.generate_graph_narrative(sample_builder)

        assert isinstance(narrative, GraphNarrative)
        assert isinstance(narrative.overall_structure, str)
        assert isinstance(narrative.event_distribution, str)
        assert isinstance(narrative.key_paths, str)
        assert isinstance(narrative.notable_features, str)

    def test_generate_anomaly_narrative(self, sample_builder, sample_reporter):
        """Test anomaly narrative generation."""
        generator = NarrativeGenerator(mock_mode=True)
        narratives = generator.generate_anomaly_narrative(sample_reporter, sample_builder)

        assert isinstance(narratives, list)
        assert len(narratives) > 0
        for narrative in narratives:
            assert isinstance(narrative, AnomalyNarrative)
            assert isinstance(narrative.anomaly_type, str)
            assert isinstance(narrative.summary, str)

    def test_generate_for_audience(self, sample_builder, sample_reporter):
        """Test audience-specific report generation."""
        generator = NarrativeGenerator(mock_mode=True)

        for audience in AUDIENCE_PROFILES.keys():
            report = generator.generate_for_audience(
                sample_builder,
                sample_reporter,
                audience=audience
            )
            assert isinstance(report, str)
            assert len(report) > 0

    def test_generate_full_report(self, sample_builder, sample_reporter):
        """Test full report generation."""
        generator = NarrativeGenerator(mock_mode=True)
        report = generator.generate_full_report(
            sample_builder,
            sample_reporter,
            audience="质控科"
        )

        assert isinstance(report, FullNarrativeReport)
        assert isinstance(report.graph_narrative, GraphNarrative)
        assert isinstance(report.anomaly_narratives, list)
        assert isinstance(report.overall_assessment, str)
        assert isinstance(report.priority_items, list)
        assert report.audience == "质控科"

    def test_to_dict(self, sample_builder, sample_reporter):
        """Test report serialization to dict."""
        generator = NarrativeGenerator(mock_mode=True)
        report = generator.generate_full_report(sample_builder, sample_reporter)
        result = generator.to_dict(report)

        assert isinstance(result, dict)
        assert "graph_narrative" in result
        assert "anomaly_narratives" in result
        assert "overall_assessment" in result

    def test_to_json(self, sample_builder, sample_reporter, tmp_path):
        """Test report serialization to JSON."""
        generator = NarrativeGenerator(mock_mode=True)
        report = generator.generate_full_report(sample_builder, sample_reporter)
        json_str = generator.to_json(report)

        assert isinstance(json_str, str)
        result = json.loads(json_str)
        assert result["audience"] == "质控科"

        # Test writing to file
        output_path = tmp_path / "report.json"
        generator.to_json(report, str(output_path))
        assert output_path.exists()

    def test_unknown_audience_fallback(self, sample_builder, sample_reporter):
        """Test fallback to default audience for unknown audience."""
        generator = NarrativeGenerator(mock_mode=True)
        report = generator.generate_for_audience(
            sample_builder,
            sample_reporter,
            audience="未知受众"
        )
        assert isinstance(report, str)
        assert len(report) > 0


class TestAudienceProfiles:
    """Test audience profile definitions."""

    def test_all_audiences_defined(self):
        """Test that all expected audiences are defined."""
        expected = ["质控科", "信息科", "临床医生", "科室主任"]
        for audience in expected:
            assert audience in AUDIENCE_PROFILES

    def test_audience_has_required_fields(self):
        """Test that each audience has required fields."""
        required_fields = ["description", "focus", "level", "level_guidance"]
        for audience, profile in AUDIENCE_PROFILES.items():
            for field in required_fields:
                assert field in profile, f"Missing {field} for {audience}"


class TestGraphNarrative:
    """Test GraphNarrative data class."""

    def test_to_dict(self):
        """Test serialization to dict."""
        narrative = GraphNarrative(
            overall_structure="结构清晰",
            event_distribution="分布均匀",
            key_paths="路径完整",
            notable_features="无异常"
        )
        result = narrative.to_dict()

        assert isinstance(result, dict)
        assert result["overall_structure"] == "结构清晰"
        assert result["event_distribution"] == "分布均匀"
        assert result["key_paths"] == "路径完整"
        assert result["notable_features"] == "无异常"


class TestAnomalyNarrative:
    """Test AnomalyNarrative data class."""

    def test_to_dict(self):
        """Test serialization to dict."""
        narrative = AnomalyNarrative(
            anomaly_type="cycle",
            summary="检测到环",
            clinical_significance="逻辑矛盾",
            possible_causes=["数据错误"],
            recommendations=["核实"]
        )
        result = narrative.to_dict()

        assert isinstance(result, dict)
        assert result["anomaly_type"] == "cycle"
        assert result["summary"] == "检测到环"
        assert result["possible_causes"] == ["数据错误"]
        assert result["recommendations"] == ["核实"]


class TestFullNarrativeReport:
    """Test FullNarrativeReport data class."""

    def test_to_dict(self):
        """Test serialization to dict."""
        graph_narrative = GraphNarrative(
            overall_structure="结构清晰",
            event_distribution="分布均匀",
            key_paths="路径完整",
            notable_features="无异常"
        )
        anomaly_narratives = [
            AnomalyNarrative(
                anomaly_type="cycle",
                summary="检测到环",
                clinical_significance="逻辑矛盾",
                possible_causes=["数据错误"],
                recommendations=["核实"]
            )
        ]

        report = FullNarrativeReport(
            graph_narrative=graph_narrative,
            anomaly_narratives=anomaly_narratives,
            overall_assessment="需要关注",
            priority_items=["高优先级异常"],
            audience="质控科"
        )
        result = report.to_dict()

        assert isinstance(result, dict)
        assert result["audience"] == "质控科"
        assert result["overall_assessment"] == "需要关注"
        assert len(result["anomaly_narratives"]) == 1
