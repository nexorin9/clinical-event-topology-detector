"""Unit tests for AnomalyReporter module."""
import pytest
import networkx as nx

from src.report_generator import (
    AnomalyReporter,
    AggregatedAnomaly,
    AnomalyGroup,
    AggregatedReport
)
from src.anomaly_detectors import (
    CycleAnomaly,
    IsolatedNodeAnomaly,
    LongPathAnomaly,
    AnomalousRelationAnomaly,
    AnomalyReport
)
from src.models import EventType, RelationType


class TestAnomalyReporter:
    """Test cases for AnomalyReporter class."""

    def create_sample_anomalies(self):
        """Create sample anomalies for testing."""
        # Create cycle anomaly
        cycle = CycleAnomaly(
            cycle_id="cycle_0001",
            nodes=["node_a", "node_b", "node_c"],
            edges=[("node_a", "node_b"), ("node_b", "node_c"), ("node_c", "node_a")],
            severity=0.8,
            cycle_type="simple",
            causal_strength=0.7,
            explanation="检测到环状结构异常"
        )

        # Create isolated node anomaly
        isolated = IsolatedNodeAnomaly(
            node_id="node_d",
            event_type="DIAGNOSIS",
            event_name="未知诊断",
            severity=0.6,
            isolation_type="isolated",
            degree_in=0,
            degree_out=0,
            explanation="孤立诊断节点"
        )

        # Create long path anomaly
        long_path = LongPathAnomaly(
            path=["node_a", "node_b", "node_c", "node_d", "node_e", "node_f", "node_g", "node_h", "node_i"],
            path_length=9,
            severity=0.75,
            path_type="symptom_to_diagnosis",
            critical_nodes=["node_c", "node_f", "node_i"],
            explanation="从症状到诊断的路径过长"
        )

        # Create anomalous relation anomaly
        anomalous_rel = AnomalousRelationAnomaly(
            relation_id="anom_rel_0001",
            source_id="node_x",
            target_id="node_y",
            relation_type="OPPOSES",
            source_type="DIAGNOSIS",
            target_type="DIAGNOSIS",
            severity=0.55,
            reason="诊断之间不应该存在OPPOSES关系",
            explanation=None
        )

        return [cycle], [isolated], [long_path], [anomalous_rel]

    def test_init_with_individual_lists(self):
        """Test initialization with individual anomaly lists."""
        cycles, isolated, long_paths, anomalous = self.create_sample_anomalies()

        reporter = AnomalyReporter(
            cycle_anomalies=cycles,
            isolated_node_anomalies=isolated,
            long_path_anomalies=long_paths,
            anomalous_relation_anomalies=anomalous
        )

        assert len(reporter.cycle_anomalies) == 1
        assert len(reporter.isolated_node_anomalies) == 1
        assert len(reporter.long_path_anomalies) == 1
        assert len(reporter.anomalous_relation_anomalies) == 1

    def test_init_from_anomaly_report(self):
        """Test initialization from AnomalyReport."""
        cycles, isolated, long_paths, anomalous = self.create_sample_anomalies()

        report = AnomalyReport(
            cycle_anomalies=cycles,
            isolated_node_anomalies=isolated,
            long_path_anomalies=long_paths,
            anomalous_relation_anomalies=anomalous
        )

        reporter = AnomalyReporter.from_anomaly_report(report)

        assert len(reporter.cycle_anomalies) == 1
        assert len(reporter.isolated_node_anomalies) == 1
        assert len(reporter.long_path_anomalies) == 1
        assert len(reporter.anomalous_relation_anomalies) == 1

    def test_aggregate_anomalies(self):
        """Test aggregation of all anomaly types."""
        cycles, isolated, long_paths, anomalous = self.create_sample_anomalies()

        reporter = AnomalyReporter(
            cycle_anomalies=cycles,
            isolated_node_anomalies=isolated,
            long_path_anomalies=long_paths,
            anomalous_relation_anomalies=anomalous
        )

        aggregated = reporter.aggregate_anomalies()

        assert len(aggregated) == 4
        assert all(isinstance(a, AggregatedAnomaly) for a in aggregated)

        # Check anomaly types
        types = [a.anomaly_type for a in aggregated]
        assert "cycle" in types
        assert "isolated_node" in types
        assert "long_path" in types
        assert "anomalous_relation" in types

    def test_aggregate_empty_anomalies(self):
        """Test aggregation with no anomalies."""
        reporter = AnomalyReporter()
        aggregated = reporter.aggregate_anomalies()

        assert len(aggregated) == 0

    def test_compute_overall_severity(self):
        """Test overall severity computation."""
        cycles, isolated, long_paths, anomalous = self.create_sample_anomalies()

        reporter = AnomalyReporter(
            cycle_anomalies=cycles,
            isolated_node_anomalies=isolated,
            long_path_anomalies=long_paths,
            anomalous_relation_anomalies=anomalous
        )

        aggregated = reporter.aggregate_anomalies()
        overall = reporter.compute_overall_severity(aggregated)

        assert 0.0 <= overall <= 1.0
        # Should be weighted average around 0.7 given the input severities
        assert overall > 0.5

    def test_compute_overall_severity_empty(self):
        """Test severity computation with no anomalies."""
        reporter = AnomalyReporter()
        overall = reporter.compute_overall_severity([])

        assert overall == 0.0

    def test_group_by_event(self):
        """Test grouping anomalies by event."""
        cycles, isolated, long_paths, anomalous = self.create_sample_anomalies()

        reporter = AnomalyReporter(
            cycle_anomalies=cycles,
            isolated_node_anomalies=isolated,
            long_path_anomalies=long_paths,
            anomalous_relation_anomalies=anomalous
        )

        aggregated = reporter.aggregate_anomalies()
        groups = reporter.group_by_event(aggregated)

        assert len(groups) > 0
        assert all(g.group_type == "by_event" for g in groups)
        assert all(isinstance(g, AnomalyGroup) for g in groups)

    def test_group_by_type(self):
        """Test grouping anomalies by type."""
        cycles, isolated, long_paths, anomalous = self.create_sample_anomalies()

        reporter = AnomalyReporter(
            cycle_anomalies=cycles,
            isolated_node_anomalies=isolated,
            long_path_anomalies=long_paths,
            anomalous_relation_anomalies=anomalous
        )

        aggregated = reporter.aggregate_anomalies()
        groups = reporter.group_by_type(aggregated)

        assert len(groups) == 4  # One per type
        type_ids = [g.group_id for g in groups]
        assert "type_cycle" in type_ids
        assert "type_isolated_node" in type_ids
        assert "type_long_path" in type_ids
        assert "type_anomalous_relation" in type_ids

    def test_group_by_severity(self):
        """Test grouping anomalies by severity level."""
        cycles, isolated, long_paths, anomalous = self.create_sample_anomalies()

        reporter = AnomalyReporter(
            cycle_anomalies=cycles,
            isolated_node_anomalies=isolated,
            long_path_anomalies=long_paths,
            anomalous_relation_anomalies=anomalous
        )

        aggregated = reporter.aggregate_anomalies()
        groups = reporter.group_by_severity(aggregated)

        # Should have high severity group (severity >= 0.7)
        high_group = next((g for g in groups if g.group_id == "severity_high"), None)
        assert high_group is not None

        # Medium group (0.4 <= severity < 0.7)
        medium_group = next((g for g in groups if g.group_id == "severity_medium"), None)
        assert medium_group is not None

    def test_filter_low_confidence(self):
        """Test filtering low confidence anomalies."""
        cycles, isolated, long_paths, anomalous = self.create_sample_anomalies()

        reporter = AnomalyReporter(
            cycle_anomalies=cycles,
            isolated_node_anomalies=isolated,
            long_path_anomalies=long_paths,
            anomalous_relation_anomalies=anomalous
        )

        aggregated = reporter.aggregate_anomalies()
        filtered = reporter.filter_low_confidence(aggregated, threshold=0.7)

        # Only cycle (0.8) and long_path (0.75) should pass 0.7 threshold
        assert len(filtered) == 2

    def test_filter_low_confidence_default(self):
        """Test filtering with default threshold."""
        cycles, isolated, long_paths, anomalous = self.create_sample_anomalies()

        reporter = AnomalyReporter(
            cycle_anomalies=cycles,
            isolated_node_anomalies=isolated,
            long_path_anomalies=long_paths,
            anomalous_relation_anomalies=anomalous
        )

        aggregated = reporter.aggregate_anomalies()
        filtered = reporter.filter_low_confidence(aggregated)

        # Default threshold is 0.5, all 4 should pass
        assert len(filtered) == 4

    def test_deduplicate(self):
        """Test deduplication of anomalies."""
        # Create two anomalies with same nodes and type
        agg1 = AggregatedAnomaly(
            anomaly_id="agg_0001",
            anomaly_type="cycle",
            involved_nodes=["node_a", "node_b"],
            severity=0.6,
            confidence=0.6,
            raw_anomaly=None,
            description="Test 1"
        )

        agg2 = AggregatedAnomaly(
            anomaly_id="agg_0002",
            anomaly_type="cycle",
            involved_nodes=["node_b", "node_a"],  # Same nodes, different order
            severity=0.8,  # Higher severity
            confidence=0.8,
            raw_anomaly=None,
            description="Test 2"
        )

        reporter = AnomalyReporter()
        deduplicated = reporter.deduplicate([agg1, agg2])

        assert len(deduplicated) == 1
        assert deduplicated[0].severity == 0.8

    def test_generate_summary(self):
        """Test summary generation."""
        cycles, isolated, long_paths, anomalous = self.create_sample_anomalies()

        reporter = AnomalyReporter(
            cycle_anomalies=cycles,
            isolated_node_anomalies=isolated,
            long_path_anomalies=long_paths,
            anomalous_relation_anomalies=anomalous
        )

        aggregated = reporter.aggregate_anomalies()
        summary = reporter.generate_summary(aggregated)

        assert summary["total_anomalies"] == 4
        assert "overall_severity" in summary
        assert "by_type" in summary
        assert "by_severity_level" in summary
        assert "key_findings" in summary
        assert len(summary["key_findings"]) > 0

    def test_generate_summary_empty(self):
        """Test summary with no anomalies."""
        reporter = AnomalyReporter()
        summary = reporter.generate_summary([])

        assert summary["total_anomalies"] == 0
        assert summary["overall_severity"] == 0.0
        assert summary["key_findings"] == ["未检测到异常"]

    def test_generate_full_report(self):
        """Test full report generation."""
        cycles, isolated, long_paths, anomalous = self.create_sample_anomalies()

        reporter = AnomalyReporter(
            cycle_anomalies=cycles,
            isolated_node_anomalies=isolated,
            long_path_anomalies=long_paths,
            anomalous_relation_anomalies=anomalous
        )

        report = reporter.generate_full_report()

        assert isinstance(report, AggregatedReport)
        assert report.total_anomalies > 0
        assert report.overall_severity > 0
        assert len(report.by_type) == 4
        assert report.events_involved > 0

    def test_to_dict(self):
        """Test dictionary export."""
        cycles, isolated, long_paths, anomalous = self.create_sample_anomalies()

        reporter = AnomalyReporter(
            cycle_anomalies=cycles,
            isolated_node_anomalies=isolated,
            long_path_anomalies=long_paths,
            anomalous_relation_anomalies=anomalous
        )

        reporter.generate_full_report()
        result = reporter.to_dict()

        assert isinstance(result, dict)
        assert "total_anomalies" in result
        assert "overall_severity" in result
        assert "aggregated_anomalies" in result

    def test_to_json(self):
        """Test JSON export."""
        cycles, isolated, long_paths, anomalous = self.create_sample_anomalies()

        reporter = AnomalyReporter(
            cycle_anomalies=cycles,
            isolated_node_anomalies=isolated,
            long_path_anomalies=long_paths,
            anomalous_relation_anomalies=anomalous
        )

        reporter.generate_full_report()
        json_str = reporter.to_json()

        assert isinstance(json_str, str)
        assert "total_anomalies" in json_str

    def test_type_weights(self):
        """Test that type weights affect overall severity with multiple anomalies."""
        # Reporter 1: one cycle anomaly (weight 1.2) and one long_path anomaly (weight 0.9)
        # Both have same severity 0.5
        cycles = [
            CycleAnomaly(
                cycle_id="cycle_0001",
                nodes=["node_a", "node_b"],
                edges=[("node_a", "node_b"), ("node_b", "node_a")],
                severity=0.5,
                cycle_type="simple",
                causal_strength=0.5
            )
        ]

        long_paths = [
            LongPathAnomaly(
                path=["node_a", "node_b", "node_c", "node_d", "node_e", "node_f", "node_g", "node_h", "node_i"],
                path_length=9,
                severity=0.5,
                path_type="symptom_to_diagnosis",
                critical_nodes=[]
            )
        ]

        # Reporter 1: cycle + long_path (should have higher weighted average)
        reporter1 = AnomalyReporter(
            cycle_anomalies=cycles,
            long_path_anomalies=long_paths
        )

        # Reporter 2: two long_path anomalies (should have lower weighted average)
        reporter2 = AnomalyReporter(
            long_path_anomalies=[
                LongPathAnomaly(
                    path=["node_x", "node_y", "node_z"],
                    path_length=3,
                    severity=0.5,
                    path_type="symptom_to_diagnosis",
                    critical_nodes=[]
                ),
                LongPathAnomaly(
                    path=["node_p", "node_q", "node_r", "node_s"],
                    path_length=4,
                    severity=0.5,
                    path_type="symptom_to_diagnosis",
                    critical_nodes=[]
                )
            ]
        )

        aggregated1 = reporter1.aggregate_anomalies()
        aggregated2 = reporter2.aggregate_anomalies()

        severity1 = reporter1.compute_overall_severity(aggregated1)
        severity2 = reporter2.compute_overall_severity(aggregated2)

        # Reporter 1 has cycle (weight 1.2) + long_path (weight 0.9)
        # Weighted avg = (0.5*1.2 + 0.5*0.9) / (1.2 + 0.9) = 1.05/2.1 = 0.5
        # Reporter 2 has two long_paths (weight 0.9 each)
        # Weighted avg = (0.5*0.9 + 0.5*0.9) / (0.9 + 0.9) = 0.9/1.8 = 0.5
        # Actually both give 0.5, so the test needs different severities

        # Use different severities to properly test weights
        cycles_high = [
            CycleAnomaly(
                cycle_id="cycle_0001",
                nodes=["node_a", "node_b"],
                edges=[("node_a", "node_b"), ("node_b", "node_a")],
                severity=0.8,  # Higher severity, higher weight
                cycle_type="simple",
                causal_strength=0.5
            )
        ]

        long_paths_low = [
            LongPathAnomaly(
                path=["node_a", "node_b", "node_c", "node_d", "node_e", "node_f", "node_g", "node_h", "node_i"],
                path_length=9,
                severity=0.4,  # Lower severity, lower weight
                path_type="symptom_to_diagnosis",
                critical_nodes=[]
            )
        ]

        # Reporter 3: cycle (0.8, weight 1.2) + long_path (0.4, weight 0.9)
        reporter3 = AnomalyReporter(
            cycle_anomalies=cycles_high,
            long_path_anomalies=long_paths_low
        )

        # Reporter 4: two long_paths (0.4 each, weight 0.9)
        reporter4 = AnomalyReporter(
            long_path_anomalies=[
                LongPathAnomaly(
                    path=["node_x", "node_y", "node_z"],
                    path_length=3,
                    severity=0.4,
                    path_type="symptom_to_diagnosis",
                    critical_nodes=[]
                ),
                LongPathAnomaly(
                    path=["node_p", "node_q", "node_r", "node_s"],
                    path_length=4,
                    severity=0.4,
                    path_type="symptom_to_diagnosis",
                    critical_nodes=[]
                )
            ]
        )

        aggregated3 = reporter3.aggregate_anomalies()
        aggregated4 = reporter4.aggregate_anomalies()

        severity3 = reporter3.compute_overall_severity(aggregated3)
        severity4 = reporter4.compute_overall_severity(aggregated4)

        # Reporter 3: (0.8*1.2 + 0.4*0.9) / (1.2 + 0.9) = (0.96 + 0.36) / 2.1 = 1.32/2.1 = 0.6286
        # Reporter 4: (0.4*0.9 + 0.4*0.9) / (0.9 + 0.9) = 0.72/1.8 = 0.4
        # So reporter3 should have higher overall severity
        assert severity3 > severity4