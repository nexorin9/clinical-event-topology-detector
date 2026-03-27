"""Unit tests for IsolatedNodeDetector module."""
import pytest
import networkx as nx

from src.anomaly_detectors import IsolatedNodeDetector, IsolatedNodeAnomaly
from src.models import EventType, RelationType


class TestIsolatedNodeDetector:
    """Test cases for IsolatedNodeDetector class."""

    def create_normal_graph(self) -> nx.DiGraph:
        """Create a normal test graph without isolated or orphan nodes.

        Uses a cyclic graph where all nodes have both incoming and outgoing edges.
        """
        graph = nx.DiGraph()

        # Add nodes with attributes - fully connected cycle
        events = [
            ("symptom_1", "头晕", EventType.SYMPTOM),
            ("exam_1", "心电图", EventType.EXAM),
            ("diagnosis_1", "心律失常", EventType.DIAGNOSIS),
            ("treatment_1", "药物治疗", EventType.TREATMENT),
        ]

        for node_id, name, event_type in events:
            graph.add_node(node_id, name=name, event_type=event_type.value)

        # Add edges forming a cycle: all nodes have both in and out edges
        graph.add_edge("symptom_1", "exam_1", relation_id="rel_1",
                      relation_type=RelationType.CAUSAL.value, strength=0.8)
        graph.add_edge("exam_1", "diagnosis_1", relation_id="rel_2",
                      relation_type=RelationType.SUPPORTS.value, strength=0.9)
        graph.add_edge("diagnosis_1", "treatment_1", relation_id="rel_3",
                      relation_type=RelationType.CAUSAL.value, strength=0.7)
        # Close the cycle - no true orphans
        graph.add_edge("treatment_1", "symptom_1", relation_id="rel_4",
                      relation_type=RelationType.RESULT.value, strength=0.5)

        return graph

    def create_graph_with_isolated_nodes(self) -> nx.DiGraph:
        """Create a graph with isolated nodes."""
        graph = nx.DiGraph()

        # Add connected nodes
        graph.add_node("symptom_1", name="头晕", event_type=EventType.SYMPTOM.value)
        graph.add_node("exam_1", name="心电图", event_type=EventType.EXAM.value)
        graph.add_edge("symptom_1", "exam_1", relation_id="rel_1",
                      relation_type=RelationType.CAUSAL.value, strength=0.8)

        # Add isolated nodes (completely disconnected)
        graph.add_node("isolated_1", name="孤立症状", event_type=EventType.SYMPTOM.value)
        graph.add_node("isolated_2", name="孤立诊断", event_type=EventType.DIAGNOSIS.value)

        return graph

    def create_graph_with_orphan_nodes(self) -> nx.DiGraph:
        """Create a graph with orphan nodes (only incoming or outgoing edges)."""
        graph = nx.DiGraph()

        # Add a normal chain
        graph.add_node("symptom_1", name="头晕", event_type=EventType.SYMPTOM.value)
        graph.add_node("exam_1", name="心电图", event_type=EventType.EXAM.value)
        graph.add_node("diagnosis_1", name="心律失常", event_type=EventType.DIAGNOSIS.value)
        graph.add_edge("symptom_1", "exam_1", relation_id="rel_1",
                      relation_type=RelationType.CAUSAL.value, strength=0.8)
        graph.add_edge("exam_1", "diagnosis_1", relation_id="rel_2",
                      relation_type=RelationType.SUPPORTS.value, strength=0.9)

        # Add orphan source (only outgoing edges)
        graph.add_node("orphan_source", name="孤立源头", event_type=EventType.SYMPTOM.value)
        graph.add_edge("orphan_source", "symptom_1", relation_id="rel_3",
                      relation_type=RelationType.BEFORE.value, strength=0.6)

        # Add orphan sink (only incoming edges)
        graph.add_node("orphan_sink", name="孤立终点", event_type=EventType.TREATMENT.value)
        graph.add_edge("diagnosis_1", "orphan_sink", relation_id="rel_4",
                      relation_type=RelationType.CAUSAL.value, strength=0.7)

        return graph

    def create_graph_with_mixed_anomalies(self) -> nx.DiGraph:
        """Create a graph with various isolation anomalies."""
        graph = nx.DiGraph()

        # Normal cycle path
        graph.add_node("s1", name="症状1", event_type=EventType.SYMPTOM.value)
        graph.add_node("e1", name="检查1", event_type=EventType.EXAM.value)
        graph.add_node("d1", name="诊断1", event_type=EventType.DIAGNOSIS.value)
        graph.add_edge("s1", "e1", relation_id="r1", relation_type=RelationType.CAUSAL.value, strength=0.8)
        graph.add_edge("e1", "d1", relation_id="r2", relation_type=RelationType.SUPPORTS.value, strength=0.9)
        graph.add_edge("d1", "s1", relation_id="r3", relation_type=RelationType.RESULT.value, strength=0.5)

        # Completely isolated high-priority node
        graph.add_node("iso_diag", name="孤立重要诊断", event_type=EventType.DIAGNOSIS.value)

        # Orphan sink (treatment with no follow-up)
        graph.add_node("orphan_treat", name="无后治疗", event_type=EventType.TREATMENT.value)
        graph.add_edge("d1", "orphan_treat", relation_id="r4", relation_type=RelationType.CAUSAL.value, strength=0.7)

        return graph

    # ===== Test: detect_isolated_nodes =====

    def test_detect_isolated_nodes_none_exist(self):
        """Test that detect_isolated_nodes returns empty for normal graph."""
        graph = self.create_normal_graph()
        detector = IsolatedNodeDetector(graph)
        isolated = detector.detect_isolated_nodes()

        assert isolated == []

    def test_detect_isolated_nodes_finds_isolated(self):
        """Test detection of completely isolated nodes."""
        graph = self.create_graph_with_isolated_nodes()
        detector = IsolatedNodeDetector(graph)
        isolated = detector.detect_isolated_nodes()

        assert len(isolated) == 2
        assert "isolated_1" in isolated
        assert "isolated_2" in isolated

    def test_detect_isolated_nodes_none_isolated_in_chain(self):
        """Test that a simple chain has no isolated nodes."""
        graph = nx.DiGraph()
        graph.add_node("a", name="A", event_type=EventType.SYMPTOM.value)
        graph.add_node("b", name="B", event_type=EventType.EXAM.value)
        graph.add_node("c", name="C", event_type=EventType.DIAGNOSIS.value)
        graph.add_edge("a", "b", relation_id="r1", relation_type=RelationType.CAUSAL.value, strength=0.8)
        graph.add_edge("b", "c", relation_id="r2", relation_type=RelationType.CAUSAL.value, strength=0.8)

        detector = IsolatedNodeDetector(graph)
        isolated = detector.detect_isolated_nodes()

        assert isolated == []

    # ===== Test: analyze_orphan_events =====

    def test_analyze_orphan_events_none_exist(self):
        """Test that analyze_orphan_events returns empty for normal graph."""
        graph = self.create_normal_graph()
        detector = IsolatedNodeDetector(graph)
        orphans = detector.analyze_orphan_events()

        assert orphans == {}

    def test_analyze_orphan_events_finds_source(self):
        """Test detection of orphan source nodes."""
        graph = self.create_graph_with_orphan_nodes()
        detector = IsolatedNodeDetector(graph)
        orphans = detector.analyze_orphan_events()

        assert "orphan_source" in orphans
        assert orphans["orphan_source"]["orphan_type"] == "source"
        assert orphans["orphan_source"]["out_degree"] > 0
        assert orphans["orphan_source"]["in_degree"] == 0

    def test_analyze_orphan_events_finds_sink(self):
        """Test detection of orphan sink nodes."""
        graph = self.create_graph_with_orphan_nodes()
        detector = IsolatedNodeDetector(graph)
        orphans = detector.analyze_orphan_events()

        assert "orphan_sink" in orphans
        assert orphans["orphan_sink"]["orphan_type"] == "sink"
        assert orphans["orphan_sink"]["in_degree"] > 0
        assert orphans["orphan_sink"]["out_degree"] == 0

    def test_analyze_orphan_events_finds_both_types(self):
        """Test detection of both source and sink orphan nodes."""
        graph = self.create_graph_with_orphan_nodes()
        detector = IsolatedNodeDetector(graph)
        orphans = detector.analyze_orphan_events()

        orphan_types = [info["orphan_type"] for info in orphans.values()]
        assert "source" in orphan_types
        assert "sink" in orphan_types

    # ===== Test: severity_scoring =====

    def test_severity_scoring_diagnosis_isolated(self):
        """Test that isolated DIAGNOSIS gets high severity."""
        graph = self.create_graph_with_mixed_anomalies()
        detector = IsolatedNodeDetector(graph)

        severity = detector.severity_scoring("iso_diag")
        # DIAGNOSIS type should have high weight
        assert 0.6 <= severity <= 1.0

    def test_severity_scoring_symptom_isolated(self):
        """Test that isolated SYMPTOM gets moderate severity."""
        graph = self.create_graph_with_isolated_nodes()
        detector = IsolatedNodeDetector(graph)

        severity = detector.severity_scoring("isolated_1")
        # SYMPTOM type should have moderate weight
        assert 0.4 <= severity <= 0.8

    def test_severity_scoring_with_orphan_info(self):
        """Test severity scoring with orphan info."""
        graph = self.create_graph_with_mixed_anomalies()
        detector = IsolatedNodeDetector(graph)

        orphan_info = {"in_degree": 1, "out_degree": 0, "orphan_type": "sink"}
        severity = detector.severity_scoring("orphan_treat", orphan_info)

        # Severity should be higher for isolated high-importance types
        assert 0.0 <= severity <= 1.0

    # ===== Test: detect method =====

    def test_detect_returns_anomaly_objects(self):
        """Test that detect() returns IsolatedNodeAnomaly objects."""
        graph = self.create_graph_with_isolated_nodes()
        detector = IsolatedNodeDetector(graph)
        anomalies = detector.detect()

        assert len(anomalies) == 2
        for anomaly in anomalies:
            assert isinstance(anomaly, IsolatedNodeAnomaly)
            assert anomaly.severity > 0.0
            assert anomaly.isolation_type == "isolated"

    def test_detect_normal_graph_returns_empty(self):
        """Test that detect() returns empty for normal graph."""
        graph = self.create_normal_graph()
        detector = IsolatedNodeDetector(graph)
        anomalies = detector.detect()

        # Normal graph should have no significant anomalies
        assert len(anomalies) == 0

    def test_detect_mixed_anomalies(self):
        """Test detection of mixed isolation anomalies."""
        graph = self.create_graph_with_mixed_anomalies()
        detector = IsolatedNodeDetector(graph)
        anomalies = detector.detect()

        # Should find isolated diagnosis and orphan sink
        assert len(anomalies) >= 2

        isolation_types = [a.isolation_type for a in anomalies]
        assert "isolated" in isolation_types
        assert "orphan_in" in isolation_types

    def test_detect_anomaly_has_correct_attributes(self):
        """Test that detected anomalies have all required attributes."""
        graph = self.create_graph_with_isolated_nodes()
        detector = IsolatedNodeDetector(graph)
        anomalies = detector.detect()

        for anomaly in anomalies:
            assert anomaly.node_id is not None
            assert anomaly.event_type is not None
            assert anomaly.event_name is not None
            assert 0.0 <= anomaly.severity <= 1.0
            assert anomaly.isolation_type in ["isolated", "orphan_in", "orphan_out"]
            assert anomaly.degree_in >= 0
            assert anomaly.degree_out >= 0
            assert anomaly.explanation is not None

    # ===== Test: IsolatedNodeAnomaly to_dict =====

    def test_isolated_node_anomaly_serialization(self):
        """Test IsolatedNodeAnomaly to_dict method."""
        anomaly = IsolatedNodeAnomaly(
            node_id="test_node",
            event_type="DIAGNOSIS",
            event_name="测试诊断",
            severity=0.75,
            isolation_type="isolated",
            degree_in=0,
            degree_out=0,
            explanation="Test explanation"
        )

        result = anomaly.to_dict()

        assert result["node_id"] == "test_node"
        assert result["event_type"] == "DIAGNOSIS"
        assert result["event_name"] == "测试诊断"
        assert result["severity"] == 0.75
        assert result["isolation_type"] == "isolated"
        assert result["degree_in"] == 0
        assert result["degree_out"] == 0
        assert result["explanation"] == "Test explanation"

    # ===== Test: Edge cases =====

    def test_empty_graph(self):
        """Test detection on empty graph."""
        graph = nx.DiGraph()
        detector = IsolatedNodeDetector(graph)

        isolated = detector.detect_isolated_nodes()
        orphans = detector.analyze_orphan_events()
        anomalies = detector.detect()

        assert isolated == []
        assert orphans == {}
        assert anomalies == []

    def test_single_node_graph(self):
        """Test detection on single node graph."""
        graph = nx.DiGraph()
        graph.add_node("only", name="唯一节点", event_type=EventType.SYMPTOM.value)

        detector = IsolatedNodeDetector(graph)
        isolated = detector.detect_isolated_nodes()
        anomalies = detector.detect()

        # Single node with no edges is isolated
        assert len(isolated) == 1
        assert "only" in isolated
        assert len(anomalies) == 1

    def test_all_nodes_connected_dense_graph(self):
        """Test detection on dense graph with all nodes having in/out edges."""
        graph = nx.DiGraph()

        nodes = [
            ("n1", "节点1", EventType.SYMPTOM),
            ("n2", "节点2", EventType.EXAM),
            ("n3", "节点3", EventType.DIAGNOSIS),
        ]

        for node_id, name, event_type in nodes:
            graph.add_node(node_id, name=name, event_type=event_type.value)

        # Fully connected cycle: n1 -> n2 -> n3 -> n1
        # Each node has both in_degree >= 1 and out_degree >= 1
        graph.add_edge("n1", "n2", relation_id="r1", relation_type=RelationType.CAUSAL.value, strength=0.8)
        graph.add_edge("n2", "n3", relation_id="r2", relation_type=RelationType.SUPPORTS.value, strength=0.9)
        graph.add_edge("n3", "n1", relation_id="r3", relation_type=RelationType.RESULT.value, strength=0.7)

        detector = IsolatedNodeDetector(graph)
        isolated = detector.detect_isolated_nodes()
        orphans = detector.analyze_orphan_events()

        assert isolated == []
        assert orphans == {}

    def test_treatment_orphan_vs_nursing_orphan(self):
        """Test that TREATMENT orphan gets higher severity than NURSING orphan."""
        graph = nx.DiGraph()

        # Both have only incoming edges
        graph.add_node("source", name="源", event_type=EventType.SYMPTOM.value)
        graph.add_node("treat_orphan", name="治疗孤立", event_type=EventType.TREATMENT.value)
        graph.add_node("nurse_orphan", name="护理孤立", event_type=EventType.NURSING.value)
        graph.add_edge("source", "treat_orphan", relation_id="r1", relation_type=RelationType.CAUSAL.value, strength=0.8)
        graph.add_edge("source", "nurse_orphan", relation_id="r2", relation_type=RelationType.CAUSAL.value, strength=0.8)

        detector = IsolatedNodeDetector(graph)
        orphans = detector.analyze_orphan_events()

        treat_severity = detector.severity_scoring("treat_orphan", orphans["treat_orphan"])
        nurse_severity = detector.severity_scoring("nurse_orphan", orphans["nurse_orphan"])

        # TREATMENT should have higher base weight than NURSING
        assert treat_severity > nurse_severity


if __name__ == "__main__":
    pytest.main([__file__, "-v"])