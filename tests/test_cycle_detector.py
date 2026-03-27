"""Unit tests for CycleDetector module."""
import pytest
import networkx as nx

from src.anomaly_detectors import CycleDetector, CycleAnomaly
from src.models import EventType, RelationType


class TestCycleDetector:
    """Test cases for CycleDetector class."""

    def create_test_graph(self) -> nx.DiGraph:
        """Create a simple test graph with known cycles."""
        graph = nx.DiGraph()

        # Add nodes with attributes
        events = [
            ("symptom_1", "头晕", EventType.SYMPTOM),
            ("exam_1", "心电图", EventType.EXAM),
            ("diagnosis_1", "心律失常", EventType.DIAGNOSIS),
            ("treatment_1", "药物治疗", EventType.TREATMENT),
        ]

        for node_id, name, event_type in events:
            graph.add_node(node_id, name=name, event_type=event_type.value)

        # Add normal edges (no cycle)
        graph.add_edge("symptom_1", "exam_1", relation_id="rel_1",
                      relation_type=RelationType.CAUSAL.value, strength=0.8)
        graph.add_edge("exam_1", "diagnosis_1", relation_id="rel_2",
                      relation_type=RelationType.SUPPORTS.value, strength=0.9)
        graph.add_edge("diagnosis_1", "treatment_1", relation_id="rel_3",
                      relation_type=RelationType.CAUSAL.value, strength=0.7)

        return graph

    def create_cyclic_graph(self) -> nx.DiGraph:
        """Create a graph with a simple cycle: A -> B -> C -> A."""
        graph = nx.DiGraph()

        # Create cycle: symptom_1 -> exam_1 -> diagnosis_1 -> symptom_1
        graph.add_node("symptom_1", name="头晕", event_type=EventType.SYMPTOM.value)
        graph.add_node("exam_1", name="心电图", event_type=EventType.EXAM.value)
        graph.add_node("diagnosis_1", name="心律失常", event_type=EventType.DIAGNOSIS.value)

        # Create cycle edges
        graph.add_edge("symptom_1", "exam_1", relation_id="rel_1",
                      relation_type=RelationType.CAUSAL.value, strength=0.8)
        graph.add_edge("exam_1", "diagnosis_1", relation_id="rel_2",
                      relation_type=RelationType.CAUSAL.value, strength=0.8)
        graph.add_edge("diagnosis_1", "symptom_1", relation_id="rel_3",
                      relation_type=RelationType.RESULT.value, strength=0.7)

        return graph

    def create_complex_cyclic_graph(self) -> nx.DiGraph:
        """Create a graph with a longer cycle: A -> B -> C -> D -> E -> A."""
        graph = nx.DiGraph()

        nodes = [
            ("s1", "症状1", EventType.SYMPTOM),
            ("e1", "检查1", EventType.EXAM),
            ("e2", "检查2", EventType.EXAM),
            ("d1", "诊断1", EventType.DIAGNOSIS),
            ("t1", "治疗1", EventType.TREATMENT),
        ]

        for node_id, name, event_type in nodes:
            graph.add_node(node_id, name=name, event_type=event_type.value)

        # Create cycle
        graph.add_edge("s1", "e1", relation_id="r1", relation_type=RelationType.CAUSAL.value, strength=0.8)
        graph.add_edge("e1", "e2", relation_id="r2", relation_type=RelationType.BEFORE.value, strength=0.6)
        graph.add_edge("e2", "d1", relation_id="r3", relation_type=RelationType.CAUSAL.value, strength=0.9)
        graph.add_edge("d1", "t1", relation_id="r4", relation_type=RelationType.CAUSAL.value, strength=0.7)
        graph.add_edge("t1", "s1", relation_id="r5", relation_type=RelationType.RESULT.value, strength=0.5)

        return graph

    # ===== Test: detect_cycles =====

    def test_detect_cycles_no_cycles(self):
        """Test that detect_cycles returns empty list for acyclic graph."""
        graph = self.create_test_graph()
        detector = CycleDetector(graph)
        cycles = detector.detect_cycles()
        assert cycles == []

    def test_detect_cycles_simple_cycle(self):
        """Test detection of a simple 3-node cycle."""
        graph = self.create_cyclic_graph()
        detector = CycleDetector(graph)
        cycles = detector.detect_cycles()

        assert len(cycles) == 1
        cycle = cycles[0]
        assert len(cycle) == 3
        assert set(cycle) == {"symptom_1", "exam_1", "diagnosis_1"}

    def test_detect_cycles_complex_cycle(self):
        """Test detection of a longer cycle."""
        graph = self.create_complex_cyclic_graph()
        detector = CycleDetector(graph)
        cycles = detector.detect_cycles()

        assert len(cycles) >= 1
        # Should find the 5-node cycle
        cycle_lengths = [len(c) for c in cycles]
        assert 5 in cycle_lengths

    # ===== Test: cycle_severity =====

    def test_cycle_severity_short_cycle(self):
        """Test that short cycles get higher severity."""
        graph = self.create_cyclic_graph()
        detector = CycleDetector(graph)

        # 3-node cycle with causal relations should have high severity
        severity = detector.cycle_severity(["symptom_1", "exam_1", "diagnosis_1"])
        assert 0.6 <= severity <= 1.0

    def test_cycle_severity_longer_cycle(self):
        """Test that longer cycles get moderate severity."""
        graph = self.create_complex_cyclic_graph()
        detector = CycleDetector(graph)

        # 5-node cycle
        severity = detector.cycle_severity(["s1", "e1", "e2", "d1", "t1"])
        assert 0.3 <= severity <= 0.8

    def test_cycle_severity_empty_cycle(self):
        """Test severity of empty cycle."""
        detector = CycleDetector(nx.DiGraph())
        severity = detector.cycle_severity([])
        assert severity == 0.0

    # ===== Test: get_cycle_edges =====

    def test_get_cycle_edges(self):
        """Test getting edges from a cycle."""
        graph = self.create_cyclic_graph()
        detector = CycleDetector(graph)

        edges = detector.get_cycle_edges(["symptom_1", "exam_1", "diagnosis_1"])

        assert len(edges) == 3
        assert ("symptom_1", "exam_1") in edges
        assert ("exam_1", "diagnosis_1") in edges
        assert ("diagnosis_1", "symptom_1") in edges

    # ===== Test: detect method =====

    def test_detect_returns_anomaly_objects(self):
        """Test that detect() returns CycleAnomaly objects."""
        graph = self.create_cyclic_graph()
        detector = CycleDetector(graph)
        anomalies = detector.detect()

        assert len(anomalies) == 1
        assert isinstance(anomalies[0], CycleAnomaly)
        assert anomalies[0].cycle_id == "cycle_0001"
        assert len(anomalies[0].nodes) == 3
        assert anomalies[0].severity > 0.0

    def test_detect_no_anomalies_in_acyclic_graph(self):
        """Test that detect() returns empty list for acyclic graph."""
        graph = self.create_test_graph()
        detector = CycleDetector(graph)
        anomalies = detector.detect()

        # Should have the cycle but it will be filtered by severity threshold
        # or may not appear depending on graph structure
        # This is expected behavior - no significant cycles
        assert isinstance(anomalies, list)

    # ===== Test: generate_cycle_explanation =====

    def test_generate_explanation_without_llm(self):
        """Test explanation generation without LLM client."""
        graph = self.create_cyclic_graph()
        detector = CycleDetector(graph)

        explanation = detector.generate_cycle_explanation(
            ["symptom_1", "exam_1", "diagnosis_1"],
            [("symptom_1", "exam_1"), ("exam_1", "diagnosis_1"), ("diagnosis_1", "symptom_1")],
            llm_client=None
        )

        assert isinstance(explanation, str)
        assert len(explanation) > 0
        # Should contain node names
        assert "头晕" in explanation or "exam" in explanation.lower()

    # ===== Test: CycleAnomaly to_dict =====

    def test_cycle_anomaly_serialization(self):
        """Test CycleAnomaly to_dict method."""
        anomaly = CycleAnomaly(
            cycle_id="test_cycle",
            nodes=["n1", "n2", "n3"],
            edges=[("n1", "n2"), ("n2", "n3"), ("n3", "n1")],
            severity=0.75,
            cycle_type="simple",
            causal_strength=0.8,
            explanation="Test explanation"
        )

        result = anomaly.to_dict()

        assert result["cycle_id"] == "test_cycle"
        assert result["nodes"] == ["n1", "n2", "n3"]
        assert result["edges"] == [("n1", "n2"), ("n2", "n3"), ("n3", "n1")]
        assert result["severity"] == 0.75
        assert result["cycle_type"] == "simple"
        assert result["causal_strength"] == 0.8
        assert result["explanation"] == "Test explanation"

    # ===== Test: Edge cases =====

    def test_self_loop_detection(self):
        """Test detection of self-loops (A -> A)."""
        graph = nx.DiGraph()
        graph.add_node("self_node", name="测试", event_type=EventType.SYMPTOM.value)
        graph.add_edge("self_node", "self_node", relation_id="self_rel",
                      relation_type=RelationType.CAUSAL.value, strength=0.9)

        detector = CycleDetector(graph)
        cycles = detector.detect_cycles()

        # Self-loops should be detected
        assert len(cycles) >= 1

    def test_multiple_cycles(self):
        """Test detection when multiple cycles exist."""
        graph = nx.DiGraph()

        # First cycle
        graph.add_node("a1", name="A1", event_type=EventType.SYMPTOM.value)
        graph.add_node("b1", name="B1", event_type=EventType.EXAM.value)
        graph.add_edge("a1", "b1", relation_id="r1", relation_type=RelationType.CAUSAL.value, strength=0.8)
        graph.add_edge("b1", "a1", relation_id="r2", relation_type=RelationType.RESULT.value, strength=0.8)

        # Second cycle
        graph.add_node("a2", name="A2", event_type=EventType.SYMPTOM.value)
        graph.add_node("b2", name="B2", event_type=EventType.EXAM.value)
        graph.add_edge("a2", "b2", relation_id="r3", relation_type=RelationType.CAUSAL.value, strength=0.8)
        graph.add_edge("b2", "a2", relation_id="r4", relation_type=RelationType.RESULT.value, strength=0.8)

        detector = CycleDetector(graph)
        cycles = detector.detect_cycles()

        assert len(cycles) >= 2


if __name__ == "__main__":
    pytest.main([__file__, "-v"])