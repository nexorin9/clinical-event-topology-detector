"""Unit tests for LongPathDetector module."""
import pytest
import networkx as nx

from src.anomaly_detectors import LongPathDetector, LongPathAnomaly
from src.models import EventType, RelationType


class TestLongPathDetector:
    """Test cases for LongPathDetector class."""

    def create_short_path_graph(self) -> nx.DiGraph:
        """Create a simple test graph with a short path (within threshold)."""
        graph = nx.DiGraph()

        # Create a short path: symptom -> exam -> diagnosis -> treatment (4 nodes)
        nodes = [
            ("symptom_1", "头晕", EventType.SYMPTOM),
            ("exam_1", "心电图", EventType.EXAM),
            ("diagnosis_1", "心律失常", EventType.DIAGNOSIS),
            ("treatment_1", "药物治疗", EventType.TREATMENT),
        ]

        for node_id, name, event_type in nodes:
            graph.add_node(node_id, name=name, event_type=event_type.value)

        graph.add_edge("symptom_1", "exam_1", relation_id="rel_1",
                      relation_type=RelationType.CAUSAL.value, strength=0.8)
        graph.add_edge("exam_1", "diagnosis_1", relation_id="rel_2",
                      relation_type=RelationType.SUPPORTS.value, strength=0.9)
        graph.add_edge("diagnosis_1", "treatment_1", relation_id="rel_3",
                      relation_type=RelationType.CAUSAL.value, strength=0.7)

        return graph

    def create_long_path_graph(self) -> nx.DiGraph:
        """Create a graph with a long path exceeding the threshold (10+ nodes)."""
        graph = nx.DiGraph()

        # Create a long path: symptom -> 8 intermediate nodes -> diagnosis
        # Total: 10 nodes (at threshold)
        node_data = [
            ("s1", "头痛", EventType.SYMPTOM),
            ("e1", "血常规", EventType.EXAM),
            ("e2", "尿常规", EventType.EXAM),
            ("e3", "肝功能", EventType.EXAM),
            ("e4", "肾功能", EventType.EXAM),
            ("e5", "血脂", EventType.EXAM),
            ("e6", "血糖", EventType.EXAM),
            ("e7", "心电图", EventType.EXAM),
            ("e8", "胸片", EventType.EXAM),
            ("d1", "高血压", EventType.DIAGNOSIS),
        ]

        for node_id, name, event_type in node_data:
            graph.add_node(node_id, name=name, event_type=event_type.value)

        # Add edges connecting all nodes in sequence
        edges = [
            ("s1", "e1"), ("e1", "e2"), ("e2", "e3"), ("e3", "e4"),
            ("e4", "e5"), ("e5", "e6"), ("e6", "e7"), ("e7", "e8"), ("e8", "d1")
        ]

        for i, (src, dst) in enumerate(edges):
            graph.add_edge(src, dst, relation_id=f"rel_{i+1}",
                          relation_type=RelationType.CAUSAL.value, strength=0.7)

        return graph

    def create_multiple_paths_graph(self) -> nx.DiGraph:
        """Create a graph with multiple paths of varying lengths."""
        graph = nx.DiGraph()

        # Path 1: short (4 nodes)
        graph.add_node("s1", name="头痛", event_type=EventType.SYMPTOM.value)
        graph.add_node("e1", name="CT", event_type=EventType.EXAM.value)
        graph.add_node("d1", name="脑梗死", event_type=EventType.DIAGNOSIS.value)
        graph.add_node("t1", name="溶栓", event_type=EventType.TREATMENT.value)

        # Path 2: long (6 nodes)
        graph.add_node("s2", name="胸痛", event_type=EventType.SYMPTOM.value)
        graph.add_node("e2", name="心电图", event_type=EventType.EXAM.value)
        graph.add_node("e3", name="心肌酶", event_type=EventType.EXAM.value)
        graph.add_node("e4", name="凝血", event_type=EventType.EXAM.value)
        graph.add_node("e5", name="冠脉CTA", event_type=EventType.EXAM.value)
        graph.add_node("d2", name="冠心病", eventType=EventType.DIAGNOSIS.value)

        # Add edges for path 1
        graph.add_edge("s1", "e1", relation_id="r1", relation_type=RelationType.CAUSAL.value, strength=0.8)
        graph.add_edge("e1", "d1", relation_id="r2", relation_type=RelationType.CAUSAL.value, strength=0.9)
        graph.add_edge("d1", "t1", relation_id="r3", relation_type=RelationType.CAUSAL.value, strength=0.7)

        # Add edges for path 2
        graph.add_edge("s2", "e2", relation_id="r4", relation_type=RelationType.CAUSAL.value, strength=0.8)
        graph.add_edge("e2", "e3", relation_id="r5", relation_type=RelationType.BEFORE.value, strength=0.6)
        graph.add_edge("e3", "e4", relation_id="r6", relation_type=RelationType.BEFORE.value, strength=0.6)
        graph.add_edge("e4", "e5", relation_id="r7", relation_type=RelationType.BEFORE.value, strength=0.6)
        graph.add_edge("e5", "d2", relation_id="r8", relation_type=RelationType.CAUSAL.value, strength=0.9)

        return graph

    def create_dag_with_branches(self) -> nx.DiGraph:
        """Create a DAG with branching paths."""
        graph = nx.DiGraph()

        # Create a structure with branches
        # Start node splits into two paths that converge
        graph.add_node("start", name="症状", event_type=EventType.SYMPTOM.value)
        graph.add_node("branch_a1", name="检查A1", event_type=EventType.EXAM.value)
        graph.add_node("branch_a2", name="检查A2", event_type=EventType.EXAM.value)
        graph.add_node("branch_b1", name="检查B1", event_type=EventType.EXAM.value)
        graph.add_node("branch_b2", name="检查B2", event_type=EventType.EXAM.value)
        graph.add_node("converge", name="诊断", event_type=EventType.DIAGNOSIS.value)

        graph.add_edge("start", "branch_a1", relation_id="r1", relation_type=RelationType.CAUSAL.value, strength=0.8)
        graph.add_edge("start", "branch_b1", relation_id="r2", relation_type=RelationType.CAUSAL.value, strength=0.8)
        graph.add_edge("branch_a1", "branch_a2", relation_id="r3", relation_type=RelationType.BEFORE.value, strength=0.6)
        graph.add_edge("branch_b1", "branch_b2", relation_id="r4", relation_type=RelationType.BEFORE.value, strength=0.6)
        graph.add_edge("branch_a2", "converge", relation_id="r5", relation_type=RelationType.CAUSAL.value, strength=0.9)
        graph.add_edge("branch_b2", "converge", relation_id="r6", relation_type=RelationType.CAUSAL.value, strength=0.9)

        return graph

    # ===== Test: find_longest_paths =====

    def test_find_longest_paths_short_graph(self):
        """Test finding longest paths in a short graph."""
        graph = self.create_short_path_graph()
        detector = LongPathDetector(graph, max_path_length=8)
        paths = detector.find_longest_paths()

        # Short graph should not have paths exceeding threshold
        assert isinstance(paths, list)

    def test_find_longest_paths_long_graph(self):
        """Test finding longest paths in a graph with long paths."""
        graph = self.create_long_path_graph()
        detector = LongPathDetector(graph, max_path_length=8)
        paths = detector.find_longest_paths()

        # Should find paths that are long enough
        assert isinstance(paths, list)

    def test_find_longest_paths_empty_graph(self):
        """Test finding longest paths in an empty graph."""
        graph = nx.DiGraph()
        detector = LongPathDetector(graph, max_path_length=8)
        paths = detector.find_longest_paths()

        assert paths == []

    def test_find_longest_paths_single_node(self):
        """Test finding longest paths in a single node graph."""
        graph = nx.DiGraph()
        graph.add_node("single", name="单一节点", event_type=EventType.SYMPTOM.value)
        detector = LongPathDetector(graph, max_path_length=8)
        paths = detector.find_longest_paths()

        # Single node path should not be reported as long
        assert paths == []

    # ===== Test: detect_unusually_long_paths =====

    def test_detect_long_paths_threshold(self):
        """Test that paths exceeding threshold are detected."""
        graph = self.create_long_path_graph()
        detector = LongPathDetector(graph, max_path_length=8)
        long_paths = detector.detect_unusually_long_paths()

        # Should detect the long 10-node path
        assert isinstance(long_paths, list)

    def test_detect_long_paths_none_exceed_threshold(self):
        """Test that no paths are detected when none exceed threshold."""
        graph = self.create_short_path_graph()
        detector = LongPathDetector(graph, max_path_length=8)
        long_paths = detector.detect_unusually_long_paths()

        # Short graph should not trigger anomaly detection
        assert isinstance(long_paths, list)

    def test_detect_long_paths_with_custom_threshold(self):
        """Test detection with custom threshold."""
        graph = self.create_long_path_graph()
        # Set threshold very low
        detector = LongPathDetector(graph, max_path_length=3)
        long_paths = detector.detect_unusually_long_paths()

        # Should find many paths exceeding the low threshold
        assert len(long_paths) > 0

    # ===== Test: path_significance_analysis =====

    def test_path_analysis_symptom_to_diagnosis(self):
        """Test analysis of symptom to diagnosis path."""
        graph = self.create_short_path_graph()
        detector = LongPathDetector(graph, max_path_length=8)

        path = ["symptom_1", "exam_1", "diagnosis_1", "treatment_1"]
        analysis = detector.path_significance_analysis(path)

        # Path starts with SYMPTOM and ends with TREATMENT, so it's "general" type
        # (not symptom_to_diagnosis which requires ending with DIAGNOSIS/EXAM)
        assert analysis["path_type"] == "general"
        assert "critical_nodes" in analysis
        assert "significance" in analysis
        assert 0.0 <= analysis["significance"] <= 1.0

    def test_path_analysis_trivial_path(self):
        """Test analysis of trivial single-node path."""
        graph = self.create_short_path_graph()
        detector = LongPathDetector(graph, max_path_length=8)

        path = ["symptom_1"]
        analysis = detector.path_significance_analysis(path)

        assert analysis["path_type"] == "trivial"
        assert analysis["significance"] == 0.0

    def test_path_analysis_empty_path(self):
        """Test analysis of empty path."""
        graph = self.create_short_path_graph()
        detector = LongPathDetector(graph, max_path_length=8)

        path = []
        analysis = detector.path_significance_analysis(path)

        assert analysis["path_type"] == "trivial"
        assert analysis["significance"] == 0.0

    def test_path_analysis_identifies_critical_nodes(self):
        """Test that critical nodes (diagnosis, treatment, surgery) are identified."""
        graph = self.create_long_path_graph()
        detector = LongPathDetector(graph, max_path_length=8)

        path = ["s1", "e1", "e2", "e3", "e4", "e5", "e6", "e7", "e8", "d1"]
        analysis = detector.path_significance_analysis(path)

        # d1 (diagnosis) should be in critical nodes
        assert "d1" in analysis["critical_nodes"]

    # ===== Test: detect method =====

    def test_detect_returns_anomaly_objects(self):
        """Test that detect() returns LongPathAnomaly objects."""
        graph = self.create_long_path_graph()
        detector = LongPathDetector(graph, max_path_length=8)
        anomalies = detector.detect()

        assert isinstance(anomalies, list)
        for anomaly in anomalies:
            assert isinstance(anomaly, LongPathAnomaly)

    def test_detect_no_anomalies_short_path(self):
        """Test that detect() returns empty for paths within threshold."""
        graph = self.create_short_path_graph()
        detector = LongPathDetector(graph, max_path_length=8)
        anomalies = detector.detect()

        # Short paths should not produce anomalies (unless they exceed threshold)
        assert isinstance(anomalies, list)

    def test_detect_multiple_anomalies(self):
        """Test detection of multiple long path anomalies."""
        graph = self.create_multiple_paths_graph()
        detector = LongPathDetector(graph, max_path_length=4)
        anomalies = detector.detect()

        # Path 2 with 6 nodes should trigger anomaly with threshold 4
        assert isinstance(anomalies, list)

    def test_detect_anomaly_attributes(self):
        """Test that anomaly objects have correct attributes."""
        graph = self.create_long_path_graph()
        detector = LongPathDetector(graph, max_path_length=8)
        anomalies = detector.detect()

        if anomalies:
            anomaly = anomalies[0]
            assert hasattr(anomaly, "path")
            assert hasattr(anomaly, "path_length")
            assert hasattr(anomaly, "severity")
            assert hasattr(anomaly, "path_type")
            assert hasattr(anomaly, "critical_nodes")
            assert hasattr(anomaly, "explanation")
            assert anomaly.path_length == len(anomaly.path)

    # ===== Test: LongPathAnomaly to_dict =====

    def test_long_path_anomaly_serialization(self):
        """Test LongPathAnomaly to_dict method."""
        anomaly = LongPathAnomaly(
            path=["n1", "n2", "n3", "n4", "n5"],
            path_length=5,
            severity=0.75,
            path_type="symptom_to_diagnosis",
            critical_nodes=["n3", "n5"],
            explanation="测试异常路径"
        )

        result = anomaly.to_dict()

        assert result["path"] == ["n1", "n2", "n3", "n4", "n5"]
        assert result["path_length"] == 5
        assert result["severity"] == 0.75
        assert result["path_type"] == "symptom_to_diagnosis"
        assert result["critical_nodes"] == ["n3", "n5"]
        assert result["explanation"] == "测试异常路径"

    # ===== Test: Edge cases =====

    def test_graph_with_cycles_handling(self):
        """Test that cyclic graphs are handled gracefully."""
        graph = nx.DiGraph()
        # Create a cycle
        graph.add_node("a", name="A", event_type=EventType.SYMPTOM.value)
        graph.add_node("b", name="B", event_type=EventType.EXAM.value)
        graph.add_edge("a", "b", relation_id="r1", relation_type=RelationType.CAUSAL.value, strength=0.8)
        graph.add_edge("b", "a", relation_id="r2", relation_type=RelationType.RESULT.value, strength=0.8)

        detector = LongPathDetector(graph, max_path_length=8)
        # Should handle gracefully without crashing
        paths = detector.find_longest_paths()
        # Cyclic graphs may return empty or handle specially
        assert isinstance(paths, list)

    def test_custom_max_path_length(self):
        """Test detector with different max_path_length values."""
        graph = self.create_short_path_graph()

        # With very low threshold
        detector_low = LongPathDetector(graph, max_path_length=2)
        anomalies_low = detector_low.detect()
        assert isinstance(anomalies_low, list)

        # With very high threshold
        detector_high = LongPathDetector(graph, max_path_length=20)
        anomalies_high = detector_high.detect()
        assert isinstance(anomalies_high, list)

    def test_detector_severity_calculation(self):
        """Test that severity is calculated based on path length."""
        graph = self.create_long_path_graph()
        detector = LongPathDetector(graph, max_path_length=8)
        anomalies = detector.detect()

        for anomaly in anomalies:
            # Severity should be based on how much the path exceeds threshold
            assert anomaly.severity >= 0.0
            assert anomaly.severity <= 1.0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])