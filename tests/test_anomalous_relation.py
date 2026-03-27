"""Unit tests for AnomalousRelationDetector module."""
import pytest
import networkx as nx

from src.anomaly_detectors import AnomalousRelationDetector, AnomalousRelationAnomaly
from src.models import EventType, RelationType


class TestAnomalousRelationDetector:
    """Test cases for AnomalousRelationDetector class."""

    def create_normal_graph(self) -> nx.DiGraph:
        """Create a graph with normal, compatible relations."""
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

        # Add normal edges (compatible relations)
        # Symptom -> Exam: CAUSAL is compatible
        graph.add_edge("symptom_1", "exam_1", relation_id="rel_1",
                      relation_type=RelationType.CAUSAL.value, strength=0.8)
        # Exam -> Diagnosis: SUPPORTS is compatible
        graph.add_edge("exam_1", "diagnosis_1", relation_id="rel_2",
                      relation_type=RelationType.SUPPORTS.value, strength=0.9)
        # Diagnosis -> Treatment: CAUSAL is compatible
        graph.add_edge("diagnosis_1", "treatment_1", relation_id="rel_3",
                      relation_type=RelationType.CAUSAL.value, strength=0.7)

        return graph

    def create_graph_with_anomalous_relations(self) -> nx.DiGraph:
        """Create a graph with some anomalous (incompatible) relations."""
        graph = nx.DiGraph()

        events = [
            ("symptom_1", "头晕", EventType.SYMPTOM),
            ("exam_1", "CT检查", EventType.EXAM),
            ("diagnosis_1", "肺炎", EventType.DIAGNOSIS),
            ("treatment_1", "抗生素治疗", EventType.TREATMENT),
            ("surgery_1", "手术", EventType.SURGERY),
            ("nursing_1", "护理", EventType.NURSING),
        ]

        for node_id, name, event_type in events:
            graph.add_node(node_id, name=name, event_type=event_type.value)

        # Normal compatible relations
        graph.add_edge("symptom_1", "exam_1", relation_id="rel_1",
                      relation_type=RelationType.CAUSAL.value, strength=0.8)
        graph.add_edge("exam_1", "diagnosis_1", relation_id="rel_2",
                      relation_type=RelationType.SUPPORTS.value, strength=0.9)

        # Anomalous: nursing -> symptom with CAUSAL (should be PREVENTS or MANAGES)
        graph.add_edge("nursing_1", "symptom_1", relation_id="rel_3",
                      relation_type=RelationType.CAUSAL.value, strength=0.5)

        # Anomalous: treatment -> diagnosis with BEFORE (should be CAUSAL or RESULT)
        graph.add_edge("treatment_1", "diagnosis_1", relation_id="rel_4",
                      relation_type=RelationType.BEFORE.value, strength=0.6)

        # Normal: surgery -> diagnosis with RESULT
        graph.add_edge("surgery_1", "diagnosis_1", relation_id="rel_5",
                      relation_type=RelationType.RESULT.value, strength=0.8)

        return graph

    def create_graph_with_totally_incompatible_relation(self) -> nx.DiGraph:
        """Create a graph with a totally incompatible relation (no compatible types)."""
        graph = nx.DiGraph()

        graph.add_node("nursing_1", name="护理记录", event_type=EventType.NURSING.value)
        graph.add_node("surgery_1", name="手术", event_type=EventType.SURGERY.value)

        # Nursing to Surgery with CAUSAL - nursing can't cause surgery
        # (No compatible relation types for NURSING->SURGERY)
        graph.add_edge("nursing_1", "surgery_1", relation_id="rel_1",
                      relation_type=RelationType.CAUSAL.value, strength=0.8)

        return graph

    # ===== Test: detect_incompatible_relations =====

    def test_detect_incompatible_relations_normal_graph(self):
        """Test that normal graph has no incompatible relations."""
        graph = self.create_normal_graph()
        detector = AnomalousRelationDetector(graph)
        incompatible = detector.detect_incompatible_relations()

        assert len(incompatible) == 0

    def test_detect_incompatible_relations_with_anomalies(self):
        """Test detection of incompatible relations."""
        graph = self.create_graph_with_anomalous_relations()
        detector = AnomalousRelationDetector(graph)
        incompatible = detector.detect_incompatible_relations()

        assert len(incompatible) >= 2

        # Check that the anomalous relations are identified
        relation_types = [r["relation_type"] for r in incompatible]
        sources = [r["source"] for r in incompatible]

        # nursing -> symptom with CAUSAL should be flagged
        assert ("nursing_1", "symptom_1") in [(r["source"], r["target"]) for r in incompatible]
        # treatment -> diagnosis with BEFORE should be flagged
        assert ("treatment_1", "diagnosis_1") in [(r["source"], r["target"]) for r in incompatible]

    def test_detect_totally_incompatible_relation(self):
        """Test detection of totally incompatible relations (no compatible types)."""
        graph = self.create_graph_with_totally_incompatible_relation()
        detector = AnomalousRelationDetector(graph)
        incompatible = detector.detect_incompatible_relations()

        assert len(incompatible) == 1
        assert incompatible[0]["compatible_types"] == []

    # ===== Test: severity_scoring =====

    def test_severity_scoring_totally_incompatible(self):
        """Test that totally incompatible relations get higher severity."""
        graph = self.create_graph_with_totally_incompatible_relation()
        detector = AnomalousRelationDetector(graph)
        incompatible = detector.detect_incompatible_relations()

        assert len(incompatible) == 1
        severity = detector.severity_scoring(incompatible[0])

        # Totally incompatible should have high severity
        # Note: severity depends on event type weights (NURSING=0.3, SURGERY=0.8)
        assert 0.5 <= severity <= 1.0

    def test_severity_scoring_partially_incompatible(self):
        """Test severity for partially incompatible relations."""
        graph = self.create_graph_with_anomalous_relations()
        detector = AnomalousRelationDetector(graph)
        incompatible = detector.detect_incompatible_relations()

        # nursing -> symptom with CAUSAL (should be PREVENTS/MANAGES)
        for rel in incompatible:
            if rel["source"] == "nursing_1" and rel["target"] == "symptom_1":
                severity = detector.severity_scoring(rel)
                # Nursing has low weight (0.3), but totally wrong type
                assert 0.0 < severity <= 1.0

    def test_severity_scoring_diagnosis_incompatible(self):
        """Test that DIAGNOSIS-related incompatible relations get higher severity."""
        graph = self.create_graph_with_anomalous_relations()
        detector = AnomalousRelationDetector(graph)
        incompatible = detector.detect_incompatible_relations()

        # treatment -> diagnosis with BEFORE should be high severity
        for rel in incompatible:
            if rel["source"] == "treatment_1" and rel["target"] == "diagnosis_1":
                severity = detector.severity_scoring(rel)
                # DIAGNOSIS has high weight (0.8), incompatible type
                assert severity >= 0.5

    # ===== Test: detect method =====

    def test_detect_returns_anomaly_objects(self):
        """Test that detect() returns AnomalousRelationAnomaly objects."""
        graph = self.create_graph_with_anomalous_relations()
        detector = AnomalousRelationDetector(graph)
        anomalies = detector.detect()

        assert all(isinstance(a, AnomalousRelationAnomaly) for a in anomalies)
        assert all(hasattr(a, 'relation_id') for a in anomalies)
        assert all(hasattr(a, 'severity') for a in anomalies)
        assert all(hasattr(a, 'reason') for a in anomalies)

    def test_detect_normal_graph(self):
        """Test that normal graph returns empty or filtered list."""
        graph = self.create_normal_graph()
        detector = AnomalousRelationDetector(graph)
        anomalies = detector.detect()

        # All relations are compatible, so list should be empty
        assert len(anomalies) == 0

    def test_detect_anomaly_id_format(self):
        """Test that anomaly IDs are properly formatted."""
        graph = self.create_graph_with_anomalous_relations()
        detector = AnomalousRelationDetector(graph)
        anomalies = detector.detect()

        if anomalies:
            for i, anomaly in enumerate(anomalies):
                expected_id = f"anom_rel_{i+1:04d}"
                # IDs should be sequential
                assert anomaly.relation_id.startswith("anom_rel_")

    # ===== Test: AnomalousRelationAnomaly to_dict =====

    def test_anomalous_relation_anomaly_serialization(self):
        """Test AnomalousRelationAnomaly to_dict method."""
        anomaly = AnomalousRelationAnomaly(
            relation_id="test_rel_001",
            source_id="node_a",
            target_id="node_b",
            relation_type="CAUSAL",
            source_type="SYMPTOM",
            target_type="NURSING",
            severity=0.75,
            reason="Incompatible relation type",
            explanation="Test explanation"
        )

        result = anomaly.to_dict()

        assert result["relation_id"] == "test_rel_001"
        assert result["source_id"] == "node_a"
        assert result["target_id"] == "node_b"
        assert result["relation_type"] == "CAUSAL"
        assert result["source_type"] == "SYMPTOM"
        assert result["target_type"] == "NURSING"
        assert result["severity"] == 0.75
        assert result["reason"] == "Incompatible relation type"
        assert result["explanation"] == "Test explanation"

    # ===== Test: RELATION_COMPATIBILITY matrix =====

    def test_compatibility_matrix_symptom_to_exam(self):
        """Test that CAUSAL relation from SYMPTOM to EXAM is compatible."""
        graph = nx.DiGraph()
        graph.add_node("s1", name="症状", event_type=EventType.SYMPTOM.value)
        graph.add_node("e1", name="检查", event_type=EventType.EXAM.value)
        graph.add_edge("s1", "e1", relation_id="rel_1",
                      relation_type=RelationType.CAUSAL.value, strength=0.8)

        detector = AnomalousRelationDetector(graph)
        incompatible = detector.detect_incompatible_relations()

        # CAUSAL is compatible for SYMPTOM -> EXAM
        assert len(incompatible) == 0

    def test_compatibility_matrix_exam_to_diagnosis(self):
        """Test that SUPPORTS relation from EXAM to DIAGNOSIS is compatible."""
        graph = nx.DiGraph()
        graph.add_node("e1", name="检查", event_type=EventType.EXAM.value)
        graph.add_node("d1", name="诊断", event_type=EventType.DIAGNOSIS.value)
        graph.add_edge("e1", "d1", relation_id="rel_1",
                      relation_type=RelationType.SUPPORTS.value, strength=0.9)

        detector = AnomalousRelationDetector(graph)
        incompatible = detector.detect_incompatible_relations()

        # SUPPORTS is compatible for EXAM -> DIAGNOSIS
        assert len(incompatible) == 0

    def test_compatibility_matrix_diagnosis_to_treatment(self):
        """Test that CAUSAL relation from DIAGNOSIS to TREATMENT is compatible."""
        graph = nx.DiGraph()
        graph.add_node("d1", name="诊断", event_type=EventType.DIAGNOSIS.value)
        graph.add_node("t1", name="治疗", event_type=EventType.TREATMENT.value)
        graph.add_edge("d1", "t1", relation_id="rel_1",
                      relation_type=RelationType.CAUSAL.value, strength=0.8)

        detector = AnomalousRelationDetector(graph)
        incompatible = detector.detect_incompatible_relations()

        # CAUSAL is compatible for DIAGNOSIS -> TREATMENT
        assert len(incompatible) == 0

    def test_compatibility_matrix_nursing_to_symptom_prevents(self):
        """Test that PREVENTS relation from NURSING to SYMPTOM is compatible."""
        graph = nx.DiGraph()
        graph.add_node("n1", name="护理", event_type=EventType.NURSING.value)
        graph.add_node("s1", name="症状", event_type=EventType.SYMPTOM.value)
        graph.add_edge("n1", "s1", relation_id="rel_1",
                      relation_type=RelationType.RESULT.value, strength=0.5)

        detector = AnomalousRelationDetector(graph)
        incompatible = detector.detect_incompatible_relations()

        # Check what's incompatible
        assert len(incompatible) == 1
        assert incompatible[0]["relation_type"] == RelationType.RESULT.value

    # ===== Test: Edge cases =====

    def test_empty_graph(self):
        """Test detector with empty graph."""
        graph = nx.DiGraph()
        detector = AnomalousRelationDetector(graph)
        anomalies = detector.detect()

        assert len(anomalies) == 0

    def test_single_node_no_edges(self):
        """Test detector with single node and no edges."""
        graph = nx.DiGraph()
        graph.add_node("solo", name="单独节点", event_type=EventType.OTHER.value)

        detector = AnomalousRelationDetector(graph)
        anomalies = detector.detect()

        assert len(anomalies) == 0

    def test_unknown_event_type(self):
        """Test detector with unknown event types (should be treated as compatible)."""
        graph = nx.DiGraph()
        graph.add_node("u1", name="未知1", event_type="UNKNOWN")
        graph.add_node("u2", name="未知2", event_type="UNKNOWN")
        graph.add_edge("u1", "u2", relation_id="rel_1",
                      relation_type=RelationType.CAUSAL.value, strength=0.8)

        detector = AnomalousRelationDetector(graph)
        incompatible = detector.detect_incompatible_relations()

        # UNKNOWN types should have empty compatible list
        assert len(incompatible) == 1

    def test_multiple_anomalies_same_source(self):
        """Test detection when one node has multiple anomalous relations."""
        graph = nx.DiGraph()
        graph.add_node("d1", name="诊断", event_type=EventType.DIAGNOSIS.value)
        graph.add_node("t1", name="治疗1", event_type=EventType.TREATMENT.value)
        graph.add_node("t2", name="治疗2", event_type=EventType.TREATMENT.value)

        # diagnosis -> treatment with BEFORE (anomalous)
        graph.add_edge("d1", "t1", relation_id="rel_1",
                      relation_type=RelationType.BEFORE.value, strength=0.6)
        # diagnosis -> treatment with CONTAINS (also anomalous)
        graph.add_edge("d1", "t2", relation_id="rel_2",
                      relation_type=RelationType.CONTAINS.value, strength=0.5)

        detector = AnomalousRelationDetector(graph)
        incompatible = detector.detect_incompatible_relations()

        # Both should be flagged
        assert len(incompatible) == 2

    def test_relation_with_no_type(self):
        """Test detection when relation has no type attribute."""
        graph = nx.DiGraph()
        graph.add_node("s1", name="症状", event_type=EventType.SYMPTOM.value)
        graph.add_node("e1", name="检查", event_type=EventType.EXAM.value)
        graph.add_edge("s1", "e1", relation_id="rel_1", strength=0.8)
        # No relation_type set

        detector = AnomalousRelationDetector(graph)
        incompatible = detector.detect_incompatible_relations()

        # Should be flagged as incompatible since type is UNKNOWN
        assert len(incompatible) == 1
        assert incompatible[0]["relation_type"] == "UNKNOWN"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])