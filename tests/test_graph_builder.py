"""
拓扑图构建模块测试
"""
import pytest
import tempfile
import os

from src.graph_builder import TopologyBuilder
from src.models import ClinicalEvent, EventRelation, EventType, RelationType


class TestTopologyBuilder:
    """TopologyBuilder测试类"""

    def setup_method(self):
        """每个测试方法前创建新的TopologyBuilder"""
        self.builder = TopologyBuilder()

    def test_init(self):
        """测试初始化"""
        assert self.builder.graph is not None
        assert self.builder.node_count() == 0
        assert self.builder.edge_count() == 0

    def test_add_events_single(self):
        """测试添加单个事件"""
        event = ClinicalEvent(
            id="evt_001",
            event_type=EventType.SYMPTOM,
            name="发热",
            time="第1天",
            text_span="患者发热3天",
            confidence=0.9
        )
        self.builder.add_events([event])

        assert self.builder.node_count() == 1
        assert self.builder.has_node("evt_001")
        node = self.builder.get_node("evt_001")
        assert node["name"] == "发热"
        assert node["event_type"] == "SYMPTOM"

    def test_add_events_multiple(self):
        """测试添加多个事件"""
        events = [
            ClinicalEvent(id="evt_001", event_type=EventType.SYMPTOM, name="发热"),
            ClinicalEvent(id="evt_002", event_type=EventType.EXAM, name="血常规"),
            ClinicalEvent(id="evt_003", event_type=EventType.DIAGNOSIS, name="肺炎"),
        ]
        self.builder.add_events(events)

        assert self.builder.node_count() == 3
        assert self.builder.has_node("evt_001")
        assert self.builder.has_node("evt_002")
        assert self.builder.has_node("evt_003")

    def test_add_relations_single(self):
        """测试添加单条关系"""
        # 先添加节点
        events = [
            ClinicalEvent(id="evt_001", event_type=EventType.SYMPTOM, name="发热"),
            ClinicalEvent(id="evt_002", event_type=EventType.DIAGNOSIS, name="肺炎"),
        ]
        self.builder.add_events(events)

        # 添加关系
        relation = EventRelation(
            id="rel_001",
            source_id="evt_001",
            target_id="evt_002",
            relation_type=RelationType.CAUSAL,
            strength=0.8,
            evidence_text="发热导致肺炎"
        )
        self.builder.add_relations([relation])

        assert self.builder.edge_count() == 1
        assert self.builder.has_edge("evt_001", "evt_002")
        edge = self.builder.get_edge("evt_001", "evt_002")
        assert edge["relation_type"] == "CAUSAL"
        assert edge["strength"] == 0.8

    def test_add_relations_multiple(self):
        """测试添加多条关系"""
        events = [
            ClinicalEvent(id="evt_001", event_type=EventType.SYMPTOM, name="发热"),
            ClinicalEvent(id="evt_002", event_type=EventType.EXAM, name="血常规"),
            ClinicalEvent(id="evt_003", event_type=EventType.DIAGNOSIS, name="肺炎"),
        ]
        self.builder.add_events(events)

        relations = [
            EventRelation(id="rel_001", source_id="evt_001", target_id="evt_002", relation_type=RelationType.BEFORE),
            EventRelation(id="rel_002", source_id="evt_002", target_id="evt_003", relation_type=RelationType.CAUSAL),
        ]
        self.builder.add_relations(relations)

        assert self.builder.edge_count() == 2
        assert self.builder.has_edge("evt_001", "evt_002")
        assert self.builder.has_edge("evt_002", "evt_003")

    def test_to_dict(self):
        """测试字典序列化"""
        events = [
            ClinicalEvent(id="evt_001", event_type=EventType.SYMPTOM, name="发热", confidence=0.9),
            ClinicalEvent(id="evt_002", event_type=EventType.DIAGNOSIS, name="肺炎", confidence=0.85),
        ]
        self.builder.add_events(events)
        self.builder.add_relations([
            EventRelation(id="rel_001", source_id="evt_001", target_id="evt_002",
                          relation_type=RelationType.CAUSAL, strength=0.8)
        ])

        result = self.builder.to_dict()

        assert "nodes" in result
        assert "edges" in result
        assert "metadata" in result
        assert len(result["nodes"]) == 2
        assert len(result["edges"]) == 1
        assert result["metadata"]["node_count"] == 2
        assert result["metadata"]["edge_count"] == 1

    def test_to_json(self):
        """测试JSON导出"""
        events = [
            ClinicalEvent(id="evt_001", event_type=EventType.SYMPTOM, name="发热"),
            ClinicalEvent(id="evt_002", event_type=EventType.DIAGNOSIS, name="肺炎"),
        ]
        self.builder.add_events(events)

        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False, encoding="utf-8") as f:
            filepath = f.name

        try:
            self.builder.to_json(filepath)
            assert os.path.exists(filepath)

            import json
            with open(filepath, "r", encoding="utf-8") as f:
                data = json.load(f)
            assert len(data["nodes"]) == 2
        finally:
            if os.path.exists(filepath):
                os.unlink(filepath)

    def test_get_subgraph_by_type(self):
        """测试按事件类型提取子图"""
        events = [
            ClinicalEvent(id="evt_001", event_type=EventType.SYMPTOM, name="发热"),
            ClinicalEvent(id="evt_002", event_type=EventType.EXAM, name="血常规"),
            ClinicalEvent(id="evt_003", event_type=EventType.DIAGNOSIS, name="肺炎"),
            ClinicalEvent(id="evt_004", event_type=EventType.DIAGNOSIS, name="支气管炎"),
            ClinicalEvent(id="evt_005", event_type=EventType.TREATMENT, name="抗生素"),
        ]
        self.builder.add_events(events)

        self.builder.add_relations([
            EventRelation(id="rel_001", source_id="evt_001", target_id="evt_002", relation_type=RelationType.BEFORE),
            EventRelation(id="rel_002", source_id="evt_002", target_id="evt_003", relation_type=RelationType.CAUSAL),
            EventRelation(id="rel_003", source_id="evt_003", target_id="evt_004", relation_type=RelationType.SUPPORTS),
        ])

        # 提取诊断类型子图（两个DIAGNOSIS节点有一条边）
        diag_subgraph = self.builder.get_subgraph_by_type(EventType.DIAGNOSIS)
        assert diag_subgraph.number_of_nodes() == 2
        assert diag_subgraph.number_of_edges() == 1
        assert "evt_003" in diag_subgraph.nodes()
        assert "evt_004" in diag_subgraph.nodes()
        assert diag_subgraph.has_edge("evt_003", "evt_004")

        # 提取症状类型子图（无边，因为只有出边没有入边）
        symptom_subgraph = self.builder.get_subgraph_by_type(EventType.SYMPTOM)
        assert symptom_subgraph.number_of_nodes() == 1
        assert symptom_subgraph.number_of_edges() == 0

    def test_get_all_nodes(self):
        """测试获取所有节点ID"""
        events = [
            ClinicalEvent(id="evt_001", event_type=EventType.SYMPTOM, name="发热"),
            ClinicalEvent(id="evt_002", event_type=EventType.EXAM, name="血常规"),
        ]
        self.builder.add_events(events)

        nodes = self.builder.get_all_nodes()
        assert len(nodes) == 2
        assert "evt_001" in nodes
        assert "evt_002" in nodes

    def test_get_all_edges(self):
        """测试获取所有边"""
        events = [
            ClinicalEvent(id="evt_001", event_type=EventType.SYMPTOM, name="发热"),
            ClinicalEvent(id="evt_002", event_type=EventType.DIAGNOSIS, name="肺炎"),
        ]
        self.builder.add_events(events)
        self.builder.add_relations([
            EventRelation(id="rel_001", source_id="evt_001", target_id="evt_002", relation_type=RelationType.CAUSAL)
        ])

        edges = self.builder.get_all_edges()
        assert len(edges) == 1
        assert ("evt_001", "evt_002") in edges

    def test_has_node_false(self):
        """测试不存在的节点"""
        assert not self.builder.has_node("nonexistent")

    def test_has_edge_false(self):
        """测试不存在的边"""
        assert not self.builder.has_edge("nonexistent", "also_nonexistent")
