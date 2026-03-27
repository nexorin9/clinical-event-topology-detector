"""
拓扑图构建模块
使用NetworkX构建临床事件有向拓扑图
"""
import json
from typing import Optional
import networkx as nx

from .models import ClinicalEvent, EventRelation, EventType, RelationType


class TopologyBuilder:
    """临床事件拓扑图构建器"""

    def __init__(self):
        """初始化NetworkX有向图"""
        self.graph = nx.DiGraph()

    def add_events(self, events: list[ClinicalEvent]) -> None:
        """
        添加事件节点到图中

        Args:
            events: ClinicalEvent列表
        """
        for event in events:
            self.graph.add_node(
                event.id,
                event_type=event.event_type.value,
                name=event.name,
                time=event.time,
                text_span=event.text_span,
                confidence=event.confidence
            )

    def add_relations(self, relations: list[EventRelation]) -> None:
        """
        添加事件关系到图中

        Args:
            relations: EventRelation列表
        """
        for rel in relations:
            self.graph.add_edge(
                rel.source_id,
                rel.target_id,
                relation_id=rel.id,
                relation_type=rel.relation_type.value,
                strength=rel.strength,
                evidence_text=rel.evidence_text
            )

    def to_dict(self) -> dict:
        """
        将图序列化为字典

        Returns:
            包含nodes和edges的字典
        """
        nodes = []
        for node_id in self.graph.nodes():
            node_data = self.graph.nodes[node_id]
            nodes.append({
                "id": node_id,
                "event_type": node_data.get("event_type"),
                "name": node_data.get("name"),
                "time": node_data.get("time"),
                "text_span": node_data.get("text_span"),
                "confidence": node_data.get("confidence")
            })

        edges = []
        for source, target, edge_data in self.graph.edges(data=True):
            edges.append({
                "source_id": source,
                "target_id": target,
                "relation_id": edge_data.get("relation_id"),
                "relation_type": edge_data.get("relation_type"),
                "strength": edge_data.get("strength"),
                "evidence_text": edge_data.get("evidence_text")
            })

        return {
            "nodes": nodes,
            "edges": edges,
            "metadata": {
                "node_count": len(nodes),
                "edge_count": len(edges)
            }
        }

    def to_json(self, filepath: str) -> None:
        """
        导出图为JSON文件

        Args:
            filepath: 输出文件路径
        """
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, ensure_ascii=False, indent=2)

    def get_subgraph_by_type(self, event_type: EventType) -> nx.DiGraph:
        """
        按事件类型提取子图

        Args:
            event_type: 要提取的事件类型

        Returns:
            仅包含指定事件类型的子图
        """
        subgraph = nx.DiGraph()
        type_value = event_type.value

        # 筛选指定类型的节点
        filtered_nodes = [
            n for n, attrs in self.graph.nodes(data=True)
            if attrs.get("event_type") == type_value
        ]

        # 添加节点
        for node_id in filtered_nodes:
            subgraph.add_node(node_id, **self.graph.nodes[node_id])

        # 添加这些节点之间的边
        for source, target in self.graph.edges():
            if source in filtered_nodes and target in filtered_nodes:
                subgraph.add_edge(source, target, **self.graph.edges[source, target])

        return subgraph

    def get_node(self, node_id: str) -> Optional[dict]:
        """获取节点属性"""
        if node_id in self.graph:
            return dict(self.graph.nodes[node_id])
        return None

    def get_edge(self, source: str, target: str) -> Optional[dict]:
        """获取边属性"""
        if self.graph.has_edge(source, target):
            return dict(self.graph.edges[source, target])
        return None

    def has_node(self, node_id: str) -> bool:
        """检查节点是否存在"""
        return self.graph.has_node(node_id)

    def has_edge(self, source: str, target: str) -> bool:
        """检查边是否存在"""
        return self.graph.has_edge(source, target)

    def node_count(self) -> int:
        """返回节点数量"""
        return self.graph.number_of_nodes()

    def edge_count(self) -> int:
        """返回边数量"""
        return self.graph.number_of_edges()

    def get_all_nodes(self) -> list[str]:
        """返回所有节点ID"""
        return list(self.graph.nodes())

    def get_all_edges(self) -> list[tuple[str, str]]:
        """返回所有边（源，目标）元组"""
        return list(self.graph.edges())
