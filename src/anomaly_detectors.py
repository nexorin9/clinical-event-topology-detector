"""Anomaly Detection Modules for Clinical Event Topology.

Detects structural anomalies in clinical event topology graphs:
- Cycle detection (circular dependencies)
- Isolated node detection (orphan events)
- Long path detection (excessively long event sequences)
- Anomalous relation detection (incompatible relationship types)
"""
import json
import logging
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Any

import networkx as nx

from .config import setup_logger, MIN_ANOMALY_CONFIDENCE
from .models import ClinicalEvent, EventRelation, EventType, RelationType

logger = setup_logger(__name__)


# ============================================================================
# Anomaly Report Data Classes
# ============================================================================

@dataclass
class CycleAnomaly:
    """Represents a cycle anomaly in the topology graph."""
    cycle_id: str
    nodes: List[str]                    # Node IDs in the cycle
    edges: List[tuple[str, str]]        # (source, target) tuples
    severity: float                     # 0-1 severity score
    cycle_type: str                     # "simple", "complex"
    causal_strength: float               # Average causal strength in cycle
    explanation: Optional[str] = None   # LLM-generated explanation

    def to_dict(self) -> Dict:
        return {
            "cycle_id": self.cycle_id,
            "nodes": self.nodes,
            "edges": [(s, t) for s, t in self.edges],
            "severity": self.severity,
            "cycle_type": self.cycle_type,
            "causal_strength": self.causal_strength,
            "explanation": self.explanation
        }


@dataclass
class IsolatedNodeAnomaly:
    """Represents an isolated or orphan node anomaly."""
    node_id: str
    event_type: str
    event_name: str
    severity: float
    isolation_type: str                 # "isolated", "orphan_in", "orphan_out"
    degree_in: int                      # Number of incoming edges
    degree_out: int                     # Number of outgoing edges
    explanation: Optional[str] = None

    def to_dict(self) -> Dict:
        return {
            "node_id": self.node_id,
            "event_type": self.event_type,
            "event_name": self.event_name,
            "severity": self.severity,
            "isolation_type": self.isolation_type,
            "degree_in": self.degree_in,
            "degree_out": self.degree_out,
            "explanation": self.explanation
        }


@dataclass
class LongPathAnomaly:
    """Represents a path length anomaly."""
    path: List[str]                     # Node IDs in the path
    path_length: int
    severity: float
    path_type: str                      # "symptom_to_diagnosis", "diagnosis_to_treatment", etc.
    critical_nodes: List[str]           # Key nodes in the path
    explanation: Optional[str] = None

    def to_dict(self) -> Dict:
        return {
            "path": self.path,
            "path_length": self.path_length,
            "severity": self.severity,
            "path_type": self.path_type,
            "critical_nodes": self.critical_nodes,
            "explanation": self.explanation
        }


@dataclass
class AnomalousRelationAnomaly:
    """Represents an anomalous relation between events."""
    relation_id: str
    source_id: str
    target_id: str
    relation_type: str
    source_type: str
    target_type: str
    severity: float
    reason: str                         # Why it's considered anomalous
    explanation: Optional[str] = None

    def to_dict(self) -> Dict:
        return {
            "relation_id": self.relation_id,
            "source_id": self.source_id,
            "target_id": self.target_id,
            "relation_type": self.relation_type,
            "source_type": self.source_type,
            "target_type": self.target_type,
            "severity": self.severity,
            "reason": self.reason,
            "explanation": self.explanation
        }


@dataclass
class AnomalyReport:
    """Complete anomaly detection report."""
    cycle_anomalies: List[CycleAnomaly] = field(default_factory=list)
    isolated_node_anomalies: List[IsolatedNodeAnomaly] = field(default_factory=list)
    long_path_anomalies: List[LongPathAnomaly] = field(default_factory=list)
    anomalous_relation_anomalies: List[AnomalousRelationAnomaly] = field(default_factory=list)

    def to_dict(self) -> Dict:
        return {
            "cycle_anomalies": [a.to_dict() for a in self.cycle_anomalies],
            "isolated_node_anomalies": [a.to_dict() for a in self.isolated_node_anomalies],
            "long_path_anomalies": [a.to_dict() for a in self.long_path_anomalies],
            "anomalous_relation_anomalies": [a.to_dict() for a in self.anomalous_relation_anomalies]
        }

    def total_anomalies(self) -> int:
        return (len(self.cycle_anomalies) +
                len(self.isolated_node_anomalies) +
                len(self.long_path_anomalies) +
                len(self.anomalous_relation_anomalies))

    def overall_severity(self) -> float:
        all_severities = []
        for anomaly_list in [
            self.cycle_anomalies,
            self.isolated_node_anomalies,
            self.long_path_anomalies,
            self.anomalous_relation_anomalies
        ]:
            all_severities.extend([a.severity for a in anomaly_list])
        return sum(all_severities) / len(all_severities) if all_severities else 0.0


# ============================================================================
# Cycle Detector
# ============================================================================

class CycleDetector:
    """Detector for circular dependencies in clinical event topology.

    A directed cycle in the topology graph represents a logical contradiction
    where event A leads to B leads to C leads back to A, which is clinically
    impossible (e.g., a treatment cannot be both cause and effect of a symptom).

    Uses NetworkX simple_cycles() algorithm for detection.
    """

    def __init__(self, graph: nx.DiGraph):
        """Initialize CycleDetector.

        Args:
            graph: NetworkX directed graph to analyze
        """
        self.graph = graph
        self.logger = logger

    def detect_cycles(self) -> List[List[str]]:
        """Detect all simple cycles in the topology graph.

        Returns:
            List of cycles, where each cycle is a list of node IDs
        """
        try:
            cycles = list(nx.simple_cycles(self.graph))
            self.logger.info(f"Detected {len(cycles)} cycles in graph")
            return cycles
        except Exception as e:
            self.logger.error(f"Failed to detect cycles: {e}")
            return []

    def cycle_severity(self, cycle_nodes: List[str]) -> float:
        """Calculate severity score for a cycle.

        Severity is based on:
        - Number of nodes in cycle (more nodes = harder to be valid)
        - Presence of CAUSAL relations (causal cycles are more severe)

        Args:
            cycle_nodes: List of node IDs in the cycle

        Returns:
            Severity score (0-1)
        """
        if not cycle_nodes:
            return 0.0

        # Base severity from cycle length
        # Short cycles (2-3 nodes) are more likely to be errors
        node_count = len(cycle_nodes)
        if node_count <= 3:
            length_score = 0.8
        elif node_count <= 5:
            length_score = 0.6
        else:
            length_score = 0.4

        # Calculate average causal strength in the cycle
        causal_strengths = []
        for i, node_id in enumerate(cycle_nodes):
            next_node = cycle_nodes[(i + 1) % node_count]
            if self.graph.has_edge(node_id, next_node):
                edge_data = self.graph.edges[node_id, next_node]
                if edge_data.get("relation_type") == RelationType.CAUSAL.value:
                    causal_strengths.append(edge_data.get("strength", 0.5))

        # Cycles with causal relations are more severe
        if causal_strengths:
            avg_causal = sum(causal_strengths) / len(causal_strengths)
            causal_score = avg_causal
        else:
            causal_score = 0.3  # Default low severity if no causal relations

        # Combined severity
        severity = (length_score * 0.4) + (causal_score * 0.6)
        return min(1.0, max(0.0, severity))

    def get_cycle_edges(self, cycle_nodes: List[str]) -> List[tuple]:
        """Get edges that form the cycle.

        Args:
            cycle_nodes: List of node IDs in the cycle

        Returns:
            List of (source, target) tuples
        """
        edges = []
        for i, node_id in enumerate(cycle_nodes):
            next_node = cycle_nodes[(i + 1) % len(cycle_nodes)]
            if self.graph.has_edge(node_id, next_node):
                edges.append((node_id, next_node))
        return edges

    def _generate_cycle_explanation_prompt(
        self,
        cycle_nodes: List[str],
        cycle_edges: List[tuple],
    ) -> str:
        """Generate prompt for LLM to explain the cycle anomaly.

        Args:
            cycle_nodes: Node IDs in the cycle
            cycle_edges: Edge tuples in the cycle

        Returns:
            Prompt string
        """
        # Build node and edge details
        node_details = []
        for node_id in cycle_nodes:
            attrs = self.graph.nodes[node_id]
            node_details.append(
                f"- {node_id}: {attrs.get('name', 'Unknown')} "
                f"({attrs.get('event_type', 'UNKNOWN')})"
            )

        edge_details = []
        for source, target in cycle_edges:
            attrs = self.graph.edges[source, target]
            edge_details.append(
                f"- {source} --[{attrs.get('relation_type', 'UNKNOWN')}]--> {target} "
                f"(强度:{attrs.get('strength', 0.5)})"
            )

        prompt = f"""你是一个临床事件逻辑分析专家。请分析以下临床事件拓扑图中检测到的环状异常。

## 环状异常的临床意义
在临床事件拓扑图中，有向环表示逻辑矛盾。例如：症状A导致检查B，检查B导致诊断C，诊断C又导致症状A，这是不可能的疾病发展过程。

## 环中的事件节点
{chr(10).join(node_details)}

## 环中的关系边
{chr(10).join(edge_details)}

## 分析要求
请从以下角度分析这个环状异常：
1. 这个环在临床逻辑上是否可能成立？例如某些"双向因果"关系是否可能？
2. 环中哪些节点或关系最可能是错误？
3. 如果是错误，可能的原因是什么？（如：数据提取错误、关系标注错误、时间顺序错误）
4. 请用简洁的中文描述这个异常的临床意义。

请用JSON格式输出分析结果：
{{
  "clinical_validity": "possible" | "unlikely" | "impossible",
  "likely_error_nodes": ["node_id1", "node_id2"],
  "likely_error_reasons": ["reason1", "reason2"],
  "narrative_explanation": "简洁的中文叙述性解释"
}}"""
        return prompt

    def generate_cycle_explanation(
        self,
        cycle_nodes: List[str],
        cycle_edges: List[tuple],
        llm_client=None,
    ) -> str:
        """Generate narrative explanation for a cycle anomaly.

        Args:
            cycle_nodes: Node IDs in the cycle
            cycle_edges: Edge tuples in the cycle
            llm_client: Optional LLM client for generation

        Returns:
            Narrative explanation string
        """
        if llm_client is None:
            # Return default explanation without LLM
            node_names = [
                self.graph.nodes[n].get('name', n)
                for n in cycle_nodes
            ]
            return f"检测到包含节点 {' -> '.join(node_names)} 的环状结构，这在临床事件发展中存在逻辑矛盾。"

        try:
            prompt = self._generate_cycle_explanation_prompt(cycle_nodes, cycle_edges)
            response = llm_client.complete(prompt)

            # Try to parse as JSON
            response = response.strip()
            if response.startswith("```"):
                lines = response.split("\n")
                lines = [l for l in lines if not l.startswith("```") and not l.startswith("json")]
                response = "\n".join(lines).strip()

            result = json.loads(response)
            return result.get("narrative_explanation",
                            f"检测到包含 {len(cycle_nodes)} 个节点的环状结构异常")
        except Exception as e:
            self.logger.warning(f"Failed to generate LLM explanation: {e}")
            node_names = [
                self.graph.nodes[n].get('name', n)
                for n in cycle_nodes
            ]
            return f"检测到包含节点 {' -> '.join(node_names)} 的环状结构异常"

    def detect(self, llm_client=None) -> List[CycleAnomaly]:
        """Detect all cycle anomalies in the graph.

        Args:
            llm_client: Optional LLM client for generating explanations

        Returns:
            List of CycleAnomaly objects
        """
        self.logger.info("Starting cycle detection")
        cycles = self.detect_cycles()

        anomalies = []
        for i, cycle_nodes in enumerate(cycles):
            cycle_id = f"cycle_{i+1:04d}"
            cycle_edges = self.get_cycle_edges(cycle_nodes)
            severity = self.cycle_severity(cycle_nodes)

            # Determine cycle type
            cycle_type = "simple" if len(cycle_nodes) <= 3 else "complex"

            # Calculate average causal strength
            causal_strengths = []
            for source, target in cycle_edges:
                edge_data = self.graph.edges[source, target]
                if edge_data.get("relation_type") == RelationType.CAUSAL.value:
                    causal_strengths.append(edge_data.get("strength", 0.5))
            avg_causal = sum(causal_strengths) / len(causal_strengths) if causal_strengths else 0.0

            # Generate explanation
            explanation = self.generate_cycle_explanation(cycle_nodes, cycle_edges, llm_client)

            anomaly = CycleAnomaly(
                cycle_id=cycle_id,
                nodes=cycle_nodes,
                edges=cycle_edges,
                severity=severity,
                cycle_type=cycle_type,
                causal_strength=avg_causal,
                explanation=explanation
            )
            anomalies.append(anomaly)

        # Filter by minimum confidence threshold
        anomalies = [a for a in anomalies if a.severity >= MIN_ANOMALY_CONFIDENCE]

        self.logger.info(f"Found {len(anomalies)} cycle anomalies above threshold")
        return anomalies


# ============================================================================
# Isolated Node Detector (Task 11)
# ============================================================================

class IsolatedNodeDetector:
    """Detector for isolated or orphan nodes in the topology graph.

    Isolated nodes are events that have no connections to other events.
    This may indicate:
    - Missing documentation
    - Standalone observations
    - Data extraction issues
    """

    def __init__(self, graph: nx.DiGraph):
        """Initialize IsolatedNodeDetector.

        Args:
            graph: NetworkX directed graph to analyze
        """
        self.graph = graph
        self.logger = logger

    def detect_isolated_nodes(self) -> List[str]:
        """Detect completely isolated nodes (no incoming or outgoing edges).

        Returns:
            List of isolated node IDs
        """
        isolated = []
        for node in self.graph.nodes():
            if (self.graph.in_degree(node) == 0 and
                self.graph.out_degree(node) == 0):
                isolated.append(node)
        self.logger.info(f"Found {len(isolated)} isolated nodes")
        return isolated

    def analyze_orphan_events(self) -> Dict[str, Dict]:
        """Analyze events that have only incoming OR only outgoing edges.

        These are "orphan" events that may indicate incomplete documentation.

        Returns:
            Dict mapping node_id to {degree_in, degree_out, orphan_type}
        """
        orphan_analysis = {}
        for node in self.graph.nodes():
            in_deg = self.graph.in_degree(node)
            out_deg = self.graph.out_degree(node)

            if (in_deg == 0 and out_deg > 0):
                orphan_type = "source"  # Has outgoing but no incoming
            elif (in_deg > 0 and out_deg == 0):
                orphan_type = "sink"    # Has incoming but no outgoing
            else:
                orphan_type = None

            if orphan_type:
                orphan_analysis[node] = {
                    "in_degree": in_deg,
                    "out_degree": out_deg,
                    "orphan_type": orphan_type
                }

        self.logger.info(f"Found {len(orphan_analysis)} orphan events")
        return orphan_analysis

    def severity_scoring(self, node_id: str, orphan_info: Dict = None) -> float:
        """Calculate severity score for an isolated/orphan node.

        Args:
            node_id: Node ID to score
            orphan_info: Optional orphan analysis info

        Returns:
            Severity score (0-1)
        """
        attrs = self.graph.nodes[node_id]
        event_type = attrs.get("event_type", "OTHER")

        # Event type weights (clinical importance)
        type_weights = {
            "DIAGNOSIS": 0.8,
            "TREATMENT": 0.8,
            "SURGERY": 0.8,
            "SYMPTOM": 0.6,
            "EXAM": 0.5,
            "NURSING": 0.4,
            "OTHER": 0.3,
        }
        type_weight = type_weights.get(event_type, 0.3)

        # Isolation degree (completely isolated vs orphan)
        if orphan_info:
            total_degree = orphan_info["in_degree"] + orphan_info["out_degree"]
            isolation_factor = 1.0 / (1.0 + total_degree)
        else:
            isolation_factor = 1.0  # Completely isolated

        # Calculate severity
        severity = type_weight * (0.5 + 0.5 * isolation_factor)
        return min(1.0, max(0.0, severity))

    def detect(self) -> List[IsolatedNodeAnomaly]:
        """Detect all isolated and orphan node anomalies.

        Returns:
            List of IsolatedNodeAnomaly objects
        """
        self.logger.info("Starting isolated node detection")

        anomalies = []
        anomaly_id = 0

        # Detect completely isolated nodes
        for node_id in self.detect_isolated_nodes():
            attrs = self.graph.nodes[node_id]
            orphan_info = {"in_degree": 0, "out_degree": 0, "orphan_type": "isolated"}
            severity = self.severity_scoring(node_id, orphan_info)

            anomaly = IsolatedNodeAnomaly(
                node_id=node_id,
                event_type=attrs.get("event_type", "UNKNOWN"),
                event_name=attrs.get("name", "Unknown"),
                severity=severity,
                isolation_type="isolated",
                degree_in=0,
                degree_out=0,
                explanation=f"节点 '{attrs.get('name', node_id)}' 与图中其他节点无任何连接"
            )
            anomalies.append(anomaly)
            anomaly_id += 1

        # Detect orphan events
        for node_id, orphan_info in self.analyze_orphan_events().items():
            attrs = self.graph.nodes[node_id]
            severity = self.severity_scoring(node_id, orphan_info)

            if orphan_info["orphan_type"] == "source":
                isolation_type = "orphan_out"
                explanation = f"节点 '{attrs.get('name', node_id)}' 作为起始事件，但无上游事件衔接"
            else:
                isolation_type = "orphan_in"
                explanation = f"节点 '{attrs.get('name', node_id)}' 作为终结事件，但无下游事件衔接"

            anomaly = IsolatedNodeAnomaly(
                node_id=node_id,
                event_type=attrs.get("event_type", "UNKNOWN"),
                event_name=attrs.get("name", "Unknown"),
                severity=severity,
                isolation_type=isolation_type,
                degree_in=orphan_info["in_degree"],
                degree_out=orphan_info["out_degree"],
                explanation=explanation
            )
            anomalies.append(anomaly)
            anomaly_id += 1

        # Filter by minimum threshold
        anomalies = [a for a in anomalies if a.severity >= MIN_ANOMALY_CONFIDENCE]

        self.logger.info(f"Found {len(anomalies)} isolated node anomalies above threshold")
        return anomalies


# ============================================================================
# Long Path Detector (Task 12)
# ============================================================================

class LongPathDetector:
    """Detector for unusually long paths in the topology graph.

    Long paths from symptom to diagnosis or diagnosis to treatment may
    indicate missing steps or fragmented documentation.
    """

    def __init__(self, graph: nx.DiGraph, max_path_length: int = 8):
        """Initialize LongPathDetector.

        Args:
            graph: NetworkX directed graph to analyze
            max_path_length: Maximum acceptable path length (default 8)
        """
        self.graph = graph
        self.max_path_length = max_path_length
        self.logger = logger

    def find_longest_paths(self) -> List[List[str]]:
        """Find the longest paths in the DAG.

        Returns:
            List of longest paths (each path is a list of node IDs)
        """
        if not nx.is_directed_acyclic_graph(self.graph):
            # If graph has cycles, we can't use longest_path directly
            # Fall back to cycle handling
            self.logger.warning("Graph is not a DAG, longest path may be infinite")
            return []

        try:
            # NetworkX dag_longest_path returns a single longest path
            # We need to find multiple long paths
            longest = nx.dag_longest_path(self.graph)
            all_paths = []

            if len(longest) >= self.max_path_length:
                all_paths.append(longest)

            # Also find other long paths by looking at node pairs
            for node in self.graph.nodes():
                try:
                    # Find longest path from each node
                    lengths = nx.single_source_shortest_path_length(self.graph, node)
                    for target, length in lengths.items():
                        if length >= self.max_path_length:
                            path = nx.shortest_path(self.graph, node, target)
                            if path not in all_paths:
                                all_paths.append(path)
                except nx.NetworkXError:
                    continue

            return all_paths
        except Exception as e:
            self.logger.error(f"Failed to find longest paths: {e}")
            return []

    def detect_unusually_long_paths(self) -> List[List[str]]:
        """Detect paths that exceed the maximum length threshold.

        Returns:
            List of abnormally long paths
        """
        all_paths = self.find_longest_paths()
        long_paths = [p for p in all_paths if len(p) > self.max_path_length]
        self.logger.info(f"Found {len(long_paths)} paths exceeding length {self.max_path_length}")
        return long_paths

    def path_significance_analysis(self, path: List[str]) -> Dict[str, Any]:
        """Analyze the clinical significance of a path.

        Args:
            path: List of node IDs in the path

        Returns:
            Dict with path analysis results
        """
        if len(path) < 2:
            return {"path_type": "trivial", "critical_nodes": [], "significance": 0.0}

        # Identify path type based on start/end node types
        start_attrs = self.graph.nodes[path[0]]
        end_attrs = self.graph.nodes[path[-1]]

        start_type = start_attrs.get("event_type", "OTHER")
        end_type = end_attrs.get("event_type", "OTHER")

        # Determine path type
        if start_type == "SYMPTOM" and end_type in ["DIAGNOSIS", "EXAM"]:
            path_type = "symptom_to_diagnosis"
        elif start_type == "DIAGNOSIS" and end_type == "TREATMENT":
            path_type = "diagnosis_to_treatment"
        elif start_type == "EXAM" and end_type == "DIAGNOSIS":
            path_type = "exam_to_diagnosis"
        elif start_type == "TREATMENT" and end_type == "SYMPTOM":
            path_type = "treatment_to_outcome"
        else:
            path_type = "general"

        # Identify critical nodes (high clinical importance)
        critical_nodes = []
        for node_id in path:
            attrs = self.graph.nodes[node_id]
            if attrs.get("event_type") in ["DIAGNOSIS", "TREATMENT", "SURGERY"]:
                critical_nodes.append(node_id)

        # Calculate significance based on path length and critical nodes
        length_factor = min(1.0, len(path) / (self.max_path_length * 1.5))
        critical_factor = len(critical_nodes) / len(path) if path else 0
        significance = (length_factor * 0.6) + (critical_factor * 0.4)

        return {
            "path_type": path_type,
            "critical_nodes": critical_nodes,
            "significance": min(1.0, significance),
            "start_type": start_type,
            "end_type": end_type
        }

    def detect(self) -> List[LongPathAnomaly]:
        """Detect all long path anomalies.

        Returns:
            List of LongPathAnomaly objects
        """
        self.logger.info("Starting long path detection")
        long_paths = self.detect_unusually_long_paths()

        anomalies = []
        for i, path in enumerate(long_paths):
            analysis = self.path_significance_analysis(path)

            # Calculate severity based on path length and significance
            length_score = (len(path) - self.max_path_length) / self.max_path_length
            severity = min(1.0, (length_score * 0.5) + (analysis["significance"] * 0.5))

            anomaly = LongPathAnomaly(
                path=path,
                path_length=len(path),
                severity=severity,
                path_type=analysis["path_type"],
                critical_nodes=analysis["critical_nodes"],
                explanation=f"从 '{self.graph.nodes[path[0]].get('name', path[0])}' "
                          f"到 '{self.graph.nodes[path[-1]].get('name', path[-1])}' "
                          f"的路径包含 {len(path)} 个节点，超过阈值 {self.max_path_length}"
            )
            anomalies.append(anomaly)

        # Filter by minimum threshold
        anomalies = [a for a in anomalies if a.severity >= MIN_ANOMALY_CONFIDENCE]

        self.logger.info(f"Found {len(anomalies)} long path anomalies above threshold")
        return anomalies


# ============================================================================
# Anomalous Relation Detector (Task 13)
# ============================================================================

class AnomalousRelationDetector:
    """Detector for anomalous relations between events.

    Detects relationship types that don't match clinical expectations,
    such as impossible temporal sequences or contradictory causal links.
    """

    # Relation compatibility matrix: which relation types are valid between event types
    RELATION_COMPATIBILITY = {
        # Format: (source_type, target_type): [compatible_relation_types]
        ("SYMPTOM", "SYMPTOM"): ["BEFORE", "AFTER", "CAUSAL", "RESULT"],
        ("SYMPTOM", "EXAM"): ["CAUSAL", "LEADS_TO"],  # Symptom leads to exam
        ("SYMPTOM", "DIAGNOSIS"): ["CAUSAL", "RESULT"],  # Symptom leads to diagnosis
        ("EXAM", "DIAGNOSIS"): ["SUPPORTS", "CAUSAL"],
        ("EXAM", "EXAM"): ["BEFORE", "AFTER"],
        ("DIAGNOSIS", "TREATMENT"): ["CAUSAL", "RESULT"],
        ("DIAGNOSIS", "DIAGNOSIS"): ["BEFORE", "AFTER", "CONTAINS"],
        ("DIAGNOSIS", "SYMPTOM"): ["CAUSAL", "RESULT"],  # Diagnosis causes symptom
        ("TREATMENT", "SYMPTOM"): ["CAUSAL", "RESULT"],  # Treatment affects symptom
        ("TREATMENT", "DIAGNOSIS"): ["RESULT"],  # Treatment results in diagnosis change
        ("TREATMENT", "TREATMENT"): ["BEFORE", "AFTER", "CONTAINS"],
        ("SURGERY", "SYMPTOM"): ["RESULT"],
        ("SURGERY", "DIAGNOSIS"): ["RESULT"],
        ("NURSING", "SYMPTOM"): ["PREVENTS", "MANAGES"],
    }

    def __init__(self, graph: nx.DiGraph):
        """Initialize AnomalousRelationDetector.

        Args:
            graph: NetworkX directed graph to analyze
        """
        self.graph = graph
        self.logger = logger

    def detect_incompatible_relations(self) -> List[Dict]:
        """Detect relations that don't match expected clinical patterns.

        Returns:
            List of incompatible relation info
        """
        incompatible = []

        for source, target, attrs in self.graph.edges(data=True):
            source_type = self.graph.nodes[source].get("event_type", "OTHER")
            target_type = self.graph.nodes[target].get("event_type", "OTHER")
            relation_type = attrs.get("relation_type", "UNKNOWN")

            # Check if this relation type is valid for this event type pair
            compatible_relations = self.RELATION_COMPATIBILITY.get(
                (source_type, target_type),
                []
            )

            if relation_type not in compatible_relations:
                incompatible.append({
                    "source": source,
                    "target": target,
                    "source_type": source_type,
                    "target_type": target_type,
                    "relation_type": relation_type,
                    "compatible_types": compatible_relations
                })

        self.logger.info(f"Found {len(incompatible)} incompatible relations")
        return incompatible

    def severity_scoring(self, relation_info: Dict) -> float:
        """Calculate severity for an anomalous relation.

        Args:
            relation_info: Dict with relation info

        Returns:
            Severity score (0-1)
        """
        source_type = relation_info["source_type"]
        target_type = relation_info["target_type"]
        relation_type = relation_info["relation_type"]
        compatible = relation_info["compatible_types"]

        # Base severity from event type importance
        type_weights = {
            "DIAGNOSIS": 0.8,
            "TREATMENT": 0.8,
            "SURGERY": 0.8,
            "SYMPTOM": 0.5,
            "EXAM": 0.4,
            "NURSING": 0.3,
            "OTHER": 0.2,
        }

        avg_weight = (type_weights.get(source_type, 0.3) +
                     type_weights.get(target_type, 0.3)) / 2

        # Severity based on how "impossible" the relation is
        # Completely missing from compatible list = more severe
        if not compatible:
            compatibility_score = 1.0  # Totally incompatible
        else:
            compatibility_score = 0.5  # Could be wrong type

        severity = avg_weight * (0.4 + 0.6 * compatibility_score)
        return min(1.0, max(0.0, severity))

    def detect(self) -> List[AnomalousRelationAnomaly]:
        """Detect all anomalous relations.

        Returns:
            List of AnomalousRelationAnomaly objects
        """
        self.logger.info("Starting anomalous relation detection")
        incompatible = self.detect_incompatible_relations()

        anomalies = []
        for i, rel_info in enumerate(incompatible):
            severity = self.severity_scoring(rel_info)

            # Generate reason string
            if not rel_info["compatible_types"]:
                reason = (f"关系类型 '{rel_info['relation_type']}' "
                        f"在 '{rel_info['source_type']}' 和 '{rel_info['target_type']}' "
                        f"之间完全不兼容")
            else:
                reason = (f"关系类型 '{rel_info['relation_type']}' "
                        f"在 '{rel_info['source_type']}' 和 '{rel_info['target_type']}' "
                        f"之间不常见，常见类型: {rel_info['compatible_types']}")

            anomaly = AnomalousRelationAnomaly(
                relation_id=f"anom_rel_{i+1:04d}",
                source_id=rel_info["source"],
                target_id=rel_info["target"],
                relation_type=rel_info["relation_type"],
                source_type=rel_info["source_type"],
                target_type=rel_info["target_type"],
                severity=severity,
                reason=reason,
                explanation=None
            )
            anomalies.append(anomaly)

        # Filter by minimum threshold
        anomalies = [a for a in anomalies if a.severity >= MIN_ANOMALY_CONFIDENCE]

        self.logger.info(f"Found {len(anomalies)} anomalous relation anomalies above threshold")
        return anomalies


# ============================================================================
# Convenience Functions
# ============================================================================

def detect_all_anomalies(
    graph: nx.DiGraph,
    llm_client=None,
    max_path_length: int = 8
) -> AnomalyReport:
    """Convenience function to detect all types of anomalies.

    Args:
        graph: NetworkX directed graph to analyze
        llm_client: Optional LLM client for explanations
        max_path_length: Maximum acceptable path length

    Returns:
        AnomalyReport with all detected anomalies
    """
    cycle_detector = CycleDetector(graph)
    isolated_detector = IsolatedNodeDetector(graph)
    long_path_detector = LongPathDetector(graph, max_path_length)
    relation_detector = AnomalousRelationDetector(graph)

    report = AnomalyReport(
        cycle_anomalies=cycle_detector.detect(llm_client),
        isolated_node_anomalies=isolated_detector.detect(),
        long_path_anomalies=long_path_detector.detect(),
        anomalous_relation_anomalies=relation_detector.detect()
    )

    return report