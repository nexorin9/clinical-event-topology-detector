"""Anomaly Report Aggregation Module for Clinical Event Topology.

Aggregates results from all anomaly detectors and generates comprehensive reports.
"""
import json
import logging
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Any

from .config import setup_logger, MIN_ANOMALY_CONFIDENCE
from .anomaly_detectors import (
    AnomalyReport,
    CycleAnomaly,
    IsolatedNodeAnomaly,
    LongPathAnomaly,
    AnomalousRelationAnomaly,
)

logger = setup_logger(__name__)


# ============================================================================
# Aggregated Anomaly Data Classes
# ============================================================================

@dataclass
class AggregatedAnomaly:
    """A single anomaly with unified structure for aggregation."""
    anomaly_id: str
    anomaly_type: str          # "cycle", "isolated_node", "long_path", "anomalous_relation"
    involved_nodes: List[str] # All node IDs involved in this anomaly
    severity: float
    confidence: float          # Derived from severity
    raw_anomaly: Any          # Original anomaly object
    description: str          # Human-readable description

    def to_dict(self) -> Dict:
        return {
            "anomaly_id": self.anomaly_id,
            "anomaly_type": self.anomaly_type,
            "involved_nodes": self.involved_nodes,
            "severity": self.severity,
            "confidence": self.confidence,
            "description": self.description
        }


@dataclass
class AnomalyGroup:
    """A group of related anomalies."""
    group_id: str
    group_type: str           # "by_event", "by_type", "by_severity"
    anomalies: List[AggregatedAnomaly]
    total_severity: float
    summary: str

    def to_dict(self) -> Dict:
        return {
            "group_id": self.group_id,
            "group_type": self.group_type,
            "anomaly_count": len(self.anomalies),
            "total_severity": self.total_severity,
            "summary": self.summary,
            "anomalies": [a.to_dict() for a in self.anomalies]
        }


@dataclass
class AggregatedReport:
    """Complete aggregated anomaly report."""
    total_anomalies: int = 0
    aggregated_anomalies: List[AggregatedAnomaly] = field(default_factory=list)
    overall_severity: float = 0.0
    by_type: Dict[str, int] = field(default_factory=dict)
    by_severity_level: Dict[str, int] = field(default_factory=dict)
    events_involved: int = 0
    unique_nodes: set = field(default_factory=set)

    def to_dict(self) -> Dict:
        return {
            "total_anomalies": self.total_anomalies,
            "aggregated_anomalies": [a.to_dict() for a in self.aggregated_anomalies],
            "overall_severity": self.overall_severity,
            "by_type": self.by_type,
            "by_severity_level": self.by_severity_level,
            "events_involved": self.events_involved,
            "unique_nodes": list(self.unique_nodes)
        }


# ============================================================================
# Anomaly Reporter
# ============================================================================

class AnomalyReporter:
    """Aggregates and reports anomalies from all detectors.

    Takes results from CycleDetector, IsolatedNodeDetector, LongPathDetector,
    and AnomalousRelationDetector to produce a unified anomaly report.
    """

    # Severity level thresholds
    SEVERITY_HIGH = 0.7
    SEVERITY_MEDIUM = 0.4

    # Type weights for overall severity calculation
    TYPE_WEIGHTS = {
        "cycle": 1.2,           # Cycles are very serious
        "isolated_node": 0.8,
        "long_path": 0.9,
        "anomalous_relation": 1.0
    }

    def __init__(
        self,
        cycle_anomalies: List[CycleAnomaly] = None,
        isolated_node_anomalies: List[IsolatedNodeAnomaly] = None,
        long_path_anomalies: List[LongPathAnomaly] = None,
        anomalous_relation_anomalies: List[AnomalousRelationAnomaly] = None,
        min_confidence: float = None
    ):
        """Initialize AnomalyReporter.

        Args:
            cycle_anomalies: List of cycle anomalies from CycleDetector
            isolated_node_anomalies: List of isolated node anomalies
            long_path_anomalies: List of long path anomalies
            anomalous_relation_anomalies: List of anomalous relation anomalies
            min_confidence: Minimum confidence threshold (default from config)
        """
        self.cycle_anomalies = cycle_anomalies or []
        self.isolated_node_anomalies = isolated_node_anomalies or []
        self.long_path_anomalies = long_path_anomalies or []
        self.anomalous_relation_anomalies = anomalous_relation_anomalies or []
        self.min_confidence = min_confidence or MIN_ANOMALY_CONFIDENCE
        self.logger = logger

        self._aggregated: List[AggregatedAnomaly] = []
        self._report: Optional[AggregatedReport] = None

    @classmethod
    def from_anomaly_report(cls, report: AnomalyReport, min_confidence: float = None) -> "AnomalyReporter":
        """Create AnomalyReporter from an AnomalyReport.

        Args:
            report: AnomalyReport from detect_all_anomalies()
            min_confidence: Minimum confidence threshold

        Returns:
            AnomalyReporter instance
        """
        return cls(
            cycle_anomalies=report.cycle_anomalies,
            isolated_node_anomalies=report.isolated_node_anomalies,
            long_path_anomalies=report.long_path_anomalies,
            anomalous_relation_anomalies=report.anomalous_relation_anomalies,
            min_confidence=min_confidence
        )

    def aggregate_anomalies(self) -> List[AggregatedAnomaly]:
        """Aggregate all anomalies into unified structure.

        Returns:
            List of AggregatedAnomaly objects
        """
        self.logger.info("Starting anomaly aggregation")
        aggregated = []
        anomaly_id = 0

        # Process cycle anomalies
        for cycle in self.cycle_anomalies:
            agg = AggregatedAnomaly(
                anomaly_id=f"agg_{anomaly_id:04d}",
                anomaly_type="cycle",
                involved_nodes=cycle.nodes,
                severity=cycle.severity,
                confidence=cycle.severity,
                raw_anomaly=cycle,
                description=cycle.explanation or f"环状结构异常: {' -> '.join(cycle.nodes)}"
            )
            aggregated.append(agg)
            anomaly_id += 1

        # Process isolated node anomalies
        for node in self.isolated_node_anomalies:
            agg = AggregatedAnomaly(
                anomaly_id=f"agg_{anomaly_id:04d}",
                anomaly_type="isolated_node",
                involved_nodes=[node.node_id],
                severity=node.severity,
                confidence=node.severity,
                raw_anomaly=node,
                description=node.explanation or f"孤立节点: {node.event_name}"
            )
            aggregated.append(agg)
            anomaly_id += 1

        # Process long path anomalies
        for path in self.long_path_anomalies:
            agg = AggregatedAnomaly(
                anomaly_id=f"agg_{anomaly_id:04d}",
                anomaly_type="long_path",
                involved_nodes=path.path,
                severity=path.severity,
                confidence=path.severity,
                raw_anomaly=path,
                description=path.explanation or f"过长路径: {' -> '.join(path.path)}"
            )
            aggregated.append(agg)
            anomaly_id += 1

        # Process anomalous relation anomalies
        for rel in self.anomalous_relation_anomalies:
            agg = AggregatedAnomaly(
                anomaly_id=f"agg_{anomaly_id:04d}",
                anomaly_type="anomalous_relation",
                involved_nodes=[rel.source_id, rel.target_id],
                severity=rel.severity,
                confidence=rel.severity,
                raw_anomaly=rel,
                description=rel.reason or f"反常关系: {rel.source_id} --[{rel.relation_type}]--> {rel.target_id}"
            )
            aggregated.append(agg)
            anomaly_id += 1

        self.logger.info(f"Aggregated {len(aggregated)} anomalies")
        self._aggregated = aggregated
        return aggregated

    def compute_overall_severity(self, aggregated: List[AggregatedAnomaly] = None) -> float:
        """Compute comprehensive overall severity score.

        Uses weighted sum based on anomaly type and individual severity.

        Args:
            aggregated: List of aggregated anomalies (uses cached if None)

        Returns:
            Overall severity score (0-1)
        """
        if aggregated is None:
            aggregated = self._aggregated

        if not aggregated:
            return 0.0

        total_weighted_severity = 0.0
        total_weight = 0.0

        for anomaly in aggregated:
            weight = self.TYPE_WEIGHTS.get(anomaly.anomaly_type, 1.0)
            total_weighted_severity += anomaly.severity * weight
            total_weight += weight

        overall = total_weighted_severity / total_weight if total_weight > 0 else 0.0
        return min(1.0, max(0.0, overall))

    def group_by_event(self, aggregated: List[AggregatedAnomaly] = None) -> List[AnomalyGroup]:
        """Group anomalies by involved events.

        Args:
            aggregated: List of aggregated anomalies (uses cached if None)

        Returns:
            List of AnomalyGroup, one per event involved in anomalies
        """
        if aggregated is None:
            aggregated = self._aggregated

        # Build event -> anomalies mapping
        event_anomalies: Dict[str, List[AggregatedAnomaly]] = {}
        for anomaly in aggregated:
            for node_id in anomaly.involved_nodes:
                if node_id not in event_anomalies:
                    event_anomalies[node_id] = []
                event_anomalies[node_id].append(anomaly)

        # Create groups
        groups = []
        for node_id, anomalies in event_anomalies.items():
            total_severity = sum(a.severity for a in anomalies)
            anomaly_types = [a.anomaly_type for a in anomalies]
            summary = f"事件 {node_id} 涉及 {len(anomalies)} 个异常: {', '.join(set(anomaly_types))}"

            group = AnomalyGroup(
                group_id=f"event_{node_id}",
                group_type="by_event",
                anomalies=anomalies,
                total_severity=total_severity,
                summary=summary
            )
            groups.append(group)

        # Sort by total severity descending
        groups.sort(key=lambda g: g.total_severity, reverse=True)
        return groups

    def group_by_type(self, aggregated: List[AggregatedAnomaly] = None) -> List[AnomalyGroup]:
        """Group anomalies by type.

        Args:
            aggregated: List of aggregated anomalies (uses cached if None)

        Returns:
            List of AnomalyGroup, one per anomaly type
        """
        if aggregated is None:
            aggregated = self._aggregated

        # Build type -> anomalies mapping
        type_anomalies: Dict[str, List[AggregatedAnomaly]] = {}
        for anomaly in aggregated:
            if anomaly.anomaly_type not in type_anomalies:
                type_anomalies[anomaly.anomaly_type] = []
            type_anomalies[anomaly.anomaly_type].append(anomaly)

        # Create groups
        groups = []
        type_names = {
            "cycle": "环状结构异常",
            "isolated_node": "孤立节点异常",
            "long_path": "过长路径异常",
            "anomalous_relation": "反常关系异常"
        }

        for anomaly_type, anomalies in type_anomalies.items():
            total_severity = sum(a.severity for a in anomalies)
            summary = f"{type_names.get(anomaly_type, anomaly_type)}: {len(anomalies)} 个"

            group = AnomalyGroup(
                group_id=f"type_{anomaly_type}",
                group_type="by_type",
                anomalies=anomalies,
                total_severity=total_severity,
                summary=summary
            )
            groups.append(group)

        # Sort by total severity descending
        groups.sort(key=lambda g: g.total_severity, reverse=True)
        return groups

    def group_by_severity(self, aggregated: List[AggregatedAnomaly] = None) -> List[AnomalyGroup]:
        """Group anomalies by severity level.

        Args:
            aggregated: List of aggregated anomalies (uses cached if None)

        Returns:
            List of AnomalyGroup for high/medium/low severity
        """
        if aggregated is None:
            aggregated = self._aggregated

        # Classify by severity level
        high_severity = [a for a in aggregated if a.severity >= self.SEVERITY_HIGH]
        medium_severity = [a for a in aggregated
                          if self.SEVERITY_MEDIUM <= a.severity < self.SEVERITY_HIGH]
        low_severity = [a for a in aggregated if a.severity < self.SEVERITY_MEDIUM]

        groups = []
        if high_severity:
            groups.append(AnomalyGroup(
                group_id="severity_high",
                group_type="by_severity",
                anomalies=high_severity,
                total_severity=sum(a.severity for a in high_severity),
                summary=f"高严重程度异常: {len(high_severity)} 个，需要重点关注"
            ))

        if medium_severity:
            groups.append(AnomalyGroup(
                group_id="severity_medium",
                group_type="by_severity",
                anomalies=medium_severity,
                total_severity=sum(a.severity for a in medium_severity),
                summary=f"中等严重程度异常: {len(medium_severity)} 个，建议检查"
            ))

        if low_severity:
            groups.append(AnomalyGroup(
                group_id="severity_low",
                group_type="by_severity",
                anomalies=low_severity,
                total_severity=sum(a.severity for a in low_severity),
                summary=f"低严重程度异常: {len(low_severity)} 个，可选关注"
            ))

        return groups

    def filter_low_confidence(
        self,
        aggregated: List[AggregatedAnomaly] = None,
        threshold: float = None
    ) -> List[AggregatedAnomaly]:
        """Filter out low confidence anomalies.

        Args:
            aggregated: List of aggregated anomalies (uses cached if None)
            threshold: Minimum confidence threshold (uses instance default if None)

        Returns:
            Filtered list of anomalies
        """
        if aggregated is None:
            aggregated = self._aggregated

        threshold = threshold or self.min_confidence
        filtered = [a for a in aggregated if a.confidence >= threshold]

        if len(filtered) < len(aggregated):
            self.logger.info(
                f"Filtered {len(aggregated) - len(filtered)} low-confidence anomalies"
            )

        return filtered

    def deduplicate(self, aggregated: List[AggregatedAnomaly] = None) -> List[AggregatedAnomaly]:
        """Remove duplicate anomalies (same nodes involved in same type).

        Args:
            aggregated: List of aggregated anomalies (uses cached if None)

        Returns:
            Deduplicated list of anomalies
        """
        if aggregated is None:
            aggregated = self._aggregated

        # Map key -> index in result list
        seen: Dict[tuple, int] = {}
        result: List[AggregatedAnomaly] = []

        for anomaly in aggregated:
            # Create key from anomaly type and sorted node IDs
            key = (anomaly.anomaly_type, tuple(sorted(anomaly.involved_nodes)))

            if key not in seen:
                seen[key] = len(result)
                result.append(anomaly)
            else:
                # Keep the one with higher severity
                if anomaly.severity > result[seen[key]].severity:
                    result[seen[key]] = anomaly

        duplicates_removed = len(aggregated) - len(result)
        if duplicates_removed > 0:
            self.logger.info(f"Removed {duplicates_removed} duplicate anomalies")

        return result

    def generate_summary(self, aggregated: List[AggregatedAnomaly] = None) -> Dict[str, Any]:
        """Generate a comprehensive summary of anomalies.

        Args:
            aggregated: List of aggregated anomalies (uses cached if None)

        Returns:
            Summary dictionary with statistics and key findings
        """
        if aggregated is None:
            aggregated = self._aggregated

        if not aggregated:
            return {
                "total_anomalies": 0,
                "overall_severity": 0.0,
                "by_type": {},
                "by_severity_level": {"high": 0, "medium": 0, "low": 0},
                "events_involved": 0,
                "key_findings": ["未检测到异常"]
            }

        # Compute statistics
        overall_severity = self.compute_overall_severity(aggregated)

        # Count by type
        by_type: Dict[str, int] = {}
        for a in aggregated:
            by_type[a.anomaly_type] = by_type.get(a.anomaly_type, 0) + 1

        # Count by severity level
        high_count = len([a for a in aggregated if a.severity >= self.SEVERITY_HIGH])
        medium_count = len([a for a in aggregated
                           if self.SEVERITY_MEDIUM <= a.severity < self.SEVERITY_HIGH])
        low_count = len([a for a in aggregated if a.severity < self.SEVERITY_MEDIUM])

        # Find events involved
        unique_nodes: set = set()
        for a in aggregated:
            unique_nodes.update(a.involved_nodes)

        # Generate key findings
        key_findings = []
        type_names = {
            "cycle": "环状结构异常",
            "isolated_node": "孤立节点异常",
            "long_path": "过长路径异常",
            "anomalous_relation": "反常关系异常"
        }

        if by_type.get("cycle", 0) > 0:
            key_findings.append(f"检测到 {by_type['cycle']} 个环状结构异常，这是临床逻辑中最严重的矛盾")
        if by_type.get("isolated_node", 0) > 0:
            key_findings.append(f"发现 {by_type['isolated_node']} 个孤立或断链事件节点")
        if by_type.get("long_path", 0) > 0:
            key_findings.append(f"存在 {by_type['long_path']} 条异常长的临床事件路径")
        if by_type.get("anomalous_relation", 0) > 0:
            key_findings.append(f"检测到 {by_type['anomalous_relation']} 个不符合临床常规的关系类型")

        if overall_severity >= self.SEVERITY_HIGH:
            key_findings.append("整体严重程度高，建议立即关注")
        elif overall_severity >= self.SEVERITY_MEDIUM:
            key_findings.append("整体严重程度中等，建议安排检查")

        return {
            "total_anomalies": len(aggregated),
            "overall_severity": round(overall_severity, 3),
            "by_type": {type_names.get(k, k): v for k, v in by_type.items()},
            "by_severity_level": {
                "high": high_count,
                "medium": medium_count,
                "low": low_count
            },
            "events_involved": len(unique_nodes),
            "unique_nodes": list(unique_nodes),
            "key_findings": key_findings
        }

    def generate_full_report(self, aggregated: List[AggregatedAnomaly] = None) -> AggregatedReport:
        """Generate a complete aggregated report.

        Args:
            aggregated: List of aggregated anomalies (uses cached if None)

        Returns:
            AggregatedReport with all statistics
        """
        if aggregated is None:
            # If we have raw anomalies but no aggregated list, aggregate first
            has_raw = bool(
                self.cycle_anomalies or
                self.isolated_node_anomalies or
                self.long_path_anomalies or
                self.anomalous_relation_anomalies
            )
            if not self._aggregated and has_raw:
                aggregated = self.aggregate_anomalies()
            else:
                aggregated = self._aggregated

        # Filter and deduplicate
        filtered = self.filter_low_confidence(aggregated)
        deduplicated = self.deduplicate(filtered)

        # Compute overall severity
        overall_severity = self.compute_overall_severity(deduplicated)

        # Count by type
        by_type: Dict[str, int] = {}
        for a in deduplicated:
            by_type[a.anomaly_type] = by_type.get(a.anomaly_type, 0) + 1

        # Count by severity level
        high_count = len([a for a in deduplicated if a.severity >= self.SEVERITY_HIGH])
        medium_count = len([a for a in deduplicated
                           if self.SEVERITY_MEDIUM <= a.severity < self.SEVERITY_HIGH])
        low_count = len([a for a in deduplicated if a.severity < self.SEVERITY_MEDIUM])

        # Find unique nodes
        unique_nodes: set = set()
        for a in deduplicated:
            unique_nodes.update(a.involved_nodes)

        report = AggregatedReport(
            total_anomalies=len(deduplicated),
            aggregated_anomalies=deduplicated,
            overall_severity=overall_severity,
            by_type=by_type,
            by_severity_level={
                "high": high_count,
                "medium": medium_count,
                "low": low_count
            },
            events_involved=len(unique_nodes),
            unique_nodes=unique_nodes
        )

        self._report = report
        return report

    def to_dict(self) -> Dict[str, Any]:
        """Export report as dictionary.

        Returns:
            Dictionary representation of the report
        """
        if self._report is None:
            self.generate_full_report()

        return self._report.to_dict()

    def to_json(self, filepath: str = None) -> str:
        """Export report as JSON string.

        Args:
            filepath: Optional path to write JSON file

        Returns:
            JSON string
        """
        if self._report is None:
            self.generate_full_report()

        json_str = json.dumps(self._report.to_dict(), ensure_ascii=False, indent=2)

        if filepath:
            with open(filepath, "w", encoding="utf-8") as f:
                f.write(json_str)
            self.logger.info(f"Report written to {filepath}")

        return json_str