"""
临床事件拓扑图数据模型
定义临床事件节点和事件关系边数据结构
"""
from enum import Enum
from dataclasses import dataclass, field, asdict
from typing import Optional


class EventType(Enum):
    """临床事件类型枚举"""
    SYMPTOM = "SYMPTOM"           # 症状
    EXAM = "EXAM"                 # 检查
    DIAGNOSIS = "DIAGNOSIS"       # 诊断
    TREATMENT = "TREATMENT"       # 治疗
    SURGERY = "SURGERY"           # 手术
    NURSING = "NURSING"           # 护理
    OTHER = "OTHER"              # 其他


class RelationType(Enum):
    """事件关系类型枚举"""
    BEFORE = "BEFORE"             # 时序：发生在...之前
    AFTER = "AFTER"               # 时序：发生在...之后
    CAUSAL = "CAUSAL"             # 因果：导致
    RESULT = "RESULT"             # 结果：是...的结果
    CONTAINS = "CONTAINS"         # 包含：包含于
    SUPPORTS = "SUPPORTS"         # 支持：支持诊断/治疗
    OPPOSES = "OPPOSES"           # 反对：与...矛盾


@dataclass
class ClinicalEvent:
    """临床事件节点数据类"""
    id: str
    event_type: EventType
    name: str
    time: Optional[str] = None          # 发生时间（相对或绝对）
    text_span: Optional[str] = None      # 原始文本跨度
    confidence: float = 1.0             # 置信度评分 (0-1)

    def to_dict(self) -> dict:
        """序列化为字典"""
        return {
            "id": self.id,
            "event_type": self.event_type.value,
            "name": self.name,
            "time": self.time,
            "text_span": self.text_span,
            "confidence": self.confidence
        }

    @classmethod
    def from_dict(cls, data: dict) -> "ClinicalEvent":
        """从字典反序列化"""
        return cls(
            id=data["id"],
            event_type=EventType(data["event_type"]),
            name=data["name"],
            time=data.get("time"),
            text_span=data.get("text_span"),
            confidence=data.get("confidence", 1.0)
        )

    def __hash__(self):
        return hash(self.id)

    def __eq__(self, other):
        if not isinstance(other, ClinicalEvent):
            return False
        return self.id == other.id


@dataclass
class EventRelation:
    """事件关系边数据类"""
    id: str
    source_id: str                 # 源节点ID
    target_id: str                 # 目标节点ID
    relation_type: RelationType
    strength: float = 0.5          # 关系强度 (0-1)
    evidence_text: Optional[str] = None  # 原始文本依据

    def to_dict(self) -> dict:
        """序列化为字典"""
        return {
            "id": self.id,
            "source_id": self.source_id,
            "target_id": self.target_id,
            "relation_type": self.relation_type.value,
            "strength": self.strength,
            "evidence_text": self.evidence_text
        }

    @classmethod
    def from_dict(cls, data: dict) -> "EventRelation":
        """从字典反序列化"""
        return cls(
            id=data["id"],
            source_id=data["source_id"],
            target_id=data["target_id"],
            relation_type=RelationType(data["relation_type"]),
            strength=data.get("strength", 0.5),
            evidence_text=data.get("evidence_text")
        )

    def __hash__(self):
        return hash(self.id)

    def __eq__(self, other):
        if not isinstance(other, EventRelation):
            return False
        return self.id == other.id