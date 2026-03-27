"""
模型单元测试
测试 EventType, ClinicalEvent, RelationType, EventRelation
"""
import pytest
import sys
import os

# 添加 src 路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from models import EventType, ClinicalEvent, RelationType, EventRelation


class TestEventType:
    """EventType 枚举测试"""

    def test_event_type_values(self):
        """测试所有事件类型枚举值"""
        assert EventType.SYMPTOM.value == "SYMPTOM"
        assert EventType.EXAM.value == "EXAM"
        assert EventType.DIAGNOSIS.value == "DIAGNOSIS"
        assert EventType.TREATMENT.value == "TREATMENT"
        assert EventType.SURGERY.value == "SURGERY"
        assert EventType.NURSING.value == "NURSING"
        assert EventType.OTHER.value == "OTHER"

    def test_event_type_count(self):
        """测试事件类型数量"""
        assert len(EventType) == 7


class TestRelationType:
    """RelationType 枚举测试"""

    def test_relation_type_values(self):
        """测试所有关系类型枚举值"""
        assert RelationType.BEFORE.value == "BEFORE"
        assert RelationType.AFTER.value == "AFTER"
        assert RelationType.CAUSAL.value == "CAUSAL"
        assert RelationType.RESULT.value == "RESULT"
        assert RelationType.CONTAINS.value == "CONTAINS"
        assert RelationType.SUPPORTS.value == "SUPPORTS"
        assert RelationType.OPPOSES.value == "OPPOSES"

    def test_relation_type_count(self):
        """测试关系类型数量"""
        assert len(RelationType) == 7


class TestClinicalEvent:
    """ClinicalEvent 数据类测试"""

    def test_create_event(self):
        """测试创建事件"""
        event = ClinicalEvent(
            id="evt_001",
            event_type=EventType.SYMPTOM,
            name="发热",
            time="第1天",
            text_span="患者诉发热3天",
            confidence=0.95
        )
        assert event.id == "evt_001"
        assert event.event_type == EventType.SYMPTOM
        assert event.name == "发热"
        assert event.time == "第1天"
        assert event.confidence == 0.95

    def test_create_event_minimal(self):
        """测试最小参数创建事件"""
        event = ClinicalEvent(
            id="evt_002",
            event_type=EventType.DIAGNOSIS,
            name="肺炎"
        )
        assert event.id == "evt_002"
        assert event.event_type == EventType.DIAGNOSIS
        assert event.time is None
        assert event.text_span is None
        assert event.confidence == 1.0  # 默认值

    def test_to_dict(self):
        """测试序列化为字典"""
        event = ClinicalEvent(
            id="evt_003",
            event_type=EventType.TREATMENT,
            name="抗生素治疗",
            time="第2天",
            text_span="给予头孢类抗生素",
            confidence=0.88
        )
        d = event.to_dict()
        assert d["id"] == "evt_003"
        assert d["event_type"] == "TREATMENT"
        assert d["name"] == "抗生素治疗"
        assert d["time"] == "第2天"
        assert d["confidence"] == 0.88

    def test_from_dict(self):
        """测试从字典反序列化"""
        data = {
            "id": "evt_004",
            "event_type": "EXAM",
            "name": "血常规",
            "time": "第1天",
            "text_span": "急查血常规",
            "confidence": 0.92
        }
        event = ClinicalEvent.from_dict(data)
        assert event.id == "evt_004"
        assert event.event_type == EventType.EXAM
        assert event.name == "血常规"
        assert event.confidence == 0.92

    def test_from_dict_minimal(self):
        """测试从最小字典反序列化"""
        data = {
            "id": "evt_005",
            "event_type": "DIAGNOSIS",
            "name": "急性支气管炎"
        }
        event = ClinicalEvent.from_dict(data)
        assert event.id == "evt_005"
        assert event.event_type == EventType.DIAGNOSIS
        assert event.time is None
        assert event.confidence == 1.0  # 默认值

    def test_event_equality(self):
        """测试事件相等性"""
        event1 = ClinicalEvent(id="evt_006", event_type=EventType.SYMPTOM, name="头痛")
        event2 = ClinicalEvent(id="evt_006", event_type=EventType.SYMPTOM, name="头痛")
        event3 = ClinicalEvent(id="evt_007", event_type=EventType.SYMPTOM, name="头痛")
        assert event1 == event2
        assert event1 != event3

    def test_event_hash(self):
        """测试事件哈希"""
        event1 = ClinicalEvent(id="evt_008", event_type=EventType.SYMPTOM, name="头痛")
        event2 = ClinicalEvent(id="evt_008", event_type=EventType.SYMPTOM, name="头痛")
        assert hash(event1) == hash(event2)


class TestEventRelation:
    """EventRelation 数据类测试"""

    def test_create_relation(self):
        """测试创建关系"""
        relation = EventRelation(
            id="rel_001",
            source_id="evt_001",
            target_id="evt_002",
            relation_type=RelationType.CAUSAL,
            strength=0.85,
            evidence_text="发热导致头痛"
        )
        assert relation.id == "rel_001"
        assert relation.source_id == "evt_001"
        assert relation.target_id == "evt_002"
        assert relation.relation_type == RelationType.CAUSAL
        assert relation.strength == 0.85

    def test_create_relation_minimal(self):
        """测试最小参数创建关系"""
        relation = EventRelation(
            id="rel_002",
            source_id="evt_003",
            target_id="evt_004",
            relation_type=RelationType.BEFORE
        )
        assert relation.id == "rel_002"
        assert relation.strength == 0.5  # 默认值
        assert relation.evidence_text is None

    def test_to_dict(self):
        """测试序列化为字典"""
        relation = EventRelation(
            id="rel_003",
            source_id="evt_005",
            target_id="evt_006",
            relation_type=RelationType.RESULT,
            strength=0.75,
            evidence_text="诊断是发热的结果"
        )
        d = relation.to_dict()
        assert d["id"] == "rel_003"
        assert d["source_id"] == "evt_005"
        assert d["target_id"] == "evt_006"
        assert d["relation_type"] == "RESULT"
        assert d["strength"] == 0.75

    def test_from_dict(self):
        """测试从字典反序列化"""
        data = {
            "id": "rel_004",
            "source_id": "evt_007",
            "target_id": "evt_008",
            "relation_type": "AFTER",
            "strength": 0.6,
            "evidence_text": "检查在治疗之后"
        }
        relation = EventRelation.from_dict(data)
        assert relation.id == "rel_004"
        assert relation.source_id == "evt_007"
        assert relation.target_id == "evt_008"
        assert relation.relation_type == RelationType.AFTER
        assert relation.strength == 0.6

    def test_from_dict_minimal(self):
        """测试从最小字典反序列化"""
        data = {
            "id": "rel_005",
            "source_id": "evt_009",
            "target_id": "evt_010",
            "relation_type": "CONTAINS"
        }
        relation = EventRelation.from_dict(data)
        assert relation.id == "rel_005"
        assert relation.strength == 0.5  # 默认值
        assert relation.evidence_text is None

    def test_relation_equality(self):
        """测试关系相等性"""
        rel1 = EventRelation(id="rel_006", source_id="a", target_id="b", relation_type=RelationType.CAUSAL)
        rel2 = EventRelation(id="rel_006", source_id="a", target_id="b", relation_type=RelationType.CAUSAL)
        rel3 = EventRelation(id="rel_007", source_id="a", target_id="b", relation_type=RelationType.CAUSAL)
        assert rel1 == rel2
        assert rel1 != rel3

    def test_relation_hash(self):
        """测试关系哈希"""
        rel1 = EventRelation(id="rel_008", source_id="a", target_id="b", relation_type=RelationType.CAUSAL)
        rel2 = EventRelation(id="rel_008", source_id="a", target_id="b", relation_type=RelationType.CAUSAL)
        assert hash(rel1) == hash(rel2)


class TestRoundTrip:
    """序列化往返测试"""

    def test_event_roundtrip(self):
        """测试事件序列化往返"""
        original = ClinicalEvent(
            id="evt_roundtrip",
            event_type=EventType.SURGERY,
            name="阑尾切除术",
            time="第3天",
            text_span="在全麻下行阑尾切除术",
            confidence=0.99
        )
        d = original.to_dict()
        restored = ClinicalEvent.from_dict(d)
        assert restored == original

    def test_relation_roundtrip(self):
        """测试关系序列化往返"""
        original = EventRelation(
            id="rel_roundtrip",
            source_id="evt_surgery",
            target_id="evt_recovery",
            relation_type=RelationType.RESULT,
            strength=0.92,
            evidence_text="术后恢复良好"
        )
        d = original.to_dict()
        restored = EventRelation.from_dict(d)
        assert restored == original


if __name__ == "__main__":
    pytest.main([__file__, "-v"])