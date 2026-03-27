/**
 * 基础类型测试 - 验证 TypeScript 类型定义正确性
 */

import { describe, it, expect } from '@jest/globals';
import { EventType, RelationType, ClinicalEvent, EventRelation } from '../src/types';

describe('TypeScript 类型定义', () => {
  describe('EventType 枚举', () => {
    it('应包含所有临床事件类型', () => {
      expect(EventType.SYMPTOM).toBe('SYMPTOM');
      expect(EventType.EXAM).toBe('EXAM');
      expect(EventType.DIAGNOSIS).toBe('DIAGNOSIS');
      expect(EventType.TREATMENT).toBe('TREATMENT');
      expect(EventType.SURGERY).toBe('SURGERY');
      expect(EventType.NURSING).toBe('NURSING');
      expect(EventType.OTHER).toBe('OTHER');
    });
  });

  describe('RelationType 枚举', () => {
    it('应包含所有关系类型', () => {
      expect(RelationType.BEFORE).toBe('BEFORE');
      expect(RelationType.AFTER).toBe('AFTER');
      expect(RelationType.CAUSAL).toBe('CAUSAL');
      expect(RelationType.RESULT).toBe('RESULT');
      expect(RelationType.CONTAINS).toBe('CONTAINS');
      expect(RelationType.SUPPORTS).toBe('SUPPORTS');
      expect(RelationType.OPPOSES).toBe('OPPOSES');
    });
  });

  describe('ClinicalEvent 接口', () => {
    it('应正确创建临床事件对象', () => {
      const event: ClinicalEvent = {
        id: 'evt_001',
        event_type: EventType.SYMPTOM,
        name: '发热',
        time: '2024-01-15',
        text_span: { start: 0, end: 10 },
        confidence: 0.95
      };

      expect(event.id).toBe('evt_001');
      expect(event.event_type).toBe(EventType.SYMPTOM);
      expect(event.name).toBe('发热');
      expect(event.confidence).toBe(0.95);
    });
  });

  describe('EventRelation 接口', () => {
    it('应正确创建事件关系对象', () => {
      const relation: EventRelation = {
        id: 'rel_001',
        source_id: 'evt_001',
        target_id: 'evt_002',
        relation_type: RelationType.CAUSAL,
        strength: 0.8,
        evidence_text: '因发热导致头痛'
      };

      expect(relation.id).toBe('rel_001');
      expect(relation.source_id).toBe('evt_001');
      expect(relation.target_id).toBe('evt_002');
      expect(relation.relation_type).toBe(RelationType.CAUSAL);
      expect(relation.strength).toBe(0.8);
    });
  });
});