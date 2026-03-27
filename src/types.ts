/**
 * TypeScript 类型定义 - 临床事件拓扑图异常检测系统
 */

// 事件类型枚举
export enum EventType {
  SYMPTOM = 'SYMPTOM',       // 症状
  EXAM = 'EXAM',             // 检查
  DIAGNOSIS = 'DIAGNOSIS',   // 诊断
  TREATMENT = 'TREATMENT',    // 治疗
  SURGERY = 'SURGERY',       // 手术
  NURSING = 'NURSING',        // 护理
  OTHER = 'OTHER'             // 其他
}

// 关系类型枚举
export enum RelationType {
  BEFORE = 'BEFORE',           // 时序-之前
  AFTER = 'AFTER',             // 时序-之后
  CAUSAL = 'CAUSAL',           // 因果-导致
  RESULT = 'RESULT',           // 结果
  CONTAINS = 'CONTAINS',       // 包含
  SUPPORTS = 'SUPPORTS',       // 支持
  OPPOSES = 'OPPOSES'          // 反对/矛盾
}

// 临床事件节点
export interface ClinicalEvent {
  id: string;
  event_type: EventType;
  name: string;
  time?: string;
  text_span: {
    start: number;
    end: number;
  };
  confidence: number;
}

// 事件关系边
export interface EventRelation {
  id: string;
  source_id: string;
  target_id: string;
  relation_type: RelationType;
  strength: number;  // 0-1
  evidence_text: string;
}

// 拓扑图数据
export interface TopologyGraph {
  nodes: ClinicalEvent[];
  edges: EventRelation[];
}

// 异常类型
export type AnomalyType = 'cycle' | 'isolated_node' | 'long_path' | 'anomalous_relation';

// 异常详情
export interface AnomalyDetail {
  type: AnomalyType;
  severity: number;  // 0-10
  description: string;
  involved_events: string[];
  explanation?: string;
}

// 异常报告
export interface AnomalyReport {
  overall_severity: number;
  anomalies: AnomalyDetail[];
  summary: string;
}

// 完整分析结果
export interface AnalysisResult {
  graph: TopologyGraph;
  anomaly_report: AnomalyReport;
  narrative?: string;
  timestamp: string;
}

// CLI analyze 命令选项
export interface AnalyzeOptions {
  input: string;
  output: string;
  apiKey?: string;
  format?: 'json' | 'html' | 'text';
  visualization?: boolean;
  verbose?: boolean;
}

// CLI visualize 命令选项
export interface VisualizeOptions {
  input: string;
  output?: string;
  verbose?: boolean;
}

// CLI serve 命令选项
export interface ServeOptions {
  port?: string;
  dir?: string;
  verbose?: boolean;
}

// 配置文件 schema
export interface ETDRCConfig {
  apiKey?: string;
  defaultOutput?: string;
  defaultFormat?: 'json' | 'html' | 'text';
  pythonPath?: string;
  maxRetries?: number;
  timeout?: number;
}