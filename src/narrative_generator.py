"""LLM Narrative Analysis Generation Module for Clinical Event Topology.

Generates readable narrative analysis reports from topology graph structure
and anomaly detection results, targeting different audiences (质控科、信息科、临床医生).
"""
import json
import logging
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Any

from .config import (
    setup_logger,
    OPENAI_API_KEY,
    DEEPSEEK_API_KEY,
    OPENAI_API_BASE,
    MODEL_NAME,
    LLM_TEMPERATURE,
)
from .models import EventType, RelationType
from .graph_builder import TopologyBuilder
from .report_generator import AnomalyReporter, AggregatedReport

logger = setup_logger(__name__)


# ============================================================================
# Prompt Templates
# ============================================================================

GRAPH_NARRATIVE_PROMPT = """你是一个临床事件拓扑图分析专家。请分析以下临床事件的拓扑图结构，生成整体叙述性描述。

## 拓扑图统计信息
- 总事件节点数: {node_count}
- 总关系边数: {edge_count}
- 各类型事件数量:
{event_type_counts}
- 各类型关系数量:
{relation_type_counts}

## 节点详情
{node_details}

## 边详情
{edge_details}

## 分析要求
请从以下角度描述这个拓扑图：
1. 图的整体结构特征（有多少条独立的链、是否有聚集的子结构）
2. 主要的事件类型分布和临床意义
3. 关键的事件流转路径（从症状到检查到诊断到治疗）
4. 任何值得注意的结构特点

请用流畅的中文叙述，用非技术人员也能理解的语言描述。"""

ANOMALY_NARRATIVE_PROMPT = """你是一个临床事件质量控制分析专家。请根据以下异常检测结果，生成叙述性解释。

## 异常检测结果摘要
- 环状结构异常: {cycle_count} 个
- 孤立节点异常: {isolated_count} 个
- 过长路径异常: {long_path_count} 个
- 反常关系异常: {anomalous_relation_count} 个
- 整体严重程度: {overall_severity}

## 详细异常列表
{anomaly_details}

## 拓扑图上下文
{graph_context}

## 分析要求
请从以下角度为每类异常生成叙述性解释：
1. 这些异常在临床上的意义是什么？
2. 可能的原因是什么？（数据提取错误、记录疏漏、还是真正的逻辑矛盾）
3. 建议如何核实和处理这些异常？
4. 用简洁清晰的中文描述，便于质控人员理解。

请用JSON数组格式输出，数组中每个元素包含：
- "anomaly_type": 异常类型
- "summary": 该类异常的总体叙述
- "clinical_significance": 临床意义
- "possible_causes": 可能原因列表
- "recommendations": 建议措施列表"""

AUDIENCE_SPECIFIC_PROMPT = """你是一个临床事件分析报告撰写专家。请为以下目标受众生成定制化的分析报告。

## 目标受众: {audience}
## 受众特点:
{audience_description}

## 拓扑图信息
{graph_summary}

## 异常检测结果
{anomaly_summary}

## 详细程度要求
{level_guidance}

## 分析要求
请生成适合 {audience} 阅读的分析报告：
1. 重点关注他们最关心的内容
2. 使用他们熟悉的术语和表达方式
3. 提供他们能采取的实际建议
4. 保持专业但易于理解

请直接输出叙述性报告内容，不需要JSON格式。"""


# ============================================================================
# Audience Definitions
# ============================================================================

AUDIENCE_PROFILES = {
    "质控科": {
        "description": "关注病历质量、逻辑完整性和合规性，负责医疗质量监控和改进",
        "focus": "异常检测结果、问题严重程度、改进建议",
        "level": "comprehensive",
        "level_guidance": "提供完整的异常分析，包括所有细节和数据支持，适合编写质控报告"
    },
    "信息科": {
        "description": "关注系统间数据一致性、接口规范和数据质量，负责信息系统维护",
        "focus": "数据提取质量、关系标注问题、系统集成建议",
        "level": "technical",
        "level_guidance": "提供技术细节，包括数据来源、抽取置信度、可能的系统问题"
    },
    "临床医生": {
        "description": "关注患者诊疗过程、诊断依据和治疗方法，负责日常临床工作",
        "focus": "诊疗逻辑、诊断依据完整性、治疗方案合理性",
        "level": "clinical",
        "level_guidance": "用临床语言描述，避免过多技术术语，重点说明对患者诊疗的影响"
    },
    "科室主任": {
        "description": "关注科室整体运行效率、质量指标和资源分配",
        "focus": "整体评估、优先级建议、科室内控要点",
        "level": "executive",
        "level_guidance": "提供高层概述和优先级建议，便于科内汇报和决策"
    }
}


# ============================================================================
# Narrative Report Data Classes
# ============================================================================

@dataclass
class GraphNarrative:
    """Narrative description of the topology graph structure."""
    overall_structure: str
    event_distribution: str
    key_paths: str
    notable_features: str

    def to_dict(self) -> Dict:
        return {
            "overall_structure": self.overall_structure,
            "event_distribution": self.event_distribution,
            "key_paths": self.key_paths,
            "notable_features": self.notable_features
        }


@dataclass
class AnomalyNarrative:
    """Narrative explanation of detected anomalies."""
    anomaly_type: str
    summary: str
    clinical_significance: str
    possible_causes: List[str]
    recommendations: List[str]

    def to_dict(self) -> Dict:
        return {
            "anomaly_type": self.anomaly_type,
            "summary": self.summary,
            "clinical_significance": self.clinical_significance,
            "possible_causes": self.possible_causes,
            "recommendations": self.recommendations
        }


@dataclass
class FullNarrativeReport:
    """Complete narrative analysis report."""
    graph_narrative: GraphNarrative
    anomaly_narratives: List[AnomalyNarrative]
    overall_assessment: str
    priority_items: List[str]
    audience: str

    def to_dict(self) -> Dict:
        return {
            "graph_narrative": self.graph_narrative.to_dict(),
            "anomaly_narratives": [a.to_dict() for a in self.anomaly_narratives],
            "overall_assessment": self.overall_assessment,
            "priority_items": self.priority_items,
            "audience": self.audience
        }


# ============================================================================
# LLM Client Classes
# ============================================================================

class LLMClientBase:
    """Base class for LLM API clients."""

    def complete(self, prompt: str) -> str:
        raise NotImplementedError


class OpenAIClient(LLMClientBase):
    """OpenAI-compatible API client."""

    def __init__(self, api_key: str, api_base: str, model: str, temperature: float):
        self.api_key = api_key
        self.api_base = api_base
        self.model = model
        self.temperature = temperature

    def complete(self, prompt: str) -> str:
        import openai
        client = openai.OpenAI(api_key=self.api_key, base_url=self.api_base)
        response = client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": "你是一个专业的临床事件分析专家。"},
                {"role": "user", "content": prompt}
            ],
            temperature=self.temperature,
        )
        return response.choices[0].message.content


class DeepSeekClient(LLMClientBase):
    """DeepSeek API client."""

    def __init__(self, api_key: str, model: str, temperature: float):
        self.api_key = api_key
        self.model = model
        self.temperature = temperature

    def complete(self, prompt: str) -> str:
        import openai
        client = openai.OpenAI(api_key=self.api_key, base_url="https://api.deepseek.com/v1")
        response = client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": "你是一个专业的临床事件分析专家。"},
                {"role": "user", "content": prompt}
            ],
            temperature=self.temperature,
        )
        return response.choices[0].message.content


class MockLLMClient(LLMClientBase):
    """Mock LLM client for testing."""

    def complete(self, prompt: str) -> str:
        if "拓扑图统计信息" in prompt:
            return json.dumps({
                "overall_structure": "该拓扑图包含多条相对独立的临床事件链，结构较为清晰。",
                "event_distribution": "以症状事件为主（5个），检查事件次之（4个），诊断事件2个，治疗事件3个。",
                "key_paths": "主要路径为：症状（头晕、心悸）→ 检查（心电图、血常规）→ 诊断（心律失常）→ 治疗（胺碘酮）",
                "notable_features": "整体结构完整，未发现明显的结构异常。"
            }, ensure_ascii=False)
        elif "异常检测结果摘要" in prompt:
            return json.dumps([
                {
                    "anomaly_type": "cycle",
                    "summary": "未检测到环状结构异常，拓扑图整体逻辑通顺。",
                    "clinical_significance": "无环状矛盾，临床事件发展符合线性逻辑。",
                    "possible_causes": ["无"],
                    "recommendations": ["继续保持"]
                },
                {
                    "anomaly_type": "isolated_node",
                    "summary": "发现2个孤立节点，分别为护理记录和体温记录。",
                    "clinical_significance": "这些记录属于日常观察，与主诊断流程关联度较低，可能是正常表现。",
                    "possible_causes": ["护理记录本就相对独立", "生命体征记录与诊断流程关联不强"],
                    "recommendations": ["核实是否为正常变异", "如发现异常关联缺失可进一步追踪"]
                },
                {
                    "anomaly_type": "long_path",
                    "summary": "未检测到异常长的临床事件路径。",
                    "clinical_significance": "各诊疗环节衔接正常。",
                    "possible_causes": ["无"],
                    "recommendations": ["继续保持"]
                },
                {
                    "anomaly_type": "anomalous_relation",
                    "summary": "发现1处反常关系：检查结果与诊断之间标注为OPPOSES（矛盾）关系。",
                    "clinical_significance": "检查结果与诊断存在矛盾，提示可能存在诊断不明确或检查结果解读问题。",
                    "possible_causes": ["检查结果阴性但仍作为诊断依据", "诊断基于其他未记录的信息", "关系抽取错误"],
                    "recommendations": ["核对检查报告原始内容", "确认诊断依据是否充分", "如存在误标可修正关系类型"]
                }
            ], ensure_ascii=False)
        else:
            return "这是一份临床事件拓扑图分析报告，整体结构正常。"


# ============================================================================
# Narrative Generator Class
# ============================================================================

class NarrativeGenerator:
    """LLM-based Narrative Analysis Generator for Clinical Event Topology.

    Generates readable narrative reports from topology graphs and anomaly
    detection results, targeting different audiences.

    Example:
        generator = NarrativeGenerator()
        report = generator.generate_full_report(
            graph_builder=builder,
            anomaly_reporter=reporter,
            audience="质控科"
        )
        print(report.overall_assessment)
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        api_base: Optional[str] = None,
        model: Optional[str] = None,
        temperature: float = LLM_TEMPERATURE,
        mock_mode: bool = False,
    ):
        """Initialize Narrative Generator.

        Args:
            api_key: API key for LLM service. If not provided, reads from config.
            api_base: API base URL. If not provided, reads from config.
            model: Model name. If not provided, reads from config.
            temperature: LLM temperature for generation.
            mock_mode: If True, use mock LLM client for testing.
        """
        self.logger = logger
        self.temperature = temperature
        self.mock_mode = mock_mode

        if mock_mode:
            self.llm_client = MockLLMClient()
        else:
            api_key = api_key or OPENAI_API_KEY or DEEPSEEK_API_KEY
            if not api_key:
                self.logger.warning("No API key provided, using mock mode")
                self.llm_client = MockLLMClient()
            elif DEEPSEEK_API_KEY and DEEPSEEK_API_KEY in api_key:
                self.llm_client = DeepSeekClient(
                    api_key=DEEPSEEK_API_KEY,
                    model=model or "deepseek-chat",
                    temperature=temperature
                )
            else:
                self.llm_client = OpenAIClient(
                    api_key=api_key,
                    api_base=api_base or OPENAI_API_BASE,
                    model=model or MODEL_NAME,
                    temperature=temperature
                )

    def _build_graph_context(self, builder: TopologyBuilder) -> Dict[str, Any]:
        """Build context dictionary for graph analysis.

        Args:
            builder: TopologyBuilder instance

        Returns:
            Context dictionary with graph statistics
        """
        graph_dict = builder.to_dict()

        # Count event types
        event_type_counts: Dict[str, int] = {}
        for node in graph_dict["nodes"]:
            et = node.get("event_type", "OTHER")
            event_type_counts[et] = event_type_counts.get(et, 0) + 1

        # Count relation types
        relation_type_counts: Dict[str, int] = {}
        for edge in graph_dict["edges"]:
            rt = edge.get("relation_type", "UNKNOWN")
            relation_type_counts[rt] = relation_type_counts.get(rt, 0) + 1

        # Build node details
        node_details = []
        for node in graph_dict["nodes"]:
            node_details.append(
                f"- {node['id']}: {node.get('name', 'Unknown')} "
                f"({node.get('event_type', 'UNKNOWN')})"
            )

        # Build edge details
        edge_details = []
        for edge in graph_dict["edges"]:
            edge_details.append(
                f"- {edge['source_id']} --[{edge.get('relation_type', 'UNKNOWN')}]--> "
                f"{edge['target_id']}"
            )

        return {
            "node_count": graph_dict["metadata"]["node_count"],
            "edge_count": graph_dict["metadata"]["edge_count"],
            "event_type_counts": event_type_counts,
            "relation_type_counts": relation_type_counts,
            "node_details": "\n".join(node_details) if node_details else "无节点",
            "edge_details": "\n".join(edge_details) if edge_details else "无关系边"
        }

    def _build_anomaly_context(
        self,
        reporter: AnomalyReporter,
        graph_context: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Build context dictionary for anomaly analysis.

        Args:
            reporter: AnomalyReporter instance
            graph_context: Graph context from _build_graph_context

        Returns:
            Context dictionary with anomaly statistics
        """
        if reporter._report is None:
            reporter.generate_full_report()

        anomalies = reporter._report.aggregated_anomalies

        # Count by type
        cycle_count = sum(1 for a in anomalies if a.anomaly_type == "cycle")
        isolated_count = sum(1 for a in anomalies if a.anomaly_type == "isolated_node")
        long_path_count = sum(1 for a in anomalies if a.anomaly_type == "long_path")
        anomalous_count = sum(1 for a in anomalies if a.anomaly_type == "anomalous_relation")

        # Build anomaly details
        anomaly_details = []
        for a in anomalies:
            anomaly_details.append(
                f"- [{a.anomaly_type}] {a.description} (严重程度: {a.severity:.2f})"
            )

        # Build graph context summary
        graph_summary = (
            f"拓扑图包含 {graph_context['node_count']} 个事件节点和 "
            f"{graph_context['edge_count']} 条关系边。"
        )

        return {
            "cycle_count": cycle_count,
            "isolated_count": isolated_count,
            "long_path_count": long_path_count,
            "anomalous_relation_count": anomalous_count,
            "overall_severity": reporter._report.overall_severity,
            "anomaly_details": "\n".join(anomaly_details) if anomaly_details else "无异常检测结果",
            "graph_context": graph_summary
        }

    def generate_graph_narrative(self, builder: TopologyBuilder) -> GraphNarrative:
        """Generate narrative description of the topology graph structure.

        Args:
            builder: TopologyBuilder instance

        Returns:
            GraphNarrative object with narrative descriptions
        """
        self.logger.info("Generating graph narrative")

        context = self._build_graph_context(builder)

        # Format event type counts
        event_type_counts_str = "\n".join(
            f"  - {et}: {count} 个"
            for et, count in context["event_type_counts"].items()
        )
        if not event_type_counts_str:
            event_type_counts_str = "  无事件"

        # Format relation type counts
        relation_type_counts_str = "\n".join(
            f"  - {rt}: {count} 条"
            for rt, count in context["relation_type_counts"].items()
        )
        if not relation_type_counts_str:
            relation_type_counts_str = "  无关系"

        prompt = GRAPH_NARRATIVE_PROMPT.format(
            node_count=context["node_count"],
            edge_count=context["edge_count"],
            event_type_counts=event_type_counts_str,
            relation_type_counts=relation_type_counts_str,
            node_details=context["node_details"],
            edge_details=context["edge_details"]
        )

        try:
            response = self.llm_client.complete(prompt)
            # Try to parse as JSON
            result = json.loads(response)
            narrative = GraphNarrative(
                overall_structure=result.get("overall_structure", ""),
                event_distribution=result.get("event_distribution", ""),
                key_paths=result.get("key_paths", ""),
                notable_features=result.get("notable_features", "")
            )
        except (json.JSONDecodeError, KeyError):
            # If JSON parsing fails, treat as plain text
            self.logger.warning("Failed to parse LLM response as JSON, using raw text")
            narrative = GraphNarrative(
                overall_structure=response,
                event_distribution=event_type_counts_str,
                key_paths="",
                notable_features=""
            )

        self.logger.info("Graph narrative generated successfully")
        return narrative

    def generate_anomaly_narrative(
        self,
        reporter: AnomalyReporter,
        builder: TopologyBuilder
    ) -> List[AnomalyNarrative]:
        """Generate narrative explanations for detected anomalies.

        Args:
            reporter: AnomalyReporter instance
            builder: TopologyBuilder instance (for context)

        Returns:
            List of AnomalyNarrative objects
        """
        self.logger.info("Generating anomaly narratives")

        graph_context = self._build_graph_context(builder)
        context = self._build_anomaly_context(reporter, graph_context)

        prompt = ANOMALY_NARRATIVE_PROMPT.format(
            cycle_count=context["cycle_count"],
            isolated_count=context["isolated_count"],
            long_path_count=context["long_path_count"],
            anomalous_relation_count=context["anomalous_relation_count"],
            overall_severity=context["overall_severity"],
            anomaly_details=context["anomaly_details"],
            graph_context=context["graph_context"]
        )

        try:
            response = self.llm_client.complete(prompt)
            result = json.loads(response)

            narratives = []
            for item in result:
                narrative = AnomalyNarrative(
                    anomaly_type=item.get("anomaly_type", "unknown"),
                    summary=item.get("summary", ""),
                    clinical_significance=item.get("clinical_significance", ""),
                    possible_causes=item.get("possible_causes", []),
                    recommendations=item.get("recommendations", [])
                )
                narratives.append(narrative)

        except (json.JSONDecodeError, KeyError):
            self.logger.warning("Failed to parse LLM response as JSON")
            narratives = [
                AnomalyNarrative(
                    anomaly_type="unknown",
                    summary="无法生成异常叙述",
                    clinical_significance="",
                    possible_causes=["LLM响应解析失败"],
                    recommendations=["检查LLM服务是否正常"]
                )
            ]

        self.logger.info(f"Generated {len(narratives)} anomaly narratives")
        return narratives

    def generate_for_audience(
        self,
        builder: TopologyBuilder,
        reporter: AnomalyReporter,
        audience: str = "质控科"
    ) -> str:
        """Generate audience-specific narrative report.

        Args:
            builder: TopologyBuilder instance
            reporter: AnomalyReporter instance
            audience: Target audience ("质控科", "信息科", "临床医生", "科室主任")

        Returns:
            Narrative report string
        """
        self.logger.info(f"Generating narrative for audience: {audience}")

        if audience not in AUDIENCE_PROFILES:
            self.logger.warning(f"Unknown audience '{audience}', using default profile")
            audience = "质控科"

        profile = AUDIENCE_PROFILES[audience]

        # Build context
        graph_context = self._build_graph_context(builder)
        anomaly_context = self._build_anomaly_context(reporter, graph_context)

        # Format graph summary
        graph_summary = (
            f"本次分析涵盖 {graph_context['node_count']} 个临床事件节点和 "
            f"{graph_context['edge_count']} 条关系边，"
            f"涉及 {len(graph_context['event_type_counts'])} 种事件类型。"
        )

        # Format anomaly summary
        anomaly_summary = (
            f"共检测到 {reporter._report.total_anomalies} 个异常："
            f"环状结构异常 {anomaly_context['cycle_count']} 个、"
            f"孤立节点异常 {anomaly_context['isolated_count']} 个、"
            f"过长路径异常 {anomaly_context['long_path_count']} 个、"
            f"反常关系异常 {anomaly_context['anomalous_relation_count']} 个。"
            f"整体严重程度评分为 {anomaly_context['overall_severity']:.2f}。"
        )

        prompt = AUDIENCE_SPECIFIC_PROMPT.format(
            audience=audience,
            audience_description=profile["description"],
            graph_summary=graph_summary,
            anomaly_summary=anomaly_summary,
            level_guidance=profile["level_guidance"]
        )

        try:
            response = self.llm_client.complete(prompt)
        except Exception as e:
            self.logger.error(f"LLM call failed: {e}")
            response = (
                f"【{audience}分析报告】（自动生成失败，请人工审核）\n\n"
                f"{graph_summary}\n\n{anomaly_summary}\n\n"
                f"请关注以下重点：\n{profile['focus']}"
            )

        self.logger.info(f"Narrative for {audience} generated successfully")
        return response

    def generate_full_report(
        self,
        builder: TopologyBuilder,
        reporter: AnomalyReporter,
        audience: str = "质控科"
    ) -> FullNarrativeReport:
        """Generate complete narrative analysis report.

        Args:
            builder: TopologyBuilder instance
            reporter: AnomalyReporter instance
            audience: Target audience for the report

        Returns:
            FullNarrativeReport object
        """
        self.logger.info(f"Generating full narrative report for {audience}")

        # Generate graph narrative
        graph_narrative = self.generate_graph_narrative(builder)

        # Generate anomaly narratives
        anomaly_narratives = self.generate_anomaly_narrative(reporter, builder)

        # Generate audience-specific overall assessment
        overall_assessment = self.generate_for_audience(builder, reporter, audience)

        # Determine priority items
        priority_items = []
        if reporter._report is None:
            reporter.generate_full_report()

        for a in reporter._report.aggregated_anomalies:
            if a.severity >= 0.7:
                priority_items.append(f"高优先级：{a.description}")

        # Limit to top 5 priority items
        priority_items = priority_items[:5]

        report = FullNarrativeReport(
            graph_narrative=graph_narrative,
            anomaly_narratives=anomaly_narratives,
            overall_assessment=overall_assessment,
            priority_items=priority_items,
            audience=audience
        )

        self.logger.info("Full narrative report generated successfully")
        return report

    def to_dict(self, report: FullNarrativeReport) -> Dict[str, Any]:
        """Export report as dictionary.

        Args:
            report: FullNarrativeReport instance

        Returns:
            Dictionary representation
        """
        return report.to_dict()

    def to_json(self, report: FullNarrativeReport, filepath: str = None) -> str:
        """Export report as JSON string.

        Args:
            report: FullNarrativeReport instance
            filepath: Optional path to write JSON file

        Returns:
            JSON string
        """
        json_str = json.dumps(report.to_dict(), ensure_ascii=False, indent=2)

        if filepath:
            with open(filepath, "w", encoding="utf-8") as f:
                f.write(json_str)
            self.logger.info(f"Report written to {filepath}")

        return json_str
