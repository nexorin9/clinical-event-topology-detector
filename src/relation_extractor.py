"""LLM Relation Extractor Module - Clinical Event Topology Detector.

Extracts relations between clinical events from EMR text using LLM API.
Supports temporal/causal relation extraction, relation completion, deduplication, and caching.
"""
import json
import hashlib
import logging
from pathlib import Path
from typing import List, Dict, Optional, Any, Set
from dataclasses import dataclass, field

from src.config import (
    setup_logger,
    OPENAI_API_KEY,
    DEEPSEEK_API_KEY,
    OPENAI_API_BASE,
    MODEL_NAME,
    LLM_TEMPERATURE,
    CACHE_DIR,
    CACHE_EXPIRATION_HOURS,
    MAX_RETRIES,
    LLM_TIMEOUT_SECONDS,
)
from src.models import ClinicalEvent, EventRelation, RelationType, EventType

logger = setup_logger(__name__)


# ============================================================================
# Prompt Templates
# ============================================================================

RELATION_EXTRACTION_PROMPT = """你是一个临床事件关系抽取专家。你的任务是从电子病历文本中提取临床事件之间的关系。

## 关系类型定义
- BEFORE：时序关系，表示某事件发生在另一事件之前
- AFTER：时序关系，表示某事件发生在另一事件之后
- CAUSAL：因果关系，表示某事件导致另一事件的发生
- RESULT：结果关系，表示某事件是另一事件的结果
- CONTAINS：包含关系，表示某事件包含或伴随另一事件
- SUPPORTS：支持关系，表示某事件支持或验证另一事件
- OPPOSES：反对关系，表示某事件与另一事件相矛盾

## 事件节点列表
以下是从病历中提取的临床事件节点：

{events_list}

## 输出格式要求
请以JSON数组格式输出，数组中每个元素包含以下字段：
- source_id: 源事件ID（来自上述列表）
- target_id: 目标事件ID（来自上述列表）
- relation_type: 关系类型（必须是上述枚举值之一：BEFORE, AFTER, CAUSAL, RESULT, CONTAINS, SUPPORTS, OPPOSES）
- strength: 关系强度（0-1之间的浮点数）
- evidence_text: 原始文本依据，说明为什么存在这种关系

## Few-Shot 示例

输入事件列表：
[
  {"id": "evt_0001", "event_type": "SYMPTOM", "name": "头晕", "time": "1月余前"},
  {"id": "evt_0002", "event_type": "EXAM", "name": "心电图", "time": null},
  {"id": "evt_0003", "event_type": "DIAGNOSIS", "name": "心律失常", "time": null}
]

输入文本：
患者1月余前无明显诱因出现头晕，伴心悸。门诊心电图检查示窦性心律。心律失常诊断明确。

输出：
[
  {"source_id": "evt_0001", "target_id": "evt_0002", "relation_type": "BEFORE", "strength": 0.95, "evidence_text": "患者1月余前出现头晕，门诊进行心电图检查"},
  {"source_id": "evt_0002", "target_id": "evt_0003", "relation_type": "CAUSAL", "strength": 0.90, "evidence_text": "心电图检查结果支持心律失常诊断"},
  {"source_id": "evt_0001", "target_id": "evt_0003", "relation_type": "CAUSAL", "strength": 0.85, "evidence_text": "头晕症状导致心律失常诊断"}
]

输入事件列表：
[
  {"id": "evt_0001", "event_type": "SYMPTOM", "name": "发热", "time": "3天前"},
  {"id": "evt_0002", "event_type": "EXAM", "name": "血常规", "time": "入院时"},
  {"id": "evt_0003", "event_type": "DIAGNOSIS", "name": "肺炎", "time": "入院后"}
]

输入文本：
患者3天前出现发热，伴咳嗽咳痰。入院后查血常规示白细胞升高。胸部CT示左肺炎症。

输出：
[
  {"source_id": "evt_0001", "target_id": "evt_0002", "relation_type": "BEFORE", "strength": 0.95, "evidence_text": "3天前发热，入院后查血常规"},
  {"source_id": "evt_0002", "target_id": "evt_0003", "relation_type": "CAUSAL", "strength": 0.90, "evidence_text": "血常规示白细胞升高，CT示肺炎"},
  {"source_id": "evt_0001", "target_id": "evt_0003", "relation_type": "CAUSAL", "strength": 0.85, "evidence_text": "发热症状及检查结果支持肺炎诊断"}
]

## 实际抽取任务

请分析以下病历文本和事件列表，提取所有临床事件之间的关系：

病历文本：
{emr_text}

事件列表：
{events_list}

请以JSON数组格式输出："""


RELATION_COMPLETION_PROMPT = """你是一个临床事件关系推理专家。你的任务是基于已有事件节点，补充它们之间可能存在的隐含关系。

## 关系类型定义
- BEFORE：时序关系，表示某事件发生在另一事件之前
- AFTER：时序关系，表示某事件发生在另一事件之后
- CAUSAL：因果关系，表示某事件导致另一事件的发生
- RESULT：结果关系，表示某事件是另一事件的结果
- CONTAINS：包含关系，表示某事件包含或伴随另一事件
- SUPPORTS：支持关系，表示某事件支持或验证另一事件
- OPPOSES：反对关系，表示某事件与另一事件相矛盾

## 已有事件列表
以下是从病历中提取的临床事件节点：

{events_list}

## 已有关系列表
以下是从病历文本中直接抽取的关系：

{existing_relations}

## 任务
请基于事件类型和临床逻辑，推理补充事件之间可能存在的隐含关系。
重点关注：
1. 症状到检查的时序关系（如：头晕 -> 心电图）
2. 检查到诊断的因果/支持关系（如：心电图异常 -> 心律失常诊断）
3. 诊断到治疗的因果关系（如：诊断 -> 用药）
4. 治疗后的症状改善（治疗 -> 症状好转）

## 输出格式要求
请以JSON数组格式输出，数组中每个元素包含以下字段：
- source_id: 源事件ID
- target_id: 目标事件ID
- relation_type: 关系类型
- strength: 关系强度（0-1之间，推理关系通常强度较低）
- evidence_text: 推理依据（说明临床逻辑）

请只输出推理出的新关系，不要重复已有的关系："""


# ============================================================================
# Data Classes
# ============================================================================

@dataclass
class ExtractionResult:
    """Result of relation extraction from EMR text and event nodes."""
    relations: List[EventRelation]
    raw_llm_response: Optional[str] = None
    cached: bool = False

    def to_dict(self) -> Dict:
        return {
            "relations": [r.to_dict() for r in self.relations],
            "raw_llm_response": self.raw_llm_response,
            "cached": self.cached,
        }


@dataclass
class CompletionResult:
    """Result of relation completion (inferring implicit relations)."""
    inferred_relations: List[EventRelation]
    total_inferred: int = 0

    def to_dict(self) -> Dict:
        return {
            "inferred_relations": [r.to_dict() for r in self.inferred_relations],
            "total_inferred": self.total_inferred,
        }


@dataclass
class BatchRelationResult:
    """Result of batch relation extraction from entire EMR."""
    extracted_relations: List[EventRelation] = field(default_factory=list)
    completed_relations: List[EventRelation] = field(default_factory=list)
    all_relations: List[EventRelation] = field(default_factory=list)
    deduplicated_count: int = 0

    def to_dict(self) -> Dict:
        return {
            "extracted_relations": [r.to_dict() for r in self.extracted_relations],
            "completed_relations": [r.to_dict() for r in self.completed_relations],
            "all_relations": [r.to_dict() for r in self.all_relations],
            "deduplicated_count": self.deduplicated_count,
        }


# ============================================================================
# LLM Client Classes
# ============================================================================

class LLMClientBase:
    """Base class for LLM API clients."""

    def __init__(self, api_key: str, api_base: str, model: str, temperature: float):
        self.api_key = api_key
        self.api_base = api_base
        self.model = model
        self.temperature = temperature

    def complete(self, prompt: str) -> str:
        """Generate completion from prompt. Must be implemented by subclasses."""
        raise NotImplementedError


class OpenAIClient(LLMClientBase):
    """OpenAI-compatible API client with timeout and retry support."""

    def complete(self, prompt: str) -> str:
        """Call OpenAI-compatible API for completion with timeout and retry."""
        import openai
        from openai import APIError, RateLimitError, Timeout as OpenAITimeout

        client = openai.OpenAI(
            api_key=self.api_key,
            base_url=self.api_base,
            timeout=LLM_TIMEOUT_SECONDS,
        )

        last_error = None
        for attempt in range(MAX_RETRIES):
            try:
                response = client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": "你是一个专业的临床事件关系抽取专家。"},
                        {"role": "user", "content": prompt}
                    ],
                    temperature=self.temperature,
                )
                RelationExtractor.api_call_count += 1
                return response.choices[0].message.content
            except (APIError, RateLimitError, OpenAITimeout, TimeoutError) as e:
                last_error = e
                logger.warning(f"API call failed (attempt {attempt + 1}/{MAX_RETRIES}): {e}")
                if attempt < MAX_RETRIES - 1:
                    import time
                    time.sleep(2 ** attempt)  # Exponential backoff
                continue

        raise RuntimeError(f"API call failed after {MAX_RETRIES} attempts: {last_error}")


class DeepSeekClient(LLMClientBase):
    """DeepSeek API client with timeout and retry support."""

    def complete(self, prompt: str) -> str:
        """Call DeepSeek API for completion with timeout and retry."""
        import openai
        from openai import APIError, RateLimitError, Timeout as OpenAITimeout

        client = openai.OpenAI(
            api_key=self.api_key,
            base_url="https://api.deepseek.com/v1",
            timeout=LLM_TIMEOUT_SECONDS,
        )

        last_error = None
        for attempt in range(MAX_RETRIES):
            try:
                response = client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": "你是一个专业的临床事件关系抽取专家。"},
                        {"role": "user", "content": prompt}
                    ],
                    temperature=self.temperature,
                )
                RelationExtractor.api_call_count += 1
                return response.choices[0].message.content
            except (APIError, RateLimitError, OpenAITimeout, TimeoutError) as e:
                last_error = e
                logger.warning(f"DeepSeek API call failed (attempt {attempt + 1}/{MAX_RETRIES}): {e}")
                if attempt < MAX_RETRIES - 1:
                    import time
                    time.sleep(2 ** attempt)  # Exponential backoff
                continue

        raise RuntimeError(f"DeepSeek API call failed after {MAX_RETRIES} attempts: {last_error}")


class MockLLMClient(LLMClientBase):
    """Mock LLM client for testing without API calls."""

    def complete(self, prompt: str) -> str:
        """Return mock response based on prompt content."""
        # Increment API counter for mock calls too (for accurate tracking)
        RelationExtractor.api_call_count += 1
        # Check if this is a completion prompt (inferring implicit relations)
        if "推理补充事件之间可能存在的隐含关系" in prompt or "推理依据" in prompt:
            return self._mock_completion_response(prompt)
        return self._mock_extraction_response(prompt)

    def _mock_extraction_response(self, prompt: str) -> str:
        """Generate mock extraction response."""
        # Extract event IDs from prompt to generate appropriate relations
        events = []
        if '"id":' in prompt:
            import re
            id_matches = re.findall(r'"id":\s*"([^"]+)"', prompt)
            type_matches = re.findall(r'"event_type":\s*"([^"]+)"', prompt)
            name_matches = re.findall(r'"name":\s*"([^"]+)"', prompt)

            for i, id_val in enumerate(id_matches[:6]):  # Limit to first 6 events
                evt_type = type_matches[i] if i < len(type_matches) else "OTHER"
                evt_name = name_matches[i] if i < len(name_matches) else f"事件{i+1}"
                events.append({"id": id_val, "type": evt_type, "name": evt_name})

        if len(events) < 2:
            return "[]"

        # Generate mock relations based on event types
        relations = []

        # Symptom -> Exam (BEFORE)
        for i, evt in enumerate(events):
            if evt["type"] == "SYMPTOM" and i + 1 < len(events):
                next_evt = events[i + 1]
                relations.append({
                    "source_id": evt["id"],
                    "target_id": next_evt["id"],
                    "relation_type": "BEFORE",
                    "strength": 0.90,
                    "evidence_text": f"{evt['name']}发生于{next_evt['name']}之前"
                })
                break

        # Exam -> Diagnosis (CAUSAL/SUPPORTS)
        for i, evt in enumerate(events):
            if evt["type"] == "EXAM" and i + 1 < len(events):
                next_evt = events[i + 1]
                if next_evt["type"] == "DIAGNOSIS":
                    relations.append({
                        "source_id": evt["id"],
                        "target_id": next_evt["id"],
                        "relation_type": "SUPPORTS",
                        "strength": 0.85,
                        "evidence_text": f"{evt['name']}结果支持{next_evt['name']}诊断"
                    })
                    break

        # Diagnosis -> Treatment (CAUSAL)
        for i, evt in enumerate(events):
            if evt["type"] == "DIAGNOSIS" and i + 1 < len(events):
                next_evt = events[i + 1]
                if next_evt["type"] == "TREATMENT":
                    relations.append({
                        "source_id": evt["id"],
                        "target_id": next_evt["id"],
                        "relation_type": "CAUSAL",
                        "strength": 0.95,
                        "evidence_text": f"{evt['name']}诊断后进行{next_evt['name']}"
                    })
                    break

        return json.dumps(relations, ensure_ascii=False)

    def _mock_completion_response(self, prompt: str) -> str:
        """Generate mock completion response for implicit relation inference."""
        # Extract existing relation IDs to avoid duplication
        existing_pairs = set()
        import re
        for match in re.finditer(r'"source_id":\s*"([^"]+)",\s*"target_id":\s*"([^"]+)"', prompt):
            existing_pairs.add((match.group(1), match.group(2)))

        # Find event IDs for completion
        id_matches = re.findall(r'"id":\s*"([^"]+)"', prompt)
        type_matches = re.findall(r'"event_type":\s*"([^"]+)"', prompt)
        name_matches = re.findall(r'"name":\s*"([^"]+)"', prompt)

        events = []
        for i, id_val in enumerate(id_matches[:10]):
            evt_type = type_matches[i] if i < len(type_matches) else "OTHER"
            evt_name = name_matches[i] if i < len(name_matches) else f"事件{i+1}"
            events.append({"id": id_val, "type": evt_type, "name": evt_name})

        inferred = []

        # Infer Treatment -> Symptom improvement (RESULT)
        treatment_id = None
        symptom_id = None
        for evt in events:
            if evt["type"] == "TREATMENT":
                treatment_id = evt["id"]
            if "好转" in evt["name"] or "改善" in evt["name"] or "缓解" in evt["name"]:
                symptom_id = evt["id"]

        if treatment_id and symptom_id and (treatment_id, symptom_id) not in existing_pairs:
            inferred.append({
                "source_id": treatment_id,
                "target_id": symptom_id,
                "relation_type": "RESULT",
                "strength": 0.75,
                "evidence_text": "治疗后症状改善，符合治疗效果预期"
            })

        return json.dumps(inferred, ensure_ascii=False)


# ============================================================================
# Relation Extractor Class
# ============================================================================

class RelationExtractor:
    """LLM-based Clinical Relation Extractor.

    Extracts relations between clinical events from EMR text using LLM API.
    Supports temporal/causal relation extraction, relation completion, deduplication, and caching.

    Example:
        extractor = RelationExtractor()
        events = [...]  # List of ClinicalEvent objects
        result = extractor.extract_relations(emr_text, events)
        completed = extractor.complete_relations(events, result.relations)
    """

    # Class-level API call counter for performance tracking
    api_call_count: int = 0

    # Class-level reset for testing
    @classmethod
    def reset_api_count(cls) -> None:
        """Reset the API call counter."""
        cls.api_call_count = 0

    @classmethod
    def get_api_count(cls) -> int:
        """Get the current API call count."""
        return cls.api_call_count

    def __init__(
        self,
        api_key: Optional[str] = None,
        api_base: Optional[str] = None,
        model: Optional[str] = None,
        temperature: float = LLM_TEMPERATURE,
        use_cache: bool = True,
        mock_mode: bool = False,
    ):
        """Initialize Relation Extractor.

        Args:
            api_key: API key for LLM service. If not provided, reads from config.
            api_base: API base URL. If not provided, reads from config.
            model: Model name. If not provided, reads from config.
            temperature: LLM temperature for generation.
            use_cache: Whether to use caching for extraction results.
            mock_mode: If True, use mock LLM client for testing.
        """
        self.logger = logger
        self.use_cache = use_cache
        self.temperature = temperature

        # Determine which API key to use
        actual_api_key = api_key or DEEPSEEK_API_KEY or OPENAI_API_KEY
        actual_api_base = api_base or OPENAI_API_BASE
        actual_model = model or MODEL_NAME

        # Initialize LLM client
        if mock_mode or not actual_api_key:
            self.llm_client = MockLLMClient(
                api_key="mock",
                api_base="mock",
                model="mock",
                temperature=temperature,
            )
            self.logger.info("Using MockLLMClient (no API key or mock_mode=True)")
        elif "deepseek" in actual_api_base.lower() or "deepseek" in actual_model.lower():
            self.llm_client = DeepSeekClient(
                api_key=actual_api_key,
                api_base=actual_api_base,
                model=actual_model,
                temperature=temperature,
            )
            self.logger.info(f"Using DeepSeekClient: {actual_model}")
        else:
            self.llm_client = OpenAIClient(
                api_key=actual_api_key,
                api_base=actual_api_base,
                model=actual_model,
                temperature=temperature,
            )
            self.logger.info(f"Using OpenAIClient: {actual_model}")

        # Setup cache
        self.cache_dir = CACHE_DIR / "relation_extractor"
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _get_cache_path(self, text_hash: str) -> Path:
        """Get cache file path for given text hash."""
        return self.cache_dir / f"{text_hash}.json"

    def _get_text_hash(self, text: str, events_hash: str = "") -> str:
        """Generate hash for text content and events."""
        content = f"{events_hash}:{text[:1000]}"  # Limit text length for hash
        return hashlib.md5(content.encode("utf-8")).hexdigest()

    def _get_events_hash(self, events: List[ClinicalEvent]) -> str:
        """Generate hash for event list."""
        event_strs = [f"{e.id}:{e.event_type.value}:{e.name}" for e in events]
        return hashlib.md5(":".join(event_strs).encode("utf-8")).hexdigest()

    def _load_from_cache(self, text_hash: str) -> Optional[List[Dict]]:
        """Load extraction result from cache with expiration check."""
        cache_path = self._get_cache_path(text_hash)
        if cache_path.exists():
            # Check cache expiration
            import time
            cache_age_hours = (time.time() - cache_path.stat().st_mtime) / 3600
            if cache_age_hours > CACHE_EXPIRATION_HOURS:
                self.logger.debug(f"Cache expired (age: {cache_age_hours:.1f}h): {cache_path.name}")
                return None
            try:
                with open(cache_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                self.logger.debug(f"Cache hit: {cache_path.name}")
                return data
            except (json.JSONDecodeError, IOError) as e:
                self.logger.warning(f"Failed to load cache: {e}")
        return None

    def _save_to_cache(self, text_hash: str, relations_data: List[Dict]) -> None:
        """Save extraction result to cache."""
        if not self.use_cache:
            return
        cache_path = self._get_cache_path(text_hash)
        try:
            with open(cache_path, "w", encoding="utf-8") as f:
                json.dump(relations_data, f, ensure_ascii=False, indent=2)
            self.logger.debug(f"Cached result: {cache_path.name}")
        except IOError as e:
            self.logger.warning(f"Failed to save cache: {e}")

    def _format_events_list(self, events: List[ClinicalEvent]) -> str:
        """Format events list for prompt."""
        events_data = []
        for e in events:
            events_data.append({
                "id": e.id,
                "event_type": e.event_type.value,
                "name": e.name,
                "time": e.time
            })
        return json.dumps(events_data, ensure_ascii=False, indent=2)

    def _format_relations_list(self, relations: List[EventRelation]) -> str:
        """Format existing relations list for completion prompt."""
        relations_data = []
        for r in relations:
            relations_data.append({
                "source_id": r.source_id,
                "target_id": r.target_id,
                "relation_type": r.relation_type.value,
                "strength": r.strength,
                "evidence_text": r.evidence_text
            })
        return json.dumps(relations_data, ensure_ascii=False, indent=2)

    def _parse_llm_response(
        self,
        response: str,
        existing_events: List[ClinicalEvent],
    ) -> List[EventRelation]:
        """Parse LLM response into EventRelation objects.

        Args:
            response: Raw LLM response text
            existing_events: List of existing ClinicalEvent objects for validation

        Returns:
            List of EventRelation objects
        """
        relations = []
        event_ids = {e.id for e in existing_events}

        # Clean response - remove markdown code blocks if present
        response = response.strip()
        if response.startswith("```"):
            lines = response.split("\n")
            lines = [l for l in lines if not l.startswith("```") and not l.startswith("json")]
            response = "\n".join(lines).strip()

        # Try to parse as JSON
        try:
            data = json.loads(response)
        except json.JSONDecodeError:
            self.logger.warning(f"Failed to parse LLM response as JSON: {response[:100]}...")
            return relations

        # Handle both list and dict responses
        if isinstance(data, dict):
            data = [data]
        elif not isinstance(data, list):
            self.logger.warning(f"Unexpected LLM response format: {type(data)}")
            return relations

        # Create event lookup
        event_lookup = {e.id: e for e in existing_events}

        # Convert to EventRelation objects
        for i, item in enumerate(data):
            try:
                source_id = item.get("source_id", "")
                target_id = item.get("target_id", "")

                # Validate that event IDs exist
                if source_id not in event_ids or target_id not in event_ids:
                    self.logger.warning(
                        f"Skipping relation with invalid event IDs: {source_id} -> {target_id}"
                    )
                    continue

                relation_type_str = item.get("relation_type", "OTHER").upper().strip()
                # Map common variations
                type_mapping = {
                    "BEFORE": RelationType.BEFORE,
                    "AFTER": RelationType.AFTER,
                    "CAUSAL": RelationType.CAUSAL,
                    "CAUSE": RelationType.CAUSAL,
                    "RESULT": RelationType.RESULT,
                    "CONTAINS": RelationType.CONTAINS,
                    "SUPPORTS": RelationType.SUPPORTS,
                    "OPPOSES": RelationType.OPPOSES,
                    "CONTRADICTS": RelationType.OPPOSES,
                }
                relation_type = type_mapping.get(relation_type_str, RelationType.CAUSAL)

                relation = EventRelation(
                    id=f"rel_{i+1:04d}",
                    source_id=source_id,
                    target_id=target_id,
                    relation_type=relation_type,
                    strength=float(item.get("strength", 0.5)),
                    evidence_text=item.get("evidence_text"),
                )
                relations.append(relation)
            except (KeyError, ValueError) as e:
                self.logger.warning(f"Failed to parse relation item: {e}, item: {item}")
                continue

        return relations

    def _deduplicate_relations(
        self,
        relations: List[EventRelation],
    ) -> tuple[List[EventRelation], int]:
        """Deduplicate relations based on source_id, target_id, and relation_type.

        Args:
            relations: List of relations to deduplicate

        Returns:
            Tuple of (deduplicated relations, number of duplicates removed)
        """
        if not relations:
            return [], 0

        seen: Dict[tuple, EventRelation] = {}
        duplicates = 0

        for relation in relations:
            key = (relation.source_id, relation.target_id, relation.relation_type)

            if key in seen:
                # Keep the one with higher strength
                if relation.strength > seen[key].strength:
                    seen[key] = relation
                duplicates += 1
            else:
                seen[key] = relation

        return list(seen.values()), duplicates

    def _assign_unique_ids(
        self,
        relations: List[EventRelation],
        prefix: str = "rel",
    ) -> List[EventRelation]:
        """Assign unique sequential IDs to relations.

        Args:
            relations: List of relations
            prefix: ID prefix

        Returns:
            List of relations with updated IDs
        """
        for i, relation in enumerate(relations):
            relation.id = f"{prefix}_{i+1:04d}"
        return relations

    def extract_relations(
        self,
        emr_text: str,
        events: List[ClinicalEvent],
    ) -> ExtractionResult:
        """Extract relations from EMR text and event nodes.

        Args:
            emr_text: Raw EMR text
            events: List of ClinicalEvent objects extracted from the EMR

        Returns:
            ExtractionResult with extracted relations
        """
        self.logger.info(f"Extracting relations from EMR text with {len(events)} events")

        if not events or len(events) < 2:
            self.logger.warning("Need at least 2 events to extract relations")
            return ExtractionResult(relations=[], cached=False)

        # Check cache first
        events_hash = self._get_events_hash(events)
        text_hash = self._get_text_hash(emr_text, events_hash)
        cached_data = self._load_from_cache(text_hash) if self.use_cache else None

        if cached_data is not None:
            relations = []
            for i, item in enumerate(cached_data):
                try:
                    relation_type = RelationType(item.get("relation_type", "CAUSAL").upper())
                    relation = EventRelation(
                        id=f"rel_{i+1:04d}",
                        source_id=item["source_id"],
                        target_id=item["target_id"],
                        relation_type=relation_type,
                        strength=float(item.get("strength", 0.5)),
                        evidence_text=item.get("evidence_text"),
                    )
                    relations.append(relation)
                except (KeyError, ValueError):
                    continue
            return ExtractionResult(relations=relations, cached=True)

        # Build prompt using replace to avoid JSON curly brace conflicts
        events_list_str = self._format_events_list(events)
        prompt = RELATION_EXTRACTION_PROMPT.replace("{events_list}", events_list_str)
        prompt = prompt.replace("{emr_text}", emr_text[:3000])

        # Call LLM
        try:
            response = self.llm_client.complete(prompt)
            self.logger.debug(f"LLM relation extraction response: {response[:200]}...")
        except Exception as e:
            self.logger.error(f"LLM call failed: {e}")
            return ExtractionResult(
                relations=[],
                raw_llm_response=str(e),
                cached=False,
            )

        # Parse response
        relations = self._parse_llm_response(response, events)
        self.logger.info(f"Extracted {len(relations)} relations from EMR text")

        # Save to cache
        if relations:
            relations_data = [r.to_dict() for r in relations]
            self._save_to_cache(text_hash, relations_data)

        return ExtractionResult(
            relations=relations,
            raw_llm_response=response,
            cached=False,
        )

    def complete_relations(
        self,
        events: List[ClinicalEvent],
        existing_relations: Optional[List[EventRelation]] = None,
    ) -> CompletionResult:
        """Complete relations by inferring implicit relations based on clinical logic.

        Args:
            events: List of ClinicalEvent objects
            existing_relations: List of already extracted EventRelation objects

        Returns:
            CompletionResult with inferred relations
        """
        self.logger.info(f"Completing relations for {len(events)} events")

        if not events or len(events) < 2:
            return CompletionResult(inferred_relations=[], total_inferred=0)

        existing_relations = existing_relations or []

        # Format events and relations for prompt
        events_list_str = self._format_events_list(events)
        existing_relations_str = self._format_relations_list(existing_relations)

        # Build completion prompt using replace to avoid JSON curly brace conflicts
        prompt = RELATION_COMPLETION_PROMPT.replace("{events_list}", events_list_str)
        prompt = prompt.replace("{existing_relations}", existing_relations_str)

        # Call LLM
        try:
            response = self.llm_client.complete(prompt)
            self.logger.debug(f"LLM relation completion response: {response[:200]}...")
        except Exception as e:
            self.logger.error(f"LLM completion call failed: {e}")
            return CompletionResult(inferred_relations=[], total_inferred=0)

        # Parse response
        inferred = self._parse_llm_response(response, events)
        self.logger.info(f"Inferred {len(inferred)} implicit relations")

        # Filter out relations that already exist
        existing_keys = {
            (r.source_id, r.target_id, r.relation_type) for r in existing_relations
        }
        new_inferred = [
            r for r in inferred
            if (r.source_id, r.target_id, r.relation_type) not in existing_keys
        ]

        # Deduplicate inferred relations
        new_inferred, _ = self._deduplicate_relations(new_inferred)

        # Assign unique IDs (offset by existing relations count)
        offset = len(existing_relations)
        for i, relation in enumerate(new_inferred):
            relation.id = f"rel_comp_{offset + i + 1:04d}"

        return CompletionResult(
            inferred_relations=new_inferred,
            total_inferred=len(new_inferred),
        )

    def extract_and_complete(
        self,
        emr_text: str,
        events: List[ClinicalEvent],
        complete_implicit: bool = True,
    ) -> BatchRelationResult:
        """Extract and complete relations from EMR text and events.

        Args:
            emr_text: Raw EMR text
            events: List of ClinicalEvent objects
            complete_implicit: Whether to infer implicit relations after extraction

        Returns:
            BatchRelationResult with all relations
        """
        self.logger.info("Starting batch relation extraction and completion")

        # Extract relations from text
        extraction_result = self.extract_relations(emr_text, events)
        extracted_relations = extraction_result.relations

        # Complete relations if requested
        completed_relations = []
        if complete_implicit:
            completion_result = self.complete_relations(events, extracted_relations)
            completed_relations = completion_result.inferred_relations

        # Combine all relations
        all_relations = extracted_relations + completed_relations

        # Deduplicate
        all_relations, duplicates = self._deduplicate_relations(all_relations)
        if duplicates > 0:
            self.logger.info(f"Deduplicated {duplicates} duplicate relations")

        # Assign unique IDs
        all_relations = self._assign_unique_ids(all_relations)

        self.logger.info(
            f"Batch relation processing complete: {len(all_relations)} unique relations "
            f"({len(extracted_relations)} extracted + {len(completed_relations)} inferred)"
        )

        return BatchRelationResult(
            extracted_relations=extracted_relations,
            completed_relations=completed_relations,
            all_relations=all_relations,
            deduplicated_count=duplicates,
        )


# ============================================================================
# Convenience Functions
# ============================================================================

def extract_relations(
    emr_text: str,
    events: List[ClinicalEvent],
    api_key: Optional[str] = None,
    mock_mode: bool = True,
) -> BatchRelationResult:
    """Convenience function to extract relations from EMR text and events.

    Args:
        emr_text: Raw EMR text
        events: List of ClinicalEvent objects
        api_key: Optional API key
        mock_mode: If True, use mock LLM (default True for easier testing)

    Returns:
        BatchRelationResult with all extracted and completed relations
    """
    extractor = RelationExtractor(api_key=api_key, mock_mode=mock_mode)
    return extractor.extract_and_complete(emr_text, events, complete_implicit=True)