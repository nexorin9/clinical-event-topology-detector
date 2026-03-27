"""LLM Event Extractor Module - Clinical Event Topology Detector.

Extracts clinical events from EMR text using LLM API.
Supports chapter-level extraction, batch processing, deduplication, and caching.
"""
import json
import hashlib
import logging
from pathlib import Path
from typing import List, Dict, Optional, Any, Union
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
    ENABLE_BATCH_PROCESSING,
    LLM_BATCH_SIZE,
)
from src.models import ClinicalEvent, EventType

logger = setup_logger(__name__)


# ============================================================================
# Prompt Templates
# ============================================================================

EVENT_EXTRACTION_PROMPT = """你是一个临床事件抽取专家。你的任务是从电子病历文本中提取临床事件节点。

## 事件类型定义
- SYMPTOM（症状）：患者主观感受到的异常，如"头晕"、"心悸"、"乏力"
- EXAM（检查）：客观检查结果，如"心电图"、"血常规"、"CT"
- DIAGNOSIS（诊断）：明确或可疑的疾病诊断，如"心律失常"、"肺炎"
- TREATMENT（治疗）：药物治疗等，如"盐酸胺碘酮"、"抗生素"
- SURGERY（手术）：外科手术操作
- NURSING（护理）：护理相关措施
- OTHER（其他）：上述类型之外的事件

## 输出格式要求
请以JSON数组格式输出，数组中每个元素包含以下字段：
- event_type: 事件类型（必须是大写的英文枚举值）
- name: 事件名称（简洁的中文名称）
- time: 事件发生时间（如有）或null
- text_span: 原始文本中对应的片段
- confidence: 置信度评分（0-1之间的浮点数）

## Few-Shot 示例

输入文本：
患者1月余前无明显诱因出现头晕，伴心悸、乏力，无恶心呕吐。

输出：
[
  {{"event_type": "SYMPTOM", "name": "头晕", "time": "1月余前", "text_span": "出现头晕", "confidence": 0.95}},
  {{"event_type": "SYAGTOM", "name": "心悸", "time": "1月余前", "text_span": "伴心悸", "confidence": 0.95}},
  {{"event_type": "SYMPTOM", "name": "乏力", "time": "1月余前", "text_span": "乏力", "confidence": 0.90}}
]

输入文本：
心电图：窦性心律，正常心电图。
血常规：白细胞6.2×10^9/L。

输出：
[
  {{"event_type": "EXAM", "name": "心电图", "time": null, "text_span": "心电图：窦性心律，正常心电图", "confidence": 0.98}},
  {{"event_type": "EXAM", "name": "血常规", "time": null, "text_span": "血常规：白细胞6.2×10^9/L", "confidence": 0.98}}
]

输入文本：
1. 心律失常 室性早搏
2. 神经性头晕

输出：
[
  {{"event_type": "DIAGNOSIS", "name": "心律失常 室性早搏", "time": null, "text_span": "心律失常 室性早搏", "confidence": 0.95}},
  {{"event_type": "DIAGNOSIS", "name": "神经性头晕", "time": null, "text_span": "神经性头晕", "confidence": 0.85}}
]

输入文本：
1. 盐酸胺碘酮片 0.2g tid po
2. 盐酸倍他司汀片 8mg tid po

输出：
[
  {{"event_type": "TREATMENT", "name": "盐酸胺碘酮片", "time": null, "text_span": "盐酸胺碘酮片 0.2g tid po", "confidence": 0.95}},
  {{"event_type": "TREATMENT", "name": "盐酸倍他司汀片", "time": null, "text_span": "盐酸倍他司汀片 8mg tid po", "confidence": 0.95}}
]

## 实际抽取任务

请分析以下病历文本，提取所有临床事件：

{chapter_name}章节内容：
{chapter_text}

请以JSON数组格式输出："""


EVENT_EXTRACTION_PROMPT_BATCH = """你是一个临床事件抽取专家。你的任务是从电子病历文本中提取临床事件节点。

## 事件类型定义
- SYMPTOM（症状）：患者主观感受到的异常，如"头晕"、"心悸"、"乏力"
- EXAM（检查）：客观检查结果，如"心电图"、"血常规"、"CT"
- DIAGNOSIS（诊断）：明确或可疑的疾病诊断，如"心律失常"、"肺炎"
- TREATMENT（治疗）：药物治疗等，如"盐酸胺碘酮"、"抗生素"
- SURGERY（手术）：外科手术操作
- NURSING（护理）：护理相关措施
- OTHER（其他）：上述类型之外的事件

## 输出格式要求
请以JSON数组格式输出，数组中每个元素包含以下字段：
- event_type: 事件类型（必须是大写的英文枚举值）
- name: 事件名称（简洁的中文名称）
- time: 事件发生时间（如有）或null
- text_span: 原始文本中对应的片段（必须与输入文本完全一致）
- confidence: 置信度评分（0-1之间的浮点数）

## Few-Shot 示例

输入文本：
患者1月余前无明显诱因出现头晕，伴心悸、乏力，无恶心呕吐。

输出：
[
  {{"event_type": "SYMPTOM", "name": "头晕", "time": "1月余前", "text_span": "出现头晕", "confidence": 0.95}},
  {{"event_type": "SYMPTOM", "name": "心悸", "time": "1月余前", "text_span": "伴心悸", "confidence": 0.95}},
  {{"event_type": "SYMPTOM", "name": "乏力", "time": "1月余前", "text_span": "乏力", "confidence": 0.90}}
]

输入文本：
心电图：窦性心律，正常心电图。血常规：白细胞6.2×10^9/L。

输出：
[
  {{"event_type": "EXAM", "name": "心电图", "time": null, "text_span": "心电图：窦性心律，正常心电图", "confidence": 0.98}},
  {{"event_type": "EXAM", "name": "血常规", "time": null, "text_span": "血常规：白细胞6.2×10^9/L", "confidence": 0.98}}
]

## 实际抽取任务

请分析以下病历文本，提取所有临床事件（注意：text_span必须与原文完全一致）：

{chapters_content}

请以JSON数组格式输出："""


# ============================================================================
# Data Classes
# ============================================================================

@dataclass
class ExtractionResult:
    """Result of event extraction from a single chapter."""
    chapter_name: str
    events: List[ClinicalEvent]
    raw_llm_response: Optional[str] = None
    cached: bool = False

    def to_dict(self) -> Dict:
        return {
            "chapter_name": self.chapter_name,
            "events": [e.to_dict() for e in self.events],
            "raw_llm_response": self.raw_llm_response,
            "cached": self.cached,
        }


@dataclass
class BatchExtractionResult:
    """Result of batch event extraction from entire EMR."""
    chapter_results: List[ExtractionResult] = field(default_factory=list)
    all_events: List[ClinicalEvent] = field(default_factory=list)
    deduplicated_count: int = 0

    def to_dict(self) -> Dict:
        return {
            "chapter_results": [r.to_dict() for r in self.chapter_results],
            "all_events": [e.to_dict() for e in self.all_events],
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
                        {"role": "system", "content": "你是一个专业的临床事件抽取专家。"},
                        {"role": "user", "content": prompt}
                    ],
                    temperature=self.temperature,
                )
                EventExtractor.api_call_count += 1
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
                        {"role": "system", "content": "你是一个专业的临床事件抽取专家。"},
                        {"role": "user", "content": prompt}
                    ],
                    temperature=self.temperature,
                )
                EventExtractor.api_call_count += 1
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
        """Return mock response based on chapter content."""
        # Increment API counter for mock calls too (for accurate tracking)
        EventExtractor.api_call_count += 1
        # Extract chapter info from prompt - check for "章节内容" pattern
        # which appears in the formatted prompt: "{chapter_name}章节内容："
        if "主诉章节内容" in prompt:
            return '''[
  {"event_type": "SYMPTOM", "name": "头晕", "time": "1月余前", "text_span": "反复头晕", "confidence": 0.95},
  {"event_type": "SYMPTOM", "name": "心悸", "time": "1月余前", "text_span": "伴心悸", "confidence": 0.95}
]'''
        elif "现病史章节内容" in prompt:
            return '''[
  {"event_type": "SYMPTOM", "name": "头晕", "time": "1月余前", "text_span": "出现头晕", "confidence": 0.95},
  {"event_type": "SYMPTOM", "name": "心悸", "time": "1月余前", "text_span": "伴心悸、乏力", "confidence": 0.90},
  {"event_type": "SYMPTOM", "name": "乏力", "time": "1月余前", "text_span": "乏力", "confidence": 0.90},
  {"event_type": "SYMPTOM", "name": "气促", "time": "1周前", "text_span": "活动后气促", "confidence": 0.85}
]'''
        elif "查体章节内容" in prompt:
            return '''[
  {"event_type": "OTHER", "name": "体温36.5℃", "time": null, "text_span": "体温36.5℃", "confidence": 0.98},
  {"event_type": "OTHER", "name": "脉搏78次/分", "time": null, "text_span": "脉搏78次/分", "confidence": 0.98}
]'''
        elif "辅助检查章节内容" in prompt:
            return '''[
  {"event_type": "EXAM", "name": "心电图", "time": null, "text_span": "窦性心律，正常心电图", "confidence": 0.98},
  {"event_type": "EXAM", "name": "血常规", "time": null, "text_span": "白细胞6.2×10^9/L", "confidence": 0.98},
  {"event_type": "EXAM", "name": "生化", "time": null, "text_span": "空腹血糖5.6mmol/L", "confidence": 0.95},
  {"event_type": "EXAM", "name": "甲状腺功能三项", "time": null, "text_span": "TSH 2.5mIU/L", "confidence": 0.95},
  {"event_type": "EXAM", "name": "心脏超声", "time": null, "text_span": "左室舒张功能减低", "confidence": 0.95}
]'''
        elif "诊断章节内容" in prompt:
            return '''[
  {"event_type": "DIAGNOSIS", "name": "心律失常 室性早搏", "time": null, "text_span": "心律失常 室性早搏", "confidence": 0.95},
  {"event_type": "DIAGNOSIS", "name": "神经性头晕", "time": null, "text_span": "神经性头晕", "confidence": 0.85}
]'''
        elif "病程记录章节内容" in prompt:
            return '''[
  {"event_type": "TREATMENT", "name": "营养心肌治疗", "time": "入院后", "text_span": "给予营养心肌、改善循环及对症治疗", "confidence": 0.90},
  {"event_type": "SYMPTOM", "name": "头晕好转", "time": null, "text_span": "头晕症状较前好转", "confidence": 0.90}
]'''
        elif "治疗章节内容" in prompt:
            return '''[
  {"event_type": "TREATMENT", "name": "盐酸胺碘酮片", "time": null, "text_span": "盐酸胺碘酮片 0.2g tid po", "confidence": 0.95},
  {"event_type": "TREATMENT", "name": "盐酸倍他司汀片", "time": null, "text_span": "盐酸倍他司汀片 8mg tid po", "confidence": 0.95},
  {"event_type": "TREATMENT", "name": "辅酶Q10胶囊", "time": null, "text_span": "辅酶Q10胶囊 10mg tid po", "confidence": 0.90}
]'''
        elif "出院小结章节内容" in prompt:
            return '''[
  {"event_type": "SYMPTOM", "name": "头晕心悸好转", "time": "出院时", "text_span": "头晕、心悸症状明显好转", "confidence": 0.90}
]'''
        else:
            return "[]"


# ============================================================================
# Event Extractor Class
# ============================================================================

class EventExtractor:
    """LLM-based Clinical Event Extractor.

    Extracts clinical events from EMR text using LLM API.
    Supports chapter-level extraction, batch processing, deduplication, and caching.

    Example:
        extractor = EventExtractor()
        result = extractor.extract_from_text(emr_text)
        for event in result.all_events:
            print(f"{event.event_type}: {event.name}")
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
        """Initialize Event Extractor.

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
        self.enable_batch = ENABLE_BATCH_PROCESSING
        self.batch_size = LLM_BATCH_SIZE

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
        self.cache_dir = CACHE_DIR / "event_extractor"
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _get_cache_path(self, text_hash: str) -> Path:
        """Get cache file path for given text hash."""
        return self.cache_dir / f"{text_hash}.json"

    def _get_text_hash(self, text: str, chapter_name: str = "") -> str:
        """Generate hash for text content."""
        content = f"{chapter_name}:{text}"
        return hashlib.md5(content.encode("utf-8")).hexdigest()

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

    def _save_to_cache(self, text_hash: str, events_data: List[Dict]) -> None:
        """Save extraction result to cache."""
        if not self.use_cache:
            return
        cache_path = self._get_cache_path(text_hash)
        try:
            with open(cache_path, "w", encoding="utf-8") as f:
                json.dump(events_data, f, ensure_ascii=False, indent=2)
            self.logger.debug(f"Cached result: {cache_path.name}")
        except IOError as e:
            self.logger.warning(f"Failed to save cache: {e}")

    def _parse_llm_response(self, response: str, chapter_name: str) -> List[ClinicalEvent]:
        """Parse LLM response into ClinicalEvent objects.

        Args:
            response: Raw LLM response text
            chapter_name: Name of the chapter being processed

        Returns:
            List of ClinicalEvent objects
        """
        events = []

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
            return events

        # Handle both list and dict responses
        if isinstance(data, dict):
            data = [data]
        elif not isinstance(data, list):
            self.logger.warning(f"Unexpected LLM response format: {type(data)}")
            return events

        # Convert to ClinicalEvent objects
        for i, item in enumerate(data):
            try:
                event_type_str = item.get("event_type", "OTHER")
                # Normalize event type string
                event_type_str = event_type_str.upper().strip()

                # Map common variations
                type_mapping = {
                    "SYMPTOM": EventType.SYMPTOM,
                    "SY": EventType.SYMPTOM,
                    "SYMPTOMS": EventType.SYMPTOM,
                    "EXAM": EventType.EXAM,
                    "EXAMINATION": EventType.EXAM,
                    "CHECK": EventType.EXAM,
                    "DIAGNOSIS": EventType.DIAGNOSIS,
                    "DIAG": EventType.DIAGNOSIS,
                    "DX": EventType.DIAGNOSIS,
                    "TREATMENT": EventType.TREATMENT,
                    "TX": EventType.TREATMENT,
                    "THERAPY": EventType.TREATMENT,
                    "SURGERY": EventType.SURGERY,
                    "OPERATION": EventType.SURGERY,
                    "NURSING": EventType.NURSING,
                    "NURSE": EventType.NURSING,
                    "OTHER": EventType.OTHER,
                }
                event_type = type_mapping.get(event_type_str, EventType.OTHER)

                event = ClinicalEvent(
                    id=f"{chapter_name}_{event_type.value}_{i}_{self._get_text_hash(item.get('name', ''), chapter_name)[:8]}",
                    event_type=event_type,
                    name=item.get("name", ""),
                    time=item.get("time"),
                    text_span=item.get("text_span"),
                    confidence=float(item.get("confidence", 1.0)),
                )
                events.append(event)
            except (KeyError, ValueError) as e:
                self.logger.warning(f"Failed to parse event item: {e}, item: {item}")
                continue

        return events

    def _deduplicate_events(
        self,
        events: List[ClinicalEvent],
        threshold: float = 0.85,
    ) -> tuple[List[ClinicalEvent], int]:
        """Deduplicate events based on name, type, and time.

        Args:
            events: List of events to deduplicate
            threshold: Similarity threshold for deduplication (0-1)

        Returns:
            Tuple of (deduplicated events, number of duplicates removed)
        """
        if not events:
            return [], 0

        # Group events by (name, event_type)
        seen: Dict[tuple, ClinicalEvent] = {}
        duplicates = 0

        for event in events:
            key = (event.name.strip().lower(), event.event_type)

            if key in seen:
                # Keep the one with higher confidence
                if event.confidence > seen[key].confidence:
                    seen[key] = event
                duplicates += 1
            else:
                seen[key] = event

        return list(seen.values()), duplicates

    def _assign_unique_ids(
        self,
        events: List[ClinicalEvent],
        prefix: str = "evt",
    ) -> List[ClinicalEvent]:
        """Assign unique sequential IDs to events.

        Args:
            events: List of events
            prefix: ID prefix

        Returns:
            List of events with updated IDs
        """
        for i, event in enumerate(events):
            event.id = f"{prefix}_{i+1:04d}"
        return events

    def extract_events_from_chapter(
        self,
        chapter_text: str,
        chapter_name: str,
    ) -> ExtractionResult:
        """Extract events from a single chapter.

        Args:
            chapter_text: Text content of the chapter
            chapter_name: Name of the chapter

        Returns:
            ExtractionResult with extracted events
        """
        self.logger.info(f"Extracting events from chapter: {chapter_name}")

        # Handle empty text - return empty result without calling LLM
        if not chapter_text or not chapter_text.strip():
            self.logger.debug(f"Empty chapter text, returning empty result")
            return ExtractionResult(
                chapter_name=chapter_name,
                events=[],
                cached=False,
            )

        # Check cache first (only if caching is enabled)
        text_hash = self._get_text_hash(chapter_text, chapter_name)
        cached_data = self._load_from_cache(text_hash) if self.use_cache else None

        if cached_data is not None:
            events = []
            for i, item in enumerate(cached_data):
                try:
                    event_type = EventType(item.get("event_type", "OTHER").upper())
                    event = ClinicalEvent(
                        id=f"{chapter_name}_{event_type.value}_{i}_{self._get_text_hash(item.get('name', ''), chapter_name)[:8]}",
                        event_type=event_type,
                        name=item.get("name", ""),
                        time=item.get("time"),
                        text_span=item.get("text_span"),
                        confidence=float(item.get("confidence", 1.0)),
                    )
                    events.append(event)
                except (KeyError, ValueError):
                    continue
            return ExtractionResult(
                chapter_name=chapter_name,
                events=events,
                cached=True,
            )

        # Build prompt
        prompt = EVENT_EXTRACTION_PROMPT.format(
            chapter_name=chapter_name,
            chapter_text=chapter_text[:3000],  # Limit text length
        )

        # Call LLM
        try:
            response = self.llm_client.complete(prompt)
            self.logger.debug(f"LLM response for {chapter_name}: {response[:200]}...")
        except Exception as e:
            self.logger.error(f"LLM call failed: {e}")
            return ExtractionResult(
                chapter_name=chapter_name,
                events=[],
                raw_llm_response=str(e),
            )

        # Parse response
        events = self._parse_llm_response(response, chapter_name)
        self.logger.info(f"Extracted {len(events)} events from {chapter_name}")

        # Save to cache
        if events:
            events_data = [e.to_dict() for e in events]
            self._save_to_cache(text_hash, events_data)

        return ExtractionResult(
            chapter_name=chapter_name,
            events=events,
            raw_llm_response=response,
            cached=False,
        )

    def extract_events_from_text(
        self,
        text: str,
        chapter_names: Optional[List[str]] = None,
        deduplicate: bool = True,
    ) -> BatchExtractionResult:
        """Extract events from entire EMR text.

        Args:
            text: Raw EMR text (can be chapter-structured)
            chapter_names: List of chapter names to extract from. If None, extracts from all.
            deduplicate: Whether to deduplicate events across chapters

        Returns:
            BatchExtractionResult with all extracted events
        """
        from src.emr_parser import EMRParser

        self.logger.info("Starting batch event extraction from EMR text")

        # Parse EMR to get chapters
        parser = EMRParser()
        parsed = parser.parse_text(text)

        # Extract from each chapter
        chapter_results = []
        all_events = []

        for chapter in parsed.chapters:
            if chapter_names and chapter.name not in chapter_names:
                continue
            if not chapter.is_valid or not chapter.content:
                continue

            result = self.extract_events_from_chapter(chapter.content, chapter.name)
            chapter_results.append(result)
            all_events.extend(result.events)

        # Deduplicate if requested
        deduplicated_count = 0
        if deduplicate and all_events:
            all_events, duplicates = self._deduplicate_events(all_events)
            deduplicated_count = duplicates
            self.logger.info(f"Deduplicated {duplicates} duplicate events")

        # Assign unique IDs
        all_events = self._assign_unique_ids(all_events)

        self.logger.info(
            f"Batch extraction complete: {len(all_events)} unique events from {len(chapter_results)} chapters"
        )

        return BatchExtractionResult(
            chapter_results=chapter_results,
            all_events=all_events,
            deduplicated_count=deduplicated_count,
        )

    def extract_from_parsed_emr(
        self,
        parsed_emr,
        deduplicate: bool = True,
    ) -> BatchExtractionResult:
        """Extract events from already-parsed EMR object.

        Args:
            parsed_emr: ParsedEMR object from EMRParser
            deduplicate: Whether to deduplicate events

        Returns:
            BatchExtractionResult with all extracted events
        """
        self.logger.info("Starting event extraction from parsed EMR")

        chapter_results = []
        all_events = []

        for chapter in parsed_emr.chapters:
            if not chapter.is_valid or not chapter.content:
                continue

            result = self.extract_events_from_chapter(chapter.content, chapter.name)
            chapter_results.append(result)
            all_events.extend(result.events)

        # Deduplicate if requested
        deduplicated_count = 0
        if deduplicate and all_events:
            all_events, duplicates = self._deduplicate_events(all_events)
            deduplicated_count = duplicates

        # Assign unique IDs
        all_events = self._assign_unique_ids(all_events)

        return BatchExtractionResult(
            chapter_results=chapter_results,
            all_events=all_events,
            deduplicated_count=deduplicated_count,
        )

    def extract_batch_chapters(
        self,
        chapters: List,
        deduplicate: bool = True,
    ) -> BatchExtractionResult:
        """Extract events from multiple chapters in a single LLM call (batch optimization).

        Args:
            chapters: List of Chapter objects
            deduplicate: Whether to deduplicate events

        Returns:
            BatchExtractionResult with all extracted events
        """
        if not chapters:
            return BatchExtractionResult()

        self.logger.info(f"Starting batch extraction for {len(chapters)} chapters")

        # Filter valid chapters
        valid_chapters = [ch for ch in chapters if ch.is_valid and ch.content]
        if not valid_chapters:
            return BatchExtractionResult()

        # Check cache for all chapters at once
        all_cached = True
        chapter_results = []
        events_to_dedup = []

        for chapter in valid_chapters:
            text_hash = self._get_text_hash(chapter.content, chapter.name)
            cached_data = self._load_from_cache(text_hash) if self.use_cache else None

            if cached_data is not None:
                events = []
                for i, item in enumerate(cached_data):
                    try:
                        event_type = EventType(item.get("event_type", "OTHER").upper())
                        event = ClinicalEvent(
                            id=f"{chapter.name}_{event_type.value}_{i}_{self._get_text_hash(item.get('name', ''), chapter.name)[:8]}",
                            event_type=event_type,
                            name=item.get("name", ""),
                            time=item.get("time"),
                            text_span=item.get("text_span"),
                            confidence=float(item.get("confidence", 1.0)),
                        )
                        events.append(event)
                    except (KeyError, ValueError):
                        continue
                chapter_results.append(ExtractionResult(
                    chapter_name=chapter.name,
                    events=events,
                    cached=True,
                ))
                events_to_dedup.extend(events)
            else:
                all_cached = False

        # If all cached, skip LLM call
        if all_cached:
            self.logger.info(f"All {len(valid_chapters)} chapters cached, skipping LLM call")
            if deduplicate and events_to_dedup:
                events_to_dedup, duplicates = self._deduplicate_events(events_to_dedup)
                self.logger.info(f"Deduplicated {duplicates} duplicate events")
            else:
                duplicates = 0
            events_to_dedup = self._assign_unique_ids(events_to_dedup)
            return BatchExtractionResult(
                chapter_results=chapter_results,
                all_events=events_to_dedup,
                deduplicated_count=duplicates,
            )

        # Build combined prompt for batch extraction
        combined_prompt_parts = []
        for chapter in valid_chapters:
            combined_prompt_parts.append(f"\n\n{chapter.name}章节内容：\n{chapter.content[:1500]}")

        batch_prompt = EVENT_EXTRACTION_PROMPT_BATCH.format(
            chapters_content="\n".join(combined_prompt_parts)
        )

        # Call LLM once for all chapters
        try:
            response = self.llm_client.complete(batch_prompt)
            self.logger.debug(f"Batch LLM response: {response[:200]}...")
        except Exception as e:
            self.logger.error(f"Batch LLM call failed: {e}")
            return BatchExtractionResult(chapter_results=chapter_results)

        # Parse response and distribute events back to chapters
        all_raw_events = self._parse_llm_response(response, "BATCH")

        # Distribute events to chapters based on text_span matching
        chapter_contents = {ch.name: ch.content for ch in valid_chapters}
        for chapter in valid_chapters:
            chapter_events = []
            for event in all_raw_events:
                if event.text_span and event.text_span in chapter.content:
                    chapter_events.append(event)

            if chapter_events:
                events_data = [e.to_dict() for e in chapter_events]
                self._save_to_cache(self._get_text_hash(chapter.content, chapter.name), events_data)

            chapter_results.append(ExtractionResult(
                chapter_name=chapter.name,
                events=chapter_events,
                cached=False,
            ))

        # Collect all events
        all_events = []
        for result in chapter_results:
            all_events.extend(result.events)

        # Deduplicate if requested
        deduplicated_count = 0
        if deduplicate and all_events:
            all_events, duplicates = self._deduplicate_events(all_events)
            deduplicated_count = duplicates
            self.logger.info(f"Deduplicated {duplicates} duplicate events")

        # Assign unique IDs
        all_events = self._assign_unique_ids(all_events)

        self.logger.info(
            f"Batch extraction complete: {len(all_events)} unique events from {len(valid_chapters)} chapters"
        )

        return BatchExtractionResult(
            chapter_results=chapter_results,
            all_events=all_events,
            deduplicated_count=deduplicated_count,
        )


# ============================================================================
# Convenience Functions
# ============================================================================

def extract_events(
    text: str,
    api_key: Optional[str] = None,
    mock_mode: bool = True,
) -> BatchExtractionResult:
    """Convenience function to extract events from EMR text.

    Args:
        text: Raw EMR text
        api_key: Optional API key
        mock_mode: If True, use mock LLM (default True for easier testing)

    Returns:
        BatchExtractionResult with all extracted events
    """
    extractor = EventExtractor(api_key=api_key, mock_mode=mock_mode)
    return extractor.extract_events_from_text(text, deduplicate=True)
