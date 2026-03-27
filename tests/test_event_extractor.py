"""Tests for Event Extractor Module."""
import pytest
from pathlib import Path
import sys

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.event_extractor import (
    EventExtractor,
    ExtractionResult,
    BatchExtractionResult,
    MockLLMClient,
    EVENT_EXTRACTION_PROMPT,
)
from src.models import ClinicalEvent, EventType


# ============================================================================
# Fixtures
# ============================================================================

@pytest.fixture
def sample_emr_text():
    """Sample EMR text for testing."""
    return """【主诉】
反复头晕伴心悸1月余，加重1周。

【现病史】
患者1月余前无明显诱因出现头晕，伴心悸、乏力，无恶心呕吐。

【辅助检查】
心电图：窦性心律，正常心电图。
血常规：白细胞6.2×10^9/L。

【诊断】
1. 心律失常 室性早搏
2. 神经性头晕

【治疗】
1. 盐酸胺碘酮片 0.2g tid po
2. 盐酸倍他司汀片 8mg tid po
"""


@pytest.fixture
def extractor():
    """Create EventExtractor in mock mode."""
    return EventExtractor(mock_mode=True, use_cache=False)


# ============================================================================
# Mock LLM Client Tests
# ============================================================================

class TestMockLLMClient:
    """Tests for MockLLMClient."""

    def test_mock_client_complete(self):
        """Test MockLLMClient.complete() returns structured response."""
        client = MockLLMClient(api_key="mock", api_base="mock", model="mock", temperature=0.7)

        # Test with 主诉 chapter - using the actual prompt format with "章节内容"
        prompt = "主诉章节内容：\n反复头晕伴心悸1月余。"
        response = client.complete(prompt)

        assert "SYMPTOM" in response
        assert "头晕" in response or "心悸" in response

    def test_mock_client_different_chapters(self):
        """Test MockLLMClient returns different content for different chapters."""
        client = MockLLMClient(api_key="mock", api_base="mock", model="mock", temperature=0.7)

        # 主诉 - should have symptoms
        chief_complaint_response = client.complete("主诉章节内容：\n头晕")
        assert "SYMPTOM" in chief_complaint_response

        # 诊断 - should have diagnosis
        diagnosis_response = client.complete("诊断章节内容：\n心律失常")
        assert "DIAGNOSIS" in diagnosis_response

        # 治疗 - should have treatment
        treatment_response = client.complete("治疗章节内容：\n盐酸胺碘酮片")
        assert "TREATMENT" in treatment_response


# ============================================================================
# Event Extractor Initialization Tests
# ============================================================================

class TestEventExtractorInit:
    """Tests for EventExtractor initialization."""

    def test_init_with_mock_mode(self):
        """Test EventExtractor initializes in mock mode without API key."""
        extractor = EventExtractor(mock_mode=True)
        assert isinstance(extractor.llm_client, MockLLMClient)

    def test_init_with_api_key(self):
        """Test EventExtractor uses OpenAIClient when API key provided."""
        extractor = EventExtractor(
            api_key="fake-key",
            api_base="https://api.openai.com/v1",
            model="gpt-4",
            mock_mode=False,
        )
        # Should not be MockLLMClient
        assert not isinstance(extractor.llm_client, MockLLMClient)

    def test_init_deepseek_client(self):
        """Test EventExtractor uses DeepSeek client when appropriate."""
        extractor = EventExtractor(
            api_key="fake-key",
            api_base="https://api.deepseek.com/v1",
            model="deepseek-chat",
            mock_mode=False,
        )
        # DeepSeek client should be used
        assert extractor.llm_client.model == "deepseek-chat"


# ============================================================================
# Extraction Tests
# ============================================================================

class TestExtractEventsFromChapter:
    """Tests for extract_events_from_chapter method."""

    def test_extract_from_chief_complaint(self, extractor):
        """Test extracting from 主诉 chapter."""
        text = "反复头晕伴心悸1月余，加重1周。"
        result = extractor.extract_events_from_chapter(text, "主诉")

        assert isinstance(result, ExtractionResult)
        assert result.chapter_name == "主诉"
        assert len(result.events) > 0
        assert any(e.event_type == EventType.SYMPTOM for e in result.events)

    def test_extract_from_diagnosis(self, extractor):
        """Test extracting from 诊断 chapter."""
        text = "1. 心律失常 室性早搏\n2. 神经性头晕"
        result = extractor.extract_events_from_chapter(text, "诊断")

        assert isinstance(result, ExtractionResult)
        assert result.chapter_name == "诊断"
        assert len(result.events) > 0
        assert any(e.event_type == EventType.DIAGNOSIS for e in result.events)

    def test_extract_from_treatment(self, extractor):
        """Test extracting from 治疗 chapter."""
        text = "1. 盐酸胺碘酮片 0.2g tid po\n2. 盐酸倍他司汀片 8mg tid po"
        result = extractor.extract_events_from_chapter(text, "治疗")

        assert isinstance(result, ExtractionResult)
        assert result.chapter_name == "治疗"
        assert len(result.events) > 0
        assert any(e.event_type == EventType.TREATMENT for e in result.events)

    def test_extract_from_exam(self, extractor):
        """Test extracting from 辅助检查 chapter."""
        text = "心电图：窦性心律，正常心电图。\n血常规：白细胞6.2×10^9/L。"
        result = extractor.extract_events_from_chapter(text, "辅助检查")

        assert isinstance(result, ExtractionResult)
        assert result.chapter_name == "辅助检查"
        assert len(result.events) > 0
        assert any(e.event_type == EventType.EXAM for e in result.events)

    def test_extract_caching(self):
        """Test that extraction results are cached."""
        import shutil
        from src.config import CACHE_DIR

        # Clear cache directory before test to ensure fresh state
        cache_path = CACHE_DIR / "event_extractor"
        if cache_path.exists():
            shutil.rmtree(cache_path)
        cache_path.mkdir(parents=True, exist_ok=True)

        # Create extractor with caching enabled
        cache_extractor = EventExtractor(mock_mode=True, use_cache=True)
        text = "反复头晕伴心悸1月余。"

        # First extraction - should not be cached
        result1 = cache_extractor.extract_events_from_chapter(text, "主诉")
        assert result1.cached == False

        # Second extraction should hit cache
        result2 = cache_extractor.extract_events_from_chapter(text, "主诉")
        assert result2.cached == True

        # Verify same events returned from cache
        assert len(result1.events) == len(result2.events)
        assert result1.events[0].name == result2.events[0].name

    def test_extract_empty_text(self, extractor):
        """Test extracting from empty text."""
        result = extractor.extract_events_from_chapter("", "空章节")
        assert len(result.events) == 0


class TestExtractEventsFromText:
    """Tests for extract_events_from_text method."""

    def test_extract_from_full_emr(self, extractor, sample_emr_text):
        """Test extracting from full EMR text."""
        result = extractor.extract_events_from_text(sample_emr_text)

        assert isinstance(result, BatchExtractionResult)
        assert len(result.chapter_results) > 0
        assert len(result.all_events) > 0

    def test_extract_with_chapter_filter(self, extractor, sample_emr_text):
        """Test extracting with specific chapter filter."""
        result = extractor.extract_events_from_text(
            sample_emr_text,
            chapter_names=["主诉", "诊断"]
        )

        assert isinstance(result, BatchExtractionResult)
        chapter_names = [r.chapter_name for r in result.chapter_results]
        assert "主诉" in chapter_names
        assert "诊断" in chapter_names
        # Should NOT include 治疗 chapter
        assert "治疗" not in chapter_names

    def test_deduplication(self, extractor):
        """Test that events are deduplicated across chapters."""
        # Text with same symptom mentioned in multiple chapters
        text = """【主诉】
反复头晕1周。

【现病史】
患者1周前开始头晕，伴乏力。

【出院小结】
头晕症状明显好转。
"""
        result = extractor.extract_events_from_text(text, deduplicate=True)

        # Should deduplicate "头晕" events
        symptom_events = [e for e in result.all_events if e.name == "头晕"]
        assert len(symptom_events) <= 1  # Should have only one 头晕 event

    def test_all_event_types_extracted(self, extractor, sample_emr_text):
        """Test that various event types are extracted."""
        result = extractor.extract_events_from_text(sample_emr_text)

        event_types = {e.event_type for e in result.all_events}
        assert EventType.SYMPTOM in event_types
        assert EventType.DIAGNOSIS in event_types
        assert EventType.TREATMENT in event_types
        assert EventType.EXAM in event_types

    def test_unique_ids_assigned(self, extractor, sample_emr_text):
        """Test that unique IDs are assigned to all events."""
        result = extractor.extract_events_from_text(sample_emr_text)

        ids = [e.id for e in result.all_events]
        assert len(ids) == len(set(ids))  # All IDs should be unique


class TestExtractionResult:
    """Tests for ExtractionResult dataclass."""

    def test_extraction_result_to_dict(self):
        """Test ExtractionResult serialization."""
        event = ClinicalEvent(
            id="test_1",
            event_type=EventType.SYMPTOM,
            name="头晕",
            confidence=0.95,
        )
        result = ExtractionResult(
            chapter_name="主诉",
            events=[event],
            cached=False,
        )

        d = result.to_dict()
        assert d["chapter_name"] == "主诉"
        assert len(d["events"]) == 1
        assert d["cached"] == False


class TestBatchExtractionResult:
    """Tests for BatchExtractionResult dataclass."""

    def test_batch_result_to_dict(self):
        """Test BatchExtractionResult serialization."""
        event = ClinicalEvent(
            id="test_1",
            event_type=EventType.SYMPTOM,
            name="头晕",
            confidence=0.95,
        )
        chapter_result = ExtractionResult(
            chapter_name="主诉",
            events=[event],
        )
        batch_result = BatchExtractionResult(
            chapter_results=[chapter_result],
            all_events=[event],
            deduplicated_count=0,
        )

        d = batch_result.to_dict()
        assert len(d["chapter_results"]) == 1
        assert len(d["all_events"]) == 1
        assert d["deduplicated_count"] == 0


# ============================================================================
# Prompt Template Tests
# ============================================================================

class TestPromptTemplate:
    """Tests for EVENT_EXTRACTION_PROMPT template."""

    def test_prompt_contains_event_types(self):
        """Test that prompt defines all event types."""
        assert "SYMPTOM" in EVENT_EXTRACTION_PROMPT
        assert "EXAM" in EVENT_EXTRACTION_PROMPT
        assert "DIAGNOSIS" in EVENT_EXTRACTION_PROMPT
        assert "TREATMENT" in EVENT_EXTRACTION_PROMPT
        assert "SURGERY" in EVENT_EXTRACTION_PROMPT
        assert "NURSING" in EVENT_EXTRACTION_PROMPT
        assert "OTHER" in EVENT_EXTRACTION_PROMPT

    def test_prompt_contains_few_shot_examples(self):
        """Test that prompt contains few-shot examples."""
        assert "输入文本" in EVENT_EXTRACTION_PROMPT
        assert "输出" in EVENT_EXTRACTION_PROMPT
        assert "示例" in EVENT_EXTRACTION_PROMPT

    def test_prompt_format_variables(self):
        """Test that prompt has required format variables."""
        assert "{chapter_name}" in EVENT_EXTRACTION_PROMPT
        assert "{chapter_text}" in EVENT_EXTRACTION_PROMPT


# ============================================================================
# ClinicalEvent Model Tests (via extractor)
# ============================================================================

class TestClinicalEventViaExtractor:
    """Tests for ClinicalEvent when created through EventExtractor."""

    def test_event_to_dict(self):
        """Test ClinicalEvent.to_dict() works correctly."""
        event = ClinicalEvent(
            id="test_1",
            event_type=EventType.SYMPTOM,
            name="头晕",
            time="1周前",
            text_span="反复头晕",
            confidence=0.95,
        )

        d = event.to_dict()
        assert d["id"] == "test_1"
        assert d["event_type"] == "SYMPTOM"
        assert d["name"] == "头晕"
        assert d["time"] == "1周前"
        assert d["text_span"] == "反复头晕"
        assert d["confidence"] == 0.95

    def test_event_from_dict(self):
        """Test ClinicalEvent.from_dict() works correctly."""
        data = {
            "id": "test_1",
            "event_type": "SYMPTOM",
            "name": "头晕",
            "time": "1周前",
            "text_span": "反复头晕",
            "confidence": 0.95,
        }

        event = ClinicalEvent.from_dict(data)
        assert event.id == "test_1"
        assert event.event_type == EventType.SYMPTOM
        assert event.name == "头晕"
        assert event.time == "1周前"
        assert event.text_span == "反复头晕"
        assert event.confidence == 0.95


# ============================================================================
# Integration-like Tests
# ============================================================================

class TestEventExtractorIntegration:
    """Integration-style tests for EventExtractor."""

    def test_full_extraction_workflow(self, extractor, sample_emr_text):
        """Test complete extraction workflow."""
        # Extract events
        result = extractor.extract_events_from_text(sample_emr_text)

        # Verify results structure
        assert isinstance(result, BatchExtractionResult)
        assert len(result.all_events) > 0

        # Verify events have required fields
        for event in result.all_events:
            assert event.id is not None
            assert event.name is not None
            assert event.event_type is not None
            assert 0 <= event.confidence <= 1

    def test_extraction_preserves_event_types(self, extractor):
        """Test that correct event types are assigned."""
        text = """【主诉】
反复头晕。

【辅助检查】
心电图显示正常。

【诊断】
心律失常。

【治疗】
盐酸胺碘酮片。
"""
        result = extractor.extract_events_from_text(text)

        # Find events by name and verify type
        for event in result.all_events:
            if event.name == "头晕":
                assert event.event_type == EventType.SYMPTOM
            elif "心电图" in event.name:
                assert event.event_type == EventType.EXAM
            elif event.name == "心律失常":
                assert event.event_type == EventType.DIAGNOSIS
            elif "盐酸胺碘酮" in event.name:
                assert event.event_type == EventType.TREATMENT
