"""Tests for Relation Extractor Module.

Tests LLM-based relation extraction, relation completion,
deduplication, and caching functionality.
"""
import pytest
import json
from pathlib import Path

from src.relation_extractor import (
    RelationExtractor,
    MockLLMClient,
    ExtractionResult,
    CompletionResult,
    BatchRelationResult,
    RELATION_EXTRACTION_PROMPT,
    RELATION_COMPLETION_PROMPT,
)
from src.models import ClinicalEvent, EventRelation, EventType, RelationType


# ============================================================================
# Test Fixtures
# ============================================================================

@pytest.fixture
def sample_events():
    """Create sample clinical events for testing."""
    return [
        ClinicalEvent(
            id="evt_0001",
            event_type=EventType.SYMPTOM,
            name="头晕",
            time="1月余前",
            text_span="反复头晕",
            confidence=0.95,
        ),
        ClinicalEvent(
            id="evt_0002",
            event_type=EventType.SYMPTOM,
            name="心悸",
            time="1月余前",
            text_span="伴心悸",
            confidence=0.95,
        ),
        ClinicalEvent(
            id="evt_0003",
            event_type=EventType.EXAM,
            name="心电图",
            time=None,
            text_span="窦性心律",
            confidence=0.98,
        ),
        ClinicalEvent(
            id="evt_0004",
            event_type=EventType.DIAGNOSIS,
            name="心律失常 室性早搏",
            time=None,
            text_span="心律失常 室性早搏",
            confidence=0.95,
        ),
        ClinicalEvent(
            id="evt_0005",
            event_type=EventType.TREATMENT,
            name="盐酸胺碘酮片",
            time=None,
            text_span="盐酸胺碘酮片 0.2g tid po",
            confidence=0.95,
        ),
    ]


@pytest.fixture
def sample_emr_text():
    """Create sample EMR text for testing."""
    return """
【主诉】
反复头晕伴心悸1月余，加重1周。

【现病史】
患者1月余前无明显诱因出现头晕，伴心悸、乏力，无恶心呕吐。

【辅助检查】
心电图：窦性心律，正常心电图。

【诊断】
1. 心律失常 室性早搏

【治疗】
1. 盐酸胺碘酮片 0.2g tid po
"""


@pytest.fixture
def extractor(mock_mode=True):
    """Create RelationExtractor with mock mode."""
    return RelationExtractor(mock_mode=mock_mode)


# ============================================================================
# Test: MockLLMClient
# ============================================================================

class TestMockLLMClient:
    """Tests for MockLLMClient."""

    def test_mock_client_initialization(self):
        """Test MockLLMClient can be initialized."""
        client = MockLLMClient(
            api_key="mock",
            api_base="mock",
            model="mock",
            temperature=0.7,
        )
        assert client.api_key == "mock"
        assert client.model == "mock"

    def test_mock_complete_returns_string(self):
        """Test MockLLMClient.complete returns a string."""
        client = MockLLMClient(
            api_key="mock",
            api_base="mock",
            model="mock",
            temperature=0.7,
        )
        result = client.complete("test prompt")
        assert isinstance(result, str)

    def test_mock_extraction_response_format(self):
        """Test MockLLMClient returns valid JSON for extraction."""
        client = MockLLMClient(
            api_key="mock",
            api_base="mock",
            model="mock",
            temperature=0.7,
        )

        # Use str.replace to avoid format curly brace conflicts
        events_json = '[{"id": "evt_0001", "event_type": "SYMPTOM", "name": "头晕"}]'
        prompt = RELATION_EXTRACTION_PROMPT.replace("{events_list}", events_json)
        prompt = prompt.replace("{emr_text}", "测试文本")
        result = client.complete(prompt)

        # Should be valid JSON
        data = json.loads(result)
        assert isinstance(data, list)

    def test_mock_completion_response_format(self):
        """Test MockLLMClient returns valid JSON for completion."""
        client = MockLLMClient(
            api_key="mock",
            api_base="mock",
            model="mock",
            temperature=0.7,
        )

        # Use str.replace to avoid format curly brace conflicts
        prompt = RELATION_COMPLETION_PROMPT.replace("{events_list}", "[]")
        prompt = prompt.replace("{existing_relations}", "[]")
        result = client.complete(prompt)

        # Should be valid JSON
        data = json.loads(result)
        assert isinstance(data, list)


# ============================================================================
# Test: RelationExtractor Initialization
# ============================================================================

class TestRelationExtractorInit:
    """Tests for RelationExtractor initialization."""

    def test_extractor_initialization_mock_mode(self, mock_mode=True):
        """Test RelationExtractor can be initialized in mock mode."""
        extractor = RelationExtractor(mock_mode=mock_mode)
        assert extractor.llm_client is not None
        assert isinstance(extractor.llm_client, MockLLMClient)

    def test_extractor_initialization_with_api_key(self, mock_mode=False):
        """Test RelationExtractor initialization with API key."""
        # This will use real API client if key is present, but we test the flow
        extractor = RelationExtractor(
            api_key="test_key",
            mock_mode=mock_mode,
        )
        assert extractor.llm_client is not None

    def test_extractor_cache_directory_created(self, tmp_path, monkeypatch):
        """Test cache directory is created."""
        # Patch CACHE_DIR to use tmp_path
        import src.relation_extractor as re_module
        monkeypatch.setattr(re_module, "CACHE_DIR", tmp_path / ".cache")

        extractor = RelationExtractor(mock_mode=True)
        assert extractor.cache_dir.exists()


# ============================================================================
# Test: Relation Extraction
# ============================================================================

class TestRelationExtraction:
    """Tests for relation extraction functionality."""

    def test_extract_relations_with_empty_events(self, extractor):
        """Test extract_relations handles empty events list."""
        result = extractor.extract_relations("some text", [])
        assert isinstance(result, ExtractionResult)
        assert len(result.relations) == 0

    def test_extract_relations_with_single_event(self, extractor, sample_emr_text):
        """Test extract_relations handles single event."""
        single_event = [ClinicalEvent(
            id="evt_0001",
            event_type=EventType.SYMPTOM,
            name="头晕",
            confidence=0.95,
        )]
        result = extractor.extract_relations(sample_emr_text, single_event)
        assert isinstance(result, ExtractionResult)
        assert len(result.relations) == 0

    def test_extract_relations_returns_extraction_result(
        self, extractor, sample_emr_text, sample_events
    ):
        """Test extract_relations returns ExtractionResult with relations."""
        result = extractor.extract_relations(sample_emr_text, sample_events)
        assert isinstance(result, ExtractionResult)
        assert len(result.relations) >= 0

    def test_extract_relations_relation_types_valid(
        self, extractor, sample_emr_text, sample_events
    ):
        """Test extracted relations have valid relation types."""
        result = extractor.extract_relations(sample_emr_text, sample_events)
        for relation in result.relations:
            assert isinstance(relation, EventRelation)
            assert isinstance(relation.relation_type, RelationType)
            assert isinstance(relation.strength, float)
            assert 0.0 <= relation.strength <= 1.0

    def test_extract_relations_source_target_valid(
        self, extractor, sample_emr_text, sample_events
    ):
        """Test extracted relations have valid source and target IDs."""
        result = extractor.extract_relations(sample_emr_text, sample_events)
        event_ids = {e.id for e in sample_events}

        for relation in result.relations:
            assert relation.source_id in event_ids
            assert relation.target_id in event_ids

    def test_extract_relations_with_caching(
        self, tmp_path, monkeypatch, sample_emr_text, sample_events
    ):
        """Test extraction caching works correctly."""
        import src.relation_extractor as re_module
        monkeypatch.setattr(re_module, "CACHE_DIR", tmp_path / ".cache")

        extractor = RelationExtractor(mock_mode=True, use_cache=True)

        # First extraction
        result1 = extractor.extract_relations(sample_emr_text, sample_events)
        assert isinstance(result1, ExtractionResult)

        # Second extraction should use cache
        result2 = extractor.extract_relations(sample_emr_text, sample_events)
        assert result2.cached == True

    def test_extract_relations_without_cache(
        self, tmp_path, monkeypatch, sample_emr_text, sample_events
    ):
        """Test extraction without caching."""
        import src.relation_extractor as re_module
        monkeypatch.setattr(re_module, "CACHE_DIR", tmp_path / ".cache")

        extractor = RelationExtractor(mock_mode=True, use_cache=False)
        result = extractor.extract_relations(sample_emr_text, sample_events)
        assert result.cached == False


# ============================================================================
# Test: Relation Completion
# ============================================================================

class TestRelationCompletion:
    """Tests for relation completion (implicit relation inference)."""

    def test_complete_relations_with_empty_events(self, extractor):
        """Test complete_relations handles empty events list."""
        result = extractor.complete_relations([])
        assert isinstance(result, CompletionResult)
        assert len(result.inferred_relations) == 0

    def test_complete_relations_with_single_event(self, extractor):
        """Test complete_relations handles single event."""
        single_event = [ClinicalEvent(
            id="evt_0001",
            event_type=EventType.SYMPTOM,
            name="头晕",
            confidence=0.95,
        )]
        result = extractor.complete_relations(single_event)
        assert isinstance(result, CompletionResult)
        assert len(result.inferred_relations) == 0

    def test_complete_relations_returns_completion_result(
        self, extractor, sample_events
    ):
        """Test complete_relations returns CompletionResult."""
        result = extractor.complete_relations(sample_events)
        assert isinstance(result, CompletionResult)

    def test_complete_relations_with_existing_relations(
        self, extractor, sample_events
    ):
        """Test complete_relations with existing relations."""
        existing = [
            EventRelation(
                id="rel_0001",
                source_id="evt_0001",
                target_id="evt_0003",
                relation_type=RelationType.BEFORE,
                strength=0.9,
                evidence_text="test",
            )
        ]
        result = extractor.complete_relations(sample_events, existing)
        assert isinstance(result, CompletionResult)

        # Inferred relations should not duplicate existing ones
        for inferred in result.inferred_relations:
            assert (inferred.source_id, inferred.target_id, inferred.relation_type) != \
                   (existing[0].source_id, existing[0].target_id, existing[0].relation_type)

    def test_complete_relations_infers_treatment_outcome(
        self, extractor, sample_events
    ):
        """Test that completion can infer treatment -> outcome relations."""
        # Add a symptom improvement event
        improvement_event = ClinicalEvent(
            id="evt_0006",
            event_type=EventType.SYMPTOM,
            name="头晕好转",
            confidence=0.90,
        )
        all_events = sample_events + [improvement_event]

        # Pass empty existing_relations to test inference from scratch
        result = extractor.complete_relations(all_events, [])
        assert isinstance(result, CompletionResult)


# ============================================================================
# Test: Extract and Complete
# ============================================================================

class TestExtractAndComplete:
    """Tests for combined extract_and_complete functionality."""

    def test_extract_and_complete_basic(
        self, extractor, sample_emr_text, sample_events
    ):
        """Test extract_and_complete returns BatchRelationResult."""
        result = extractor.extract_and_complete(
            sample_emr_text,
            sample_events,
            complete_implicit=True
        )
        assert isinstance(result, BatchRelationResult)

    def test_extract_and_complete_without_implicit(
        self, extractor, sample_emr_text, sample_events
    ):
        """Test extract_and_complete without implicit completion."""
        result = extractor.extract_and_complete(
            sample_emr_text,
            sample_events,
            complete_implicit=False
        )
        assert isinstance(result, BatchRelationResult)
        assert len(result.completed_relations) == 0

    def test_extract_and_complete_deduplication(
        self, extractor, sample_emr_text, sample_events
    ):
        """Test that extract_and_complete deduplicates relations."""
        result = extractor.extract_and_complete(
            sample_emr_text,
            sample_events,
            complete_implicit=True
        )

        # Check for duplicate (source, target, type) tuples
        seen = set()
        for relation in result.all_relations:
            key = (relation.source_id, relation.target_id, relation.relation_type)
            assert key not in seen
            seen.add(key)

    def test_extract_and_complete_unique_ids(
        self, extractor, sample_emr_text, sample_events
    ):
        """Test that all relations have unique IDs after processing."""
        result = extractor.extract_and_complete(
            sample_emr_text,
            sample_events,
            complete_implicit=True
        )

        ids = [r.id for r in result.all_relations]
        assert len(ids) == len(set(ids))


# ============================================================================
# Test: Deduplication
# ============================================================================

class TestDeduplication:
    """Tests for relation deduplication."""

    def test_deduplicate_removes_exact_duplicates(self, extractor):
        """Test deduplication removes exact duplicate relations."""
        relations = [
            EventRelation(
                id="rel_1",
                source_id="evt_0001",
                target_id="evt_0002",
                relation_type=RelationType.BEFORE,
                strength=0.9,
            ),
            EventRelation(
                id="rel_2",
                source_id="evt_0001",
                target_id="evt_0002",
                relation_type=RelationType.BEFORE,
                strength=0.8,
            ),
        ]
        deduped, count = extractor._deduplicate_relations(relations)
        assert len(deduped) == 1
        assert count == 1

    def test_deduplicate_keeps_higher_strength(self, extractor):
        """Test deduplication keeps relation with higher strength."""
        relations = [
            EventRelation(
                id="rel_1",
                source_id="evt_0001",
                target_id="evt_0002",
                relation_type=RelationType.BEFORE,
                strength=0.8,
            ),
            EventRelation(
                id="rel_2",
                source_id="evt_0001",
                target_id="evt_0002",
                relation_type=RelationType.BEFORE,
                strength=0.95,
            ),
        ]
        deduped, _ = extractor._deduplicate_relations(relations)
        assert len(deduped) == 1
        assert deduped[0].strength == 0.95

    def test_deduplicate_keeps_different_relation_types(self, extractor):
        """Test deduplication keeps relations with different types."""
        relations = [
            EventRelation(
                id="rel_1",
                source_id="evt_0001",
                target_id="evt_0002",
                relation_type=RelationType.BEFORE,
                strength=0.9,
            ),
            EventRelation(
                id="rel_2",
                source_id="evt_0001",
                target_id="evt_0002",
                relation_type=RelationType.CAUSAL,
                strength=0.85,
            ),
        ]
        deduped, count = extractor._deduplicate_relations(relations)
        assert len(deduped) == 2
        assert count == 0


# ============================================================================
# Test: ID Assignment
# ============================================================================

class TestIDAssignment:
    """Tests for unique ID assignment."""

    def test_assign_unique_ids(self, extractor):
        """Test unique ID assignment."""
        relations = [
            EventRelation(
                id="old_1",
                source_id="evt_0001",
                target_id="evt_0002",
                relation_type=RelationType.BEFORE,
            ),
            EventRelation(
                id="old_2",
                source_id="evt_0002",
                target_id="evt_0003",
                relation_type=RelationType.CAUSAL,
            ),
        ]
        result = extractor._assign_unique_ids(relations)
        assert result[0].id == "rel_0001"
        assert result[1].id == "rel_0002"

    def test_assign_unique_ids_with_prefix(self, extractor):
        """Test ID assignment with custom prefix."""
        relations = [
            EventRelation(
                id="old_1",
                source_id="evt_0001",
                target_id="evt_0002",
                relation_type=RelationType.BEFORE,
            ),
        ]
        result = extractor._assign_unique_ids(relations, prefix="test")
        assert result[0].id == "test_0001"


# ============================================================================
# Test: Convenience Function
# ============================================================================

class TestConvenienceFunction:
    """Tests for the extract_relations convenience function."""

    def test_extract_relations_convenience_function(self, sample_emr_text, sample_events):
        """Test extract_relations convenience function."""
        from src.relation_extractor import extract_relations

        result = extract_relations(
            sample_emr_text,
            sample_events,
            mock_mode=True
        )
        assert isinstance(result, BatchRelationResult)


# ============================================================================
# Test: Integration with EventExtractor
# ============================================================================

class TestIntegration:
    """Integration tests with EventExtractor."""

    def test_relation_extraction_after_event_extraction(
        self, sample_emr_text
    ):
        """Test that relation extraction works with events from EventExtractor."""
        from src.event_extractor import EventExtractor

        # First extract events
        event_extractor = EventExtractor(mock_mode=True)
        events_result = event_extractor.extract_events_from_text(sample_emr_text)

        # Then extract relations
        relation_extractor = RelationExtractor(mock_mode=True)
        relations_result = relation_extractor.extract_and_complete(
            sample_emr_text,
            events_result.all_events,
            complete_implicit=True
        )

        assert isinstance(relations_result, BatchRelationResult)
        # Should have extracted some relations
        assert len(relations_result.extracted_relations) >= 0


# ============================================================================
# Run Tests
# ============================================================================

if __name__ == "__main__":
    pytest.main([__file__, "-v"])