"""Unit tests for EMR Parser module."""
import pytest
from pathlib import Path
import sys

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.emr_parser import EMRParser, Chapter, ParsedEMR, CHAPTER_ORDER


# ============================================================================
# Test Data
# ============================================================================

SAMPLE_TEXT = """【主诉】
反复头晕伴心悸1月余，加重1周。

【现病史】
患者1月余前无明显诱因出现头晕，伴心悸、乏力，无恶心呕吐、无视物旋转、无耳鸣耳聋，自行休息后症状可缓解，未予重视。1周前上述症状加重，伴活动后气促，无胸痛、无夜间阵发性呼吸困难，无发热咳嗽，遂来我院门诊就诊。

【既往史】
平素体健。否认高血压、糖尿病、冠心病病史。否认肝炎、结核等传染病病史。否认手术、外伤史。否认药物及食物过敏史。

【查体】
体温36.5℃，脉搏78次/分，呼吸18次/分，血压128/78mmHg。神志清楚，精神可，步入病房。皮肤黏膜无黄染，浅表淋巴结未及肿大。颈软，气管居中，甲状腺不大。胸廓对称，双肺呼吸音清，未闻及干湿性啰音。心率78次/分，律齐，各瓣膜听诊区未闻及病理性杂音。腹平软，无压痛及反跳痛，肝脾肋下未及。四肢肌力正常，病理反射未引出。

【辅助检查】
心电图：窦性心律，正常心电图。
血常规：白细胞6.2×10^9/L，中性粒细胞百分比65%，血红蛋白132g/L，血小板210×10^9/L。

【诊断】
1. 心律失常 室性早搏
2. 神经性头晕

【病程记录】
入院后完善相关检查，给予营养心肌、改善循环及对症治疗。患者头晕症状较前好转，心悸发作次数减少。监测血压波动在120-135/70-85mmHg之间。

【治疗】
1. 盐酸胺碘酮片 0.2g tid po（根据患者心率调整）
2. 盐酸倍他司汀片 8mg tid po
3. 辅酶Q10胶囊 10mg tid po

【出院小结】
患者经治疗后头晕、心悸症状明显好转，生命体征平稳，查体无特殊异常。嘱其注意休息，避免劳累，保持情绪稳定，定期门诊复查心电图及血常规，不适随诊。"""


# ============================================================================
# Test EMRParser Class
# ============================================================================

class TestEMRParser:
    """Tests for EMRParser class."""

    def setup_method(self):
        """Setup for each test method."""
        self.parser = EMRParser()

    def test_parse_text_basic(self):
        """Test basic text parsing."""
        parsed = self.parser.parse_text(SAMPLE_TEXT)

        assert isinstance(parsed, ParsedEMR)
        assert len(parsed.chapters) > 0
        assert parsed.metadata["format"] == "text"

    def test_extract_chapter_names(self):
        """Test that all chapter names are correctly extracted."""
        parsed = self.parser.parse_text(SAMPLE_TEXT)

        chapter_names = parsed.get_all_chapter_names()
        expected_chapters = ["主诉", "现病史", "既往史", "查体", "辅助检查", "诊断", "病程记录", "治疗", "出院小结"]

        for expected in expected_chapters:
            assert expected in chapter_names, f"Missing chapter: {expected}"

    def test_chapter_content_extraction(self):
        """Test that chapter content is correctly extracted."""
        parsed = self.parser.parse_text(SAMPLE_TEXT)

        # Check 主诉
        chief_complaint = parsed.get_chapter("主诉")
        assert chief_complaint is not None
        assert "头晕" in chief_complaint.content
        assert "心悸" in chief_complaint.content

        # Check 诊断
        diagnosis = parsed.get_chapter("诊断")
        assert diagnosis is not None
        assert "室性早搏" in diagnosis.content

    def test_chapter_order(self):
        """Test that chapters maintain correct order."""
        parsed = self.parser.parse_text(SAMPLE_TEXT)

        chapter_names = [ch.name for ch in parsed.chapters]

        # Verify order follows CHAPTER_ORDER
        for i, name in enumerate(chapter_names[:-1]):
            if name in CHAPTER_ORDER and chapter_names[i+1] in CHAPTER_ORDER:
                current_idx = CHAPTER_ORDER.index(name)
                next_idx = CHAPTER_ORDER.index(chapter_names[i+1])
                assert current_idx <= next_idx, f"Wrong order: {name} should come before {chapter_names[i+1]}"

    def test_get_chapter_content(self):
        """Test get_chapter_content convenience method."""
        content = self.parser.get_chapter_content(SAMPLE_TEXT, "主诉")
        assert "头晕" in content
        assert "心悸" in content

        # Non-existent chapter should return empty string
        empty = self.parser.get_chapter_content(SAMPLE_TEXT, "不存在的章节")
        assert empty == ""

    def test_clean_text(self):
        """Test text cleaning functionality."""
        dirty_text = "\ufeff\u200b  简单   文本\n\n\n\n第二段   "
        cleaned = self.parser._clean_text(dirty_text)
        assert "\ufeff" not in cleaned
        assert "\u200b" not in cleaned
        assert "  " not in cleaned
        assert cleaned.count("\n") <= 2

    def test_empty_text(self):
        """Test handling of empty text."""
        parsed = self.parser.parse_text("")
        assert len(parsed.chapters) == 1  # Single "全文" chapter
        assert parsed.chapters[0].name == "全文"

    def test_text_without_markers(self):
        """Test handling text without chapter markers."""
        plain_text = "这是一段没有章节标记的纯文本内容。"
        parsed = self.parser.parse_text(plain_text)
        assert len(parsed.chapters) == 1
        assert parsed.chapters[0].name == "全文"

    def test_json_dict_format(self):
        """Test parsing JSON dict format."""
        json_text = '{"主诉": "头痛1天", "现病史": "患者1天前出现头痛", "诊断": "偏头痛"}'
        parsed = self.parser.parse_text(json_text)

        assert parsed.metadata["format"] == "json"
        assert parsed.get_chapter("主诉") is not None
        assert "头痛" in parsed.get_chapter_content("主诉")

    def test_json_list_format(self):
        """Test parsing JSON list format."""
        json_text = '[{"name": "主诉", "content": "头痛1天"}, {"name": "诊断", "content": "偏头痛"}]'
        parsed = self.parser.parse_text(json_text)

        assert parsed.metadata["format"] == "json"
        assert parsed.get_chapter("主诉") is not None
        assert parsed.get_chapter("诊断") is not None

    def test_extract_chapters_convenience(self):
        """Test extract_chapters convenience method."""
        chapters = self.parser.extract_chapters(SAMPLE_TEXT)

        assert isinstance(chapters, dict)
        assert "主诉" in chapters
        assert "现病史" in chapters
        assert len(chapters["主诉"]) > 0

    def test_validate_emr(self):
        """Test EMR validation warnings."""
        parsed = self.parser.parse_text(SAMPLE_TEXT)
        warnings = self.parser.validate_emr(parsed)

        # Should not have critical warnings for valid EMR
        assert not any("Missing important chapter" in w for w in warnings)

    def test_validate_missing_chapters(self):
        """Test validation catches missing important chapters."""
        minimal_text = "【主诉】头痛\n【治疗】止痛药"
        parsed = self.parser.parse_text(minimal_text)
        warnings = self.parser.validate_emr(parsed)

        assert any("现病史" in w for w in warnings)
        assert any("诊断" in w for w in warnings)

    def test_to_dict(self):
        """Test serialization to dictionary."""
        parsed = self.parser.parse_text(SAMPLE_TEXT)
        result = parsed.to_dict()

        assert "chapters" in result
        assert "raw_text" in result
        assert "metadata" in result
        assert isinstance(result["chapters"], list)

    def test_chapter_positions(self):
        """Test that chapter positions are correctly tracked."""
        parsed = self.parser.parse_text(SAMPLE_TEXT)

        for chapter in parsed.chapters:
            assert chapter.start_pos >= 0
            assert chapter.end_pos >= chapter.start_pos
            assert chapter.end_pos <= len(parsed.raw_text)


# ============================================================================
# Test Chapter Class
# ============================================================================

class TestChapter:
    """Tests for Chapter dataclass."""

    def test_chapter_to_dict(self):
        """Test Chapter serialization."""
        chapter = Chapter(name="测试", content="测试内容", start_pos=0, end_pos=10)
        result = chapter.to_dict()

        assert result["name"] == "测试"
        assert result["content"] == "测试内容"
        assert result["start_pos"] == 0
        assert result["end_pos"] == 10

    def test_chapter_len(self):
        """Test Chapter length."""
        chapter = Chapter(name="测试", content="12345")
        assert len(chapter) == 5

    def test_chapter_bool(self):
        """Test Chapter boolean conversion."""
        empty_chapter = Chapter(name="空", content="   ")
        non_empty_chapter = Chapter(name="非空", content="内容")

        assert not bool(empty_chapter)
        assert bool(non_empty_chapter)


# ============================================================================
# Test ParsedEMR Class
# ============================================================================

class TestParsedEMR:
    """Tests for ParsedEMR dataclass."""

    def test_get_chapter(self):
        """Test get_chapter method."""
        chapters = [
            Chapter(name="第一章", content="内容1"),
            Chapter(name="第二章", content="内容2"),
        ]
        parsed = ParsedEMR(chapters=chapters)

        assert parsed.get_chapter("第一章") is not None
        assert parsed.get_chapter("第三章") is None

    def test_get_all_chapter_names(self):
        """Test get_all_chapter_names method."""
        chapters = [
            Chapter(name="第一章", content="内容1", is_valid=True),
            Chapter(name="第二章", content="", is_valid=False),
            Chapter(name="第三章", content="内容3", is_valid=True),
        ]
        parsed = ParsedEMR(chapters=chapters)

        names = parsed.get_all_chapter_names()
        assert "第一章" in names
        assert "第三章" in names
        assert "第二章" not in names  # Not valid (empty)

    def test_parsed_emr_len(self):
        """Test ParsedEMR length."""
        chapters = [Chapter(name=f"章{i}", content="内容") for i in range(5)]
        parsed = ParsedEMR(chapters=chapters)
        assert len(parsed) == 5


# ============================================================================
# Run Tests
# ============================================================================

if __name__ == "__main__":
    pytest.main([__file__, "-v"])
