"""EMR Parser Module - Clinical Event Topology Detector.

Parses electronic medical record (EMR) text into structured chapters.
Supports plain text (.txt) and JSON structured formats.
"""
import re
import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Union
from dataclasses import dataclass, field

from src.config import setup_logger

logger = setup_logger(__name__)


# ============================================================================
# Chapter Definitions
# ============================================================================

# Standard EMR chapter headers in Chinese
CHAPTER_PATTERNS = {
    "主诉": r"【主诉】",
    "现病史": r"【现病史】",
    "既往史": r"【既往史】",
    "查体": r"【查体】",
    "辅助检查": r"【辅助检查】",
    "诊断": r"【诊断】",
    "病程记录": r"【病程记录】",
    "治疗": r"【治疗】",
    "出院小结": r"【出院小结】",
    "手术记录": r"【手术记录】",
    "护理记录": r"【护理记录】",
    "出院医嘱": r"【出院医嘱】",
}

# All chapter names in order (for ordering extracted chapters)
CHAPTER_ORDER = [
    "主诉",
    "现病史",
    "既往史",
    "查体",
    "辅助检查",
    "诊断",
    "病程记录",
    "手术记录",
    "护理记录",
    "治疗",
    "出院小结",
    "出院医嘱",
]


# ============================================================================
# Data Classes
# ============================================================================

@dataclass
class Chapter:
    """Represents a single chapter/section from an EMR."""
    name: str
    content: str
    start_pos: int = 0
    end_pos: int = 0
    is_valid: bool = True

    def to_dict(self) -> Dict:
        """Convert chapter to dictionary."""
        return {
            "name": self.name,
            "content": self.content,
            "start_pos": self.start_pos,
            "end_pos": self.end_pos,
            "is_valid": self.is_valid,
        }

    def __len__(self) -> int:
        """Return the length of chapter content."""
        return len(self.content)

    def __bool__(self) -> bool:
        """Return True if chapter has content."""
        return bool(self.content.strip())


@dataclass
class ParsedEMR:
    """Represents a fully parsed EMR document."""
    chapters: List[Chapter] = field(default_factory=list)
    raw_text: str = ""
    source_file: Optional[str] = None
    metadata: Dict = field(default_factory=dict)

    def get_chapter(self, name: str) -> Optional[Chapter]:
        """Get a specific chapter by name."""
        for chapter in self.chapters:
            if chapter.name == name:
                return chapter
        return None

    def get_all_chapter_names(self) -> List[str]:
        """Get names of all extracted chapters."""
        return [ch.name for ch in self.chapters if ch.is_valid]

    def get_chapter_content(self, name: str) -> str:
        """Get content of a specific chapter, empty string if not found."""
        chapter = self.get_chapter(name)
        return chapter.content if chapter else ""

    def to_dict(self) -> Dict:
        """Convert parsed EMR to dictionary."""
        return {
            "chapters": [ch.to_dict() for ch in self.chapters],
            "raw_text": self.raw_text,
            "source_file": self.source_file,
            "metadata": self.metadata,
        }

    def __len__(self) -> int:
        """Return total number of chapters."""
        return len(self.chapters)


# ============================================================================
# EMR Parser Class
# ============================================================================

class EMRParser:
    """Parser for Electronic Medical Records.

    Supports parsing from:
    - Plain text (.txt) files with 【】chapter markers
    - JSON structured format

    Example:
        parser = EMRParser()
        parsed = parser.parse_file("sample_emr.txt")
        for chapter in parsed.chapters:
            print(f"{chapter.name}: {chapter.content[:50]}...")
    """

    def __init__(self, strict: bool = False):
        """Initialize EMR Parser.

        Args:
            strict: If True, raise error on parsing issues.
                   If False, log warnings and continue.
        """
        self.strict = strict
        self.logger = logger

        # Build combined regex pattern for all chapter markers
        self._chapter_pattern = self._build_chapter_pattern()

        # Create reverse lookup: matched_text -> chapter_name
        self._matched_to_name = {v: k for k, v in CHAPTER_PATTERNS.items()}

    def _build_chapter_pattern(self) -> re.Pattern:
        """Build a combined regex pattern for all chapter markers."""
        # Use the full patterns from CHAPTER_PATTERNS (which include 【】)
        patterns = [pattern for pattern in CHAPTER_PATTERNS.values()]
        # Create pattern: 【chapter1】|【chapter2】|...
        combined = "|".join(patterns)
        return re.compile(f"({combined})")

    def _clean_text(self, text: str) -> str:
        """Clean text by removing irrelevant symbols and normalizing whitespace.

        Args:
            text: Raw text to clean

        Returns:
            Cleaned text
        """
        if not text:
            return ""

        # Remove BOM and other invisible characters
        text = text.replace('\ufeff', '')
        text = text.replace('\u200b', '')  # Zero-width space

        # Normalize line endings
        text = text.replace('\r\n', '\n').replace('\r', '\n')

        # Remove excessive whitespace (more than 2 consecutive newlines)
        text = re.sub(r'\n{3,}', '\n\n', text)

        # Collapse multiple spaces into single space (within lines)
        text = re.sub(r' {2,}', ' ', text)

        # Remove leading/trailing whitespace from each line
        lines = [line.strip() for line in text.split('\n')]
        text = '\n'.join(line for line in lines if line)

        return text.strip()

    def _extract_chapters_from_text(self, text: str) -> List[Chapter]:
        """Extract chapters from plain text using chapter markers.

        Args:
            text: Raw EMR text

        Returns:
            List of Chapter objects
        """
        chapters: List[Chapter] = []
        text = self._clean_text(text)

        # Find all chapter header positions
        matches = list(self._chapter_pattern.finditer(text))

        if not matches:
            self.logger.warning("No chapter markers found in text")
            if self.strict:
                raise ValueError("No valid chapter markers found in EMR text")
            # Return entire text as single chapter
            chapters.append(Chapter(
                name="全文",
                content=text,
                start_pos=0,
                end_pos=len(text)
            ))
            return chapters

        # Extract content for each chapter
        for i, match in enumerate(matches):
            matched_text = match.group(1)
            chapter_name = self._matched_to_name.get(matched_text, matched_text)
            start_pos = match.start()
            content_start = match.end()

            # Determine end position (start of next chapter or end of text)
            if i < len(matches) - 1:
                end_pos = matches[i + 1].start()
            else:
                end_pos = len(text)

            # Extract chapter content (between this header and next)
            raw_content = text[content_start:end_pos].strip()

            chapter = Chapter(
                name=chapter_name,
                content=self._clean_text(raw_content),
                start_pos=start_pos,
                end_pos=end_pos,
                is_valid=bool(raw_content.strip())
            )
            chapters.append(chapter)

            self.logger.debug(f"Extracted chapter: {chapter_name} ({len(raw_content)} chars)")

        return chapters

    def _parse_json_format(self, data: Union[Dict, List]) -> List[Chapter]:
        """Parse chapters from JSON structured format.

        Args:
            data: JSON data (dict or list of dicts)

        Returns:
            List of Chapter objects
        """
        chapters: List[Chapter] = []

        # Handle dict format: {"主诉": "content", "现病史": "content", ...}
        if isinstance(data, dict):
            for name in CHAPTER_ORDER:
                if name in data and data[name]:
                    chapters.append(Chapter(
                        name=name,
                        content=self._clean_text(str(data[name])),
                        is_valid=True
                    ))
            # Also capture any extra chapters not in standard list
            for key, value in data.items():
                if key not in CHAPTER_ORDER and value:
                    chapters.append(Chapter(
                        name=key,
                        content=self._clean_text(str(value)),
                        is_valid=True
                    ))

        # Handle list format: [{"name": "主诉", "content": "..."}, ...]
        elif isinstance(data, list):
            for item in data:
                if isinstance(item, dict):
                    name = item.get("name", item.get("title", "未知"))
                    content = item.get("content", item.get("text", ""))
                    chapters.append(Chapter(
                        name=name,
                        content=self._clean_text(str(content)),
                        is_valid=bool(content)
                    ))

        return chapters

    def parse_text(self, text: str) -> ParsedEMR:
        """Parse EMR text content.

        Args:
            text: Raw EMR text or JSON string

        Returns:
            ParsedEMR object
        """
        text = text.strip()

        # Try to parse as JSON first
        if text.startswith('{') or text.startswith('['):
            try:
                data = json.loads(text)
                chapters = self._parse_json_format(data)
                if chapters:
                    return ParsedEMR(
                        chapters=chapters,
                        raw_text=text,
                        metadata={"format": "json"}
                    )
            except json.JSONDecodeError:
                pass  # Not valid JSON, continue to text parsing

        # Parse as plain text
        chapters = self._extract_chapters_from_text(text)
        return ParsedEMR(
            chapters=chapters,
            raw_text=text,
            metadata={"format": "text"}
        )

    def parse_file(self, file_path: Union[str, Path]) -> ParsedEMR:
        """Parse EMR from file.

        Args:
            file_path: Path to EMR file (.txt or .json)

        Returns:
            ParsedEMR object

        Raises:
            FileNotFoundError: If file doesn't exist
            ValueError: If file format is unsupported
        """
        path = Path(file_path)

        if not path.exists():
            raise FileNotFoundError(f"EMR file not found: {path}")

        self.logger.info(f"Parsing EMR file: {path.name}")

        # Determine format from extension
        suffix = path.suffix.lower()

        if suffix == '.json':
            with open(path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            chapters = self._parse_json_format(data)
            parsed = ParsedEMR(
                chapters=chapters,
                source_file=str(path),
                metadata={"format": "json"}
            )
        elif suffix == '.txt':
            with open(path, 'r', encoding='utf-8') as f:
                text = f.read()
            parsed = self.parse_text(text)
            parsed.source_file = str(path)
        else:
            raise ValueError(f"Unsupported file format: {suffix}. Use .txt or .json")

        self.logger.info(f"Successfully parsed {len(parsed.chapters)} chapters")
        return parsed

    def extract_chapters(self, text: str) -> Dict[str, str]:
        """Convenience method to extract chapters as dict.

        Args:
            text: Raw EMR text

        Returns:
            Dictionary mapping chapter names to content
        """
        parsed = self.parse_text(text)
        return {ch.name: ch.content for ch in parsed.chapters if ch.is_valid}

    def get_chapter_content(self, text: str, chapter_name: str) -> str:
        """Convenience method to get content of a specific chapter.

        Args:
            text: Raw EMR text
            chapter_name: Name of the chapter to extract

        Returns:
            Chapter content, or empty string if chapter not found
        """
        parsed = self.parse_text(text)
        return parsed.get_chapter_content(chapter_name)

    def validate_emr(self, parsed: ParsedEMR) -> List[str]:
        """Validate parsed EMR and return list of warnings.

        Args:
            parsed: ParsedEMR object to validate

        Returns:
            List of warning messages (empty if no issues)
        """
        warnings = []

        # Check for missing important chapters
        important_chapters = ["主诉", "现病史", "诊断"]
        found_chapters = set(ch.name for ch in parsed.chapters)

        for chapter in important_chapters:
            if chapter not in found_chapters:
                warnings.append(f"Missing important chapter: {chapter}")

        # Check for empty chapters
        for chapter in parsed.chapters:
            if not chapter.content:
                warnings.append(f"Empty chapter: {chapter.name}")

        # Check overall length
        total_chars = sum(len(ch.content) for ch in parsed.chapters)
        if total_chars < 50:
            warnings.append("EMR content is unusually short")

        # Check for suspicious content (potential PII or invalid characters)
        for chapter in parsed.chapters:
            if chapter.content:
                # Check for null bytes
                if '\x00' in chapter.content:
                    warnings.append(f"Chapter {chapter.name} contains null bytes")
                # Check for very long lines (potential binary or malformed data)
                lines = chapter.content.split('\n')
                for i, line in enumerate(lines):
                    if len(line) > 5000:
                        warnings.append(f"Chapter {chapter.name} line {i+1} is unusually long ({len(line)} chars)")

        # Check raw text size matches chapter contents
        total_chapter_chars = sum(len(ch.content) for ch in parsed.chapters)
        if parsed.raw_text and abs(len(parsed.raw_text) - total_chapter_chars) > len(parsed.raw_text) * 0.5:
            warnings.append("Chapter contents significantly differ from raw text")

        return warnings

    def validate_text(self, text: str) -> tuple[bool, List[str]]:
        """Validate raw EMR text before parsing.

        Args:
            text: Raw EMR text to validate

        Returns:
            Tuple of (is_valid, list of error messages)
        """
        errors = []

        if not text:
            errors.append("Input text is empty")
            return False, errors

        # Check for null bytes
        if '\x00' in text:
            errors.append("Input contains null bytes (binary data?)")

        # Check minimum length
        if len(text.strip()) < 20:
            errors.append("Input text is too short (< 20 characters)")

        # Check maximum length (prevent memory issues)
        if len(text) > 10_000_000:  # 10MB
            errors.append("Input text exceeds maximum size (10MB)")

        # Check for balanced brackets (common JSON issue)
        if text.strip().startswith(('{', '[')):
            open_braces = text.count('{')
            close_braces = text.count('}')
            open_brackets = text.count('[')
            close_brackets = text.count(']')
            if open_braces != close_braces:
                errors.append(f"Unbalanced braces: {open_braces} {{ vs {close_braces} }}")
            if open_brackets != close_brackets:
                errors.append(f"Unbalanced brackets: {open_brackets} [ vs {close_brackets} ]")

        # Check encoding issues
        try:
            text.encode('utf-8')
        except UnicodeEncodeError as e:
            errors.append(f"Encoding error: {e}")

        return len(errors) == 0, errors
