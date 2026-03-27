"""Tests for bridge.py module."""
import json
import pytest
from pathlib import Path
from src.bridge import (
    run_python_cli,
    parse_json_output,
    BridgeResult,
    run_analyze,
)


class TestParseJsonOutput:
    """Tests for parse_json_output function."""

    def test_parse_valid_json(self):
        """Test parsing valid JSON."""
        stdout = '{"key": "value", "number": 42}'
        result = parse_json_output(stdout)
        assert result == {"key": "value", "number": 42}

    def test_parse_json_with_wrapping_text(self):
        """Test parsing JSON that is wrapped in other text."""
        stdout = 'Some log line\n{"key": "value"}\nAnother log line'
        result = parse_json_output(stdout)
        assert result == {"key": "value"}

    def test_parse_json_with_braces_in_string(self):
        """Test parsing JSON that contains braces inside strings."""
        stdout = '{"message": "Error: {something} happened"}'
        result = parse_json_output(stdout)
        assert result == {"message": "Error: {something} happened"}

    def test_parse_empty_stdout_raises_error(self):
        """Test that empty stdout raises ValueError."""
        with pytest.raises(ValueError, match="No output"):
            parse_json_output("")

    def test_parse_whitespace_only_raises_error(self):
        """Test that whitespace-only stdout raises ValueError."""
        with pytest.raises(ValueError, match="No output"):
            parse_json_output("   \n  \t  ")

    def test_parse_invalid_json_raises_error(self):
        """Test that invalid JSON raises ValueError."""
        with pytest.raises(ValueError, match="Could not parse JSON"):
            parse_json_output("not json at all {")

    def test_parse_with_stderr_error(self):
        """Test parsing with stderr error message."""
        with pytest.raises(ValueError, match="CLI Error"):
            parse_json_output("", stderr="Some error occurred")


class TestBridgeResult:
    """Tests for BridgeResult class."""

    def test_success_result(self):
        """Test successful bridge result."""
        result = BridgeResult(
            exit_code=0,
            stdout='{"data": "test"}',
            stderr="",
            result={"data": "test"},
        )
        assert result.success is True
        assert result.exit_code == 0
        assert result.result == {"data": "test"}
        assert result.error is None

    def test_failure_result(self):
        """Test failed bridge result."""
        result = BridgeResult(
            exit_code=1,
            stdout="",
            stderr="Error occurred",
            error="Error occurred",
        )
        assert result.success is False
        assert result.exit_code == 1
        assert result.result is None
        assert result.error == "Error occurred"

    def test_to_dict(self):
        """Test converting BridgeResult to dict."""
        result = BridgeResult(
            exit_code=0,
            stdout='{"key": "value"}',
            stderr="",
            result={"key": "value"},
        )
        d = result.to_dict()
        assert d["exit_code"] == 0
        assert d["success"] is True
        assert d["result"] == {"key": "value"}
        assert d["error"] is None


class TestRunAnalyze:
    """Tests for run_analyze function (marked as slow integration tests)."""

    @pytest.mark.slow
    def test_run_analyze_with_sample_file(self, tmp_path):
        """Test running analyze on sample EMR file (slow integration test)."""
        # Get sample file path
        project_root = Path(__file__).parent.parent
        sample_file = project_root / "data" / "sample_emr.txt"

        if not sample_file.exists():
            pytest.skip("Sample file not found")

        output_dir = tmp_path / "output"

        result = run_analyze(
            input_file=str(sample_file),
            output_dir=str(output_dir),
            visualization=False,
            no_cache=True,
            verbose=False,
        )

        # Should succeed (exit_code 0) or at least complete
        assert result.exit_code == 0
        assert result.success is True
        assert result.result is not None
        assert "metadata" in result.result

    @pytest.mark.slow
    def test_run_analyze_invalid_input(self, tmp_path):
        """Test running analyze with invalid input file (slow integration test)."""
        output_dir = tmp_path / "output"

        result = run_analyze(
            input_file="/nonexistent/file.txt",
            output_dir=str(output_dir),
            visualization=False,
        )

        # Should fail
        assert result.exit_code != 0
        assert result.success is False

    @pytest.mark.slow
    def test_run_analyze_with_json_format(self, tmp_path):
        """Test running analyze with JSON output format (slow integration test)."""
        project_root = Path(__file__).parent.parent
        sample_file = project_root / "data" / "sample_emr.txt"

        if not sample_file.exists():
            pytest.skip("Sample file not found")

        output_dir = tmp_path / "output"

        result = run_analyze(
            input_file=str(sample_file),
            output_dir=str(output_dir),
            format="json",
            visualization=False,
            no_cache=True,
        )

        assert result.exit_code == 0
        assert result.success is True
        assert result.result is not None
