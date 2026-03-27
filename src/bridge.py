"""Python-Node.js Bridge Module.

This module provides utilities for spawning Python CLI processes from Node.js,
parsing JSON output, and handling streaming output.

Usage:
    from src.bridge import run_python_cli, parse_json_output, stream_output
"""
import json
import subprocess
import sys
from typing import Optional, Callable, List, Tuple, Any, Dict


def run_python_cli(
    args: List[str],
    cwd: Optional[str] = None,
    env: Optional[Dict[str, str]] = None,
    timeout: Optional[int] = None,
    on_stdout: Optional[Callable[[str], None]] = None,
    on_stderr: Optional[Callable[[str], None]] = None,
) -> Tuple[int, str, str]:
    """Spawn a Python CLI subprocess and return its output.

    Args:
        args: Command-line arguments for the Python CLI (e.g., ['-m', 'src.cli', '--input', 'file.txt'])
        cwd: Working directory for the subprocess. Defaults to current directory.
        env: Environment variables for the subprocess. Inherits from parent if not provided.
        timeout: Timeout in seconds. Raises TimeoutExpired if exceeded.
        on_stdout: Callback function called for each stdout line.
        on_stderr: Callback function called for each stderr line.

    Returns:
        Tuple of (exit_code, stdout_content, stderr_content)

    Raises:
        subprocess.TimeoutExpired: If the process exceeds the timeout.
        FileNotFoundError: If the python executable is not found.
    """
    # Build environment
    run_env = None
    if env is not None:
        run_env = {**subprocess.os.environ, **env}

    # Build command
    cmd = [sys.executable, '-m', 'src.cli'] + args

    process = subprocess.Popen(
        cmd,
        cwd=cwd,
        env=run_env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,  # Line buffered
    )

    stdout_lines: List[str] = []
    stderr_lines: List[str] = []

    try:
        # Read stdout
        while True:
            char = process.stdout.read(1)
            if not char:
                break

            if char == '\n':
                line = ''.join(stdout_lines)
                stdout_lines = []
                if on_stdout:
                    on_stdout(line)
            else:
                stdout_lines.append(char)

        # Handle any remaining stdout
        if stdout_lines and on_stdout:
            on_stdout(''.join(stdout_lines))

        # Read stderr
        while True:
            char = process.stderr.read(1)
            if not char:
                break

            if char == '\n':
                line = ''.join(stderr_lines)
                stderr_lines = []
                if on_stderr:
                    on_stderr(line)
            else:
                stderr_lines.append(char)

        # Handle any remaining stderr
        if stderr_lines and on_stderr:
            on_stderr(''.join(stderr_lines))

        # Wait for process to complete
        if timeout:
            try:
                process.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
                raise
        else:
            process.wait()

        exit_code = process.returncode

    except Exception:
        process.kill()
        process.wait()
        raise

    # Collect remaining output
    stdout_remaining = process.stdout.read()
    stderr_remaining = process.stderr.read()

    full_stdout = ''.join(stdout_lines) + stdout_remaining
    full_stderr = ''.join(stderr_lines) + stderr_remaining

    return exit_code, full_stdout, full_stderr


def parse_json_output(stdout: str, stderr: str = "") -> Dict[str, Any]:
    """Parse JSON output from the CLI.

    Attempts to extract JSON from stdout by finding JSON objects
    (delimited by braces) or by parsing line by line.

    Args:
        stdout: Standard output from the CLI.
        stderr: Standard error output (used for error messages).

    Returns:
        Parsed JSON as a dictionary.

    Raises:
        ValueError: If no valid JSON can be found in the output.
    """
    if not stdout.strip():
        if stderr.strip():
            raise ValueError(f"CLI Error: {stderr.strip()}")
        raise ValueError("No output received from CLI")

    # Try direct JSON parse first
    try:
        return json.loads(stdout)
    except json.JSONDecodeError:
        pass

    # Try to find JSON object in output
    stdout = stdout.strip()

    # Look for JSON object pattern
    json_start = stdout.find('{')
    if json_start != -1:
        # Find the matching closing brace
        depth = 0
        json_end = json_start
        for i, char in enumerate(stdout[json_start:], json_start):
            if char == '{':
                depth += 1
            elif char == '}':
                depth -= 1
                if depth == 0:
                    json_end = i + 1
                    break

        json_str = stdout[json_start:json_end]
        try:
            return json.loads(json_str)
        except json.JSONDecodeError:
            pass

    # Try parsing line by line for JSON objects
    for line in stdout.split('\n'):
        line = line.strip()
        if line.startswith('{') and line.endswith('}'):
            try:
                return json.loads(line)
            except json.JSONDecodeError:
                continue
        if line.startswith('[') and line.endswith(']'):
            try:
                return json.loads(line)
            except json.JSONDecodeError:
                continue

    raise ValueError(
        f"Could not parse JSON from CLI output. stdout: {stdout[:500]!r}, "
        f"stderr: {stderr[:500]!r}"
    )


def stream_output(
    args: List[str],
    cwd: Optional[str] = None,
    env: Optional[Dict[str, str]] = None,
    on_progress: Optional[Callable[[str], None]] = None,
    timeout: Optional[int] = None,
) -> Dict[str, Any]:
    """Run CLI with streaming output and parse final JSON result.

    This function runs the CLI with streaming stdout/stderr and calls
    the on_progress callback for each log line. Returns parsed JSON.

    Args:
        args: Command-line arguments for the Python CLI.
        cwd: Working directory for the subprocess.
        env: Environment variables for the subprocess.
        on_progress: Callback called for each stdout line (for progress display).
        timeout: Timeout in seconds.

    Returns:
        Parsed JSON result from the CLI.

    Raises:
        ValueError: If the CLI returns an error or no valid JSON.
        subprocess.TimeoutExpired: If the process exceeds the timeout.
    """
    lines: List[str] = []

    def handle_line(line: str) -> None:
        lines.append(line)
        if on_progress:
            on_progress(line)

    exit_code, stdout, stderr = run_python_cli(
        args=args,
        cwd=cwd,
        env=env,
        timeout=timeout,
        on_stdout=handle_line,
        on_stderr=handle_line,
    )

    if exit_code != 0:
        error_msg = stderr.strip() if stderr.strip() else stdout.strip()
        raise ValueError(f"CLI exited with code {exit_code}: {error_msg}")

    try:
        return parse_json_output(stdout, stderr)
    except ValueError as e:
        raise ValueError(f"Failed to parse CLI output: {e}")


class BridgeResult:
    """Result object from a bridge operation."""

    def __init__(
        self,
        exit_code: int,
        stdout: str,
        stderr: str,
        result: Optional[Dict[str, Any]] = None,
        error: Optional[str] = None,
    ):
        """Initialize BridgeResult.

        Args:
            exit_code: Exit code from the subprocess.
            stdout: Standard output from the subprocess.
            stderr: Standard error from the subprocess.
            result: Parsed JSON result, if successful.
            error: Error message, if unsuccessful.
        """
        self.exit_code = exit_code
        self.stdout = stdout
        self.stderr = stderr
        self.result = result
        self.error = error
        self.success = exit_code == 0 and result is not None

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary representation."""
        return {
            "exit_code": self.exit_code,
            "success": self.success,
            "result": self.result,
            "error": self.error,
        }


def run_analyze(
    input_file: str,
    output_dir: str,
    api_key: Optional[str] = None,
    format: str = "html",
    visualization: bool = True,
    no_cache: bool = False,
    verbose: bool = False,
    timeout: Optional[int] = None,
    on_progress: Optional[Callable[[str], None]] = None,
) -> BridgeResult:
    """Convenience function to run the analyze command via bridge.

    Args:
        input_file: Path to input EMR file.
        output_dir: Output directory for results.
        api_key: Optional API key for LLM.
        format: Output format (json/html/text).
        visualization: Whether to generate visualizations.
        no_cache: Whether to disable caching.
        verbose: Whether to enable verbose output.
        timeout: Optional timeout in seconds.
        on_progress: Optional callback for progress lines.

    Returns:
        BridgeResult with exit code, output, and parsed result.
    """
    args = [
        "--input", input_file,
        "--output", output_dir,
        "--format", format,
    ]

    if not visualization:
        args.append("--no-viz")

    if no_cache:
        args.append("--no-cache")

    if verbose:
        args.append("--verbose")

    if api_key:
        args.extend(["--api-key", api_key])

    lines: List[str] = []

    def handle_line(line: str) -> None:
        lines.append(line)
        if on_progress:
            on_progress(line)

    exit_code, stdout, stderr = run_python_cli(
        args=args,
        timeout=timeout,
        on_stdout=handle_line,
        on_stderr=handle_line,
    )

    result = None
    error = None

    if exit_code == 0:
        try:
            result = parse_json_output(stdout, stderr)
        except ValueError as e:
            error = f"Failed to parse result: {e}"
    else:
        error = stderr.strip() if stderr.strip() else stdout.strip()

    return BridgeResult(
        exit_code=exit_code,
        stdout=stdout,
        stderr=stderr,
        result=result,
        error=error,
    )


def main():
    """CLI entry point for bridge module.

    Allows TypeScript/Node.js to call Python CLI via this bridge module.
    """
    import argparse

    parser = argparse.ArgumentParser(
        prog="python -m src.bridge",
        description="Python-Node.js Bridge CLI",
    )

    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # run-analyze command
    analyze_parser = subparsers.add_parser(
        "run-analyze",
        help="Run the analyze command via bridge"
    )
    analyze_parser.add_argument("--input", required=True, help="Input EMR file")
    analyze_parser.add_argument("--output", required=True, help="Output directory")
    analyze_parser.add_argument("--api-key", help="API key for LLM")
    analyze_parser.add_argument(
        "--format",
        choices=["json", "html", "text"],
        default="html",
        help="Output format"
    )
    analyze_parser.add_argument("--no-viz", action="store_true", help="Disable visualization")
    analyze_parser.add_argument("--no-cache", action="store_true", help="Disable caching")
    analyze_parser.add_argument("--verbose", action="store_true", help="Verbose output")
    analyze_parser.add_argument("--timeout", type=int, help="Timeout in seconds")

    args = parser.parse_args()

    if args.command == "run-analyze":
        result = run_analyze(
            input_file=args.input,
            output_dir=args.output,
            api_key=args.api_key,
            format=args.format,
            visualization=not args.no_viz,
            no_cache=args.no_cache,
            verbose=args.verbose,
            timeout=args.timeout,
        )

        # Output JSON result
        print(json.dumps(result.to_dict(), ensure_ascii=False))
        sys.exit(0 if result.success else 1)

    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
