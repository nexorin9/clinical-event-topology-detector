"""Configuration module for Clinical Event Topology Detector.

Handles API key reading, logging configuration, and data path constants.
"""
import os
import logging
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()


# ============================================================================
# Path Constants
# ============================================================================

# Project root directory
PROJECT_ROOT = Path(__file__).parent.parent

# Data directories
DATA_DIR = PROJECT_ROOT / "data"
TEMPLATES_DIR = PROJECT_ROOT / "templates"
OUTPUT_DIR = PROJECT_ROOT / "output"
LOGS_DIR = PROJECT_ROOT / "logs"

# Ensure directories exist
DATA_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)
LOGS_DIR.mkdir(exist_ok=True)


# ============================================================================
# API Configuration
# ============================================================================

# OpenAI API Key
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")

# DeepSeek API Key (alternative)
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY", "")

# API Base URL (for compatible endpoints)
OPENAI_API_BASE = os.getenv("OPENAI_API_BASE", "https://api.openai.com/v1")

# Model name
MODEL_NAME = os.getenv("MODEL_NAME", "gpt-4")

# Temperature for LLM generation
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.7"))


# ============================================================================
# Logging Configuration
# ============================================================================

LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()

# Create formatter
formatter = logging.Formatter(
    "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S"
)


def setup_logger(name: str, level: str = None) -> logging.Logger:
    """Setup and return a logger with the specified name and level.

    Args:
        name: Logger name
        level: Log level (DEBUG, INFO, WARNING, ERROR)

    Returns:
        Configured logger instance
    """
    logger = logging.getLogger(name)
    logger.setLevel(level or LOG_LEVEL)

    # Only add handler if not already present
    if not logger.handlers:
        # Console handler
        console_handler = logging.StreamHandler()
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)

        # File handler
        file_handler = logging.FileHandler(
            LOGS_DIR / f"{name.replace('.', '_')}.log",
            encoding="utf-8"
        )
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


# ============================================================================
# Anomaly Detection Thresholds
# ============================================================================

# Maximum path length before flagging as "too long"
MAX_PATH_LENGTH = int(os.getenv("MAX_PATH_LENGTH", "8"))

# Minimum confidence score for anomalies
MIN_ANOMALY_CONFIDENCE = float(os.getenv("MIN_ANOMALY_CONFIDENCE", "0.5"))


# ============================================================================
# Cache Configuration
# ============================================================================

# Cache directory
CACHE_DIR = PROJECT_ROOT / ".cache"
CACHE_DIR.mkdir(exist_ok=True)

# Cache expiration in hours
CACHE_EXPIRATION_HOURS = int(os.getenv("CACHE_EXPIRATION_HOURS", "24"))

# Maximum retries for LLM API calls
MAX_RETRIES = int(os.getenv("MAX_RETRIES", "3"))

# Timeout for LLM API calls in seconds
LLM_TIMEOUT_SECONDS = int(os.getenv("LLM_TIMEOUT_SECONDS", "60"))

# Enable batch processing for LLM calls
ENABLE_BATCH_PROCESSING = os.getenv("ENABLE_BATCH_PROCESSING", "true").lower() == "true"

# Batch size for LLM calls
LLM_BATCH_SIZE = int(os.getenv("LLM_BATCH_SIZE", "5"))


# ============================================================================
# Report Configuration
# ============================================================================

# Default report format
DEFAULT_REPORT_FORMAT = os.getenv("DEFAULT_REPORT_FORMAT", "json")

# Supported report formats
SUPPORTED_REPORT_FORMATS = ["json", "html", "png"]
