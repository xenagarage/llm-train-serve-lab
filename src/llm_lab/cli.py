"""Helpers shared by every command: argument validators, the logging setup and common flags.

Results are printed on stdout. Diagnostics (progress, warnings, errors) go through
`logging` to stderr, so a command's output can be piped or saved on its own.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys

from llm_lab import __version__

LOG_LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR")
LOG_LEVEL_ENV = "LLM_LAB_LOG_LEVEL"


def positive_int(text: str) -> int:
    value = _to_int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be a whole number of at least 1, got {text!r}")
    return value


def non_negative_int(text: str) -> int:
    value = _to_int(text)
    if value < 0:
        raise argparse.ArgumentTypeError(f"must be a whole number of at least 0, got {text!r}")
    return value


def positive_float(text: str) -> float:
    value = _to_float(text)
    if not value > 0 or value == float("inf"):
        raise argparse.ArgumentTypeError(f"must be a finite number greater than 0, got {text!r}")
    return value


def fraction(text: str) -> float:
    """A share of a whole: greater than 0 and at most 1."""
    value = _to_float(text)
    if not 0 < value <= 1:
        raise argparse.ArgumentTypeError(f"must be greater than 0 and at most 1, got {text!r}")
    return value


def probability(text: str) -> float:
    """A rate such as dropout: at least 0 and below 1."""
    value = _to_float(text)
    if not 0 <= value < 1:
        raise argparse.ArgumentTypeError(f"must be at least 0 and below 1, got {text!r}")
    return value


def port(text: str) -> int:
    value = _to_int(text)
    if not 1 <= value <= 65535:
        raise argparse.ArgumentTypeError(f"must be a port between 1 and 65535, got {text!r}")
    return value


def http_url(text: str) -> str:
    """An http(s) base URL, returned without a trailing slash."""
    if not text.startswith(("http://", "https://")) or len(text.split("://", 1)[1]) == 0:
        raise argparse.ArgumentTypeError(f"must start with http:// or https://, got {text!r}")
    return text.rstrip("/")


def _to_int(text: str) -> int:
    try:
        return int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"must be a whole number, got {text!r}") from None


def _to_float(text: str) -> float:
    try:
        return float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"must be a number, got {text!r}") from None


def add_common_args(parser: argparse.ArgumentParser) -> None:
    """Add --log-level and --version, the two flags every command has."""
    env_level = os.environ.get(LOG_LEVEL_ENV, "INFO").upper()
    parser.add_argument("--log-level", choices=LOG_LEVELS, type=str.upper,
                        default=env_level if env_level in LOG_LEVELS else "INFO",
                        help=f"diagnostics written to stderr (default: INFO, or ${LOG_LEVEL_ENV})")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")


def setup_logging(level: str) -> None:
    logging.basicConfig(level=getattr(logging, level), format="%(levelname)s %(name)s: %(message)s",
                        stream=sys.stderr)
    logging.getLogger("llm_lab").setLevel(getattr(logging, level))
