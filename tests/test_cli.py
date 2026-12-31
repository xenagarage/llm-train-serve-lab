from __future__ import annotations

import argparse
import logging
from collections.abc import Callable

import pytest

import llm_lab
from llm_lab import cli


@pytest.mark.parametrize(
    ("check", "good", "value"),
    [
        (cli.positive_int, "3", 3),
        (cli.non_negative_int, "0", 0),
        (cli.positive_float, "2e-4", 2e-4),
        (cli.fraction, "1", 1.0),
        (cli.fraction, "0.1", 0.1),
        (cli.probability, "0", 0.0),
        (cli.port, "8001", 8001),
        (cli.http_url, "http://localhost:8000/v1/", "http://localhost:8000/v1"),
        (cli.http_url, "https://example.test/v1", "https://example.test/v1"),
    ],
)
def test_validators_accept(check: Callable[[str], object], good: str, value: object) -> None:
    assert check(good) == value


@pytest.mark.parametrize(
    ("check", "bad"),
    [
        (cli.positive_int, "0"),
        (cli.positive_int, "-1"),
        (cli.positive_int, "1.5"),
        (cli.positive_int, "x"),
        (cli.non_negative_int, "-1"),
        (cli.positive_float, "0"),
        (cli.positive_float, "-2"),
        (cli.positive_float, "nan"),
        (cli.positive_float, "inf"),
        (cli.positive_float, "abc"),
        (cli.fraction, "0"),
        (cli.fraction, "1.01"),
        (cli.probability, "1"),
        (cli.probability, "-0.1"),
        (cli.port, "0"),
        (cli.port, "70000"),
        (cli.http_url, "localhost:8000"),
        (cli.http_url, "ftp://x"),
        (cli.http_url, "http://"),
    ],
)
def test_validators_reject(check: Callable[[str], object], bad: str) -> None:
    with pytest.raises(argparse.ArgumentTypeError):
        check(bad)


def test_common_args_read_the_log_level_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(cli.LOG_LEVEL_ENV, "warning")
    parser = argparse.ArgumentParser()
    cli.add_common_args(parser)
    assert parser.parse_args([]).log_level == "WARNING"
    assert parser.parse_args(["--log-level", "debug"]).log_level == "DEBUG"
    monkeypatch.setenv(cli.LOG_LEVEL_ENV, "loud")
    parser = argparse.ArgumentParser()
    cli.add_common_args(parser)
    assert parser.parse_args([]).log_level == "INFO"


def test_version_flag_prints_the_installed_version(capsys: pytest.CaptureFixture[str]) -> None:
    parser = argparse.ArgumentParser(prog="tool")
    cli.add_common_args(parser)
    with pytest.raises(SystemExit) as exit_info:
        parser.parse_args(["--version"])
    assert exit_info.value.code == 0
    assert capsys.readouterr().out.strip() == f"tool {llm_lab.__version__}"


def test_setup_logging_sets_the_package_level() -> None:
    cli.setup_logging("ERROR")
    assert logging.getLogger("llm_lab").level == logging.ERROR
    cli.setup_logging("INFO")
    assert logging.getLogger("llm_lab").level == logging.INFO
