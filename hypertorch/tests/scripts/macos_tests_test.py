import os
import subprocess
import sys
from pathlib import Path

import pytest


pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="macOS CI uses Bash")
SCRIPT = Path(__file__).resolve().parents[3] / "scripts" / "macos_tests.sh"


@pytest.fixture
def runner(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Replace downloads and test commands with local stand-ins."""
    monkeypatch.setenv("PATH", f"{tmp_path}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("RUNNER_TEMP", str(tmp_path))
    monkeypatch.setenv("GITHUB_WORKSPACE", str(tmp_path))
    monkeypatch.setenv("HF_DOWNLOAD_TOKEN", "fixture")
    monkeypatch.setenv("TAG_TO_CHECK", "v1")
    for command in ("uv", "make"):
        path = tmp_path / command
        path.write_text(
            """#!/bin/bash
echo "$1 ${HF_DOWNLOAD_TOKEN:-}" >> "$RUNNER_TEMP/calls"
if [[ "$1" == "$FAIL" ]]; then
    echo "FAILED tests/test_example.py::test_case - AssertionError"
    exit 1
fi
"""
        )
        path.chmod(0o755)
    (tmp_path / "scripts").mkdir()
    (tmp_path / "scripts" / "weekly_run.sh").write_text(
        """[[ "$PWD" != "$GITHUB_WORKSPACE" && "$1" == v1 ]] || exit 2
echo "$2" >> "$RUNNER_TEMP/calls"
if [[ "$FAIL" == examples ]]; then
    echo "=== Failed examples/train/model.py with exit code 1 ==="
    exit 1
fi
"""
    )
    return tmp_path


@pytest.mark.parametrize(
    ("suite", "failure", "commands", "failed_phase"),
    [
        pytest.param("unit", "", ["venv", "build", "test"], "", id="unit"),
        pytest.param("daily", "venv", ["venv"], "Build", id="venv-failed"),
        pytest.param("daily", "build", ["venv", "build"], "Build", id="build-failed"),
        pytest.param(
            "daily",
            "test",
            ["venv", "build", "test", "i-test fixture"],
            "Unit",
            id="integration-after-unit-failure",
        ),
        pytest.param(
            "daily",
            "i-test",
            ["venv", "build", "test", "i-test fixture"],
            "Integration",
            id="integration-failed",
        ),
        pytest.param(
            "misc",
            "",
            ["venv", "pip", "pip", "pip", "dataset,enrichment,sampling,splitting,train"],
            "",
            id="misc",
        ),
        pytest.param("node_classification", "pip", ["venv", "pip"], "Build", id="install-failed"),
        pytest.param(
            "hyperlink_prediction",
            "examples",
            ["venv", "pip", "pip", "pip", "hyperlink_prediction"],
            "Examples",
            id="example-failed",
        ),
    ],
)
def test_macos_step(
    runner: Path, suite: str, failure: str, commands: list[str], failed_phase: str
) -> None:
    result = subprocess.run(
        ["bash", str(SCRIPT), "3.12"],
        cwd=runner,
        env={**os.environ, "SUITE": suite, "FAIL": failure},
        check=False,
    )
    assert result.returncode == int(bool(failure))
    assert [line.rstrip() for line in (runner / "calls").read_text().splitlines()] == commands
    assert not list(runner.glob("macos-tests.*"))
    row = (runner / "macos-results.md").read_text()
    assert row.startswith("| 3.12 |")
    assert row.count("❌ Failed") == int(bool(failure))
    failures = runner / "macos-failures.md"
    if failed_phase:
        details = failures.read_text()
        assert f"Python 3.12 — {failed_phase}" in details
        if failure == "examples":
            assert "examples/train/model.py" in details
        elif failure in {"test", "i-test"}:
            assert "tests/test_example.py::test_case" in details
    else:
        assert not failures.exists()


def test_macos_results_accumulate_across_versions(runner: Path) -> None:
    for version, failure in [("3.10", "test"), ("3.11", "")]:
        result = subprocess.run(
            ["bash", str(SCRIPT), version],
            cwd=runner,
            env={**os.environ, "SUITE": "daily", "FAIL": failure},
            check=False,
        )
        assert result.returncode == int(bool(failure))

    rows = (runner / "macos-results.md").read_text().splitlines()
    assert len(rows) == 2
    assert rows[0].startswith("| 3.10 | ✅ Passed | ❌ Failed | ✅ Passed | — |")
    assert rows[1].startswith("| 3.11 | ✅ Passed | ✅ Passed | ✅ Passed | — |")
    assert "Python 3.10 — Unit" in (runner / "macos-failures.md").read_text()


def test_unknown_macos_suite(runner: Path) -> None:
    result = subprocess.run(
        ["bash", str(SCRIPT), "3.10"],
        cwd=runner,
        env={**os.environ, "SUITE": "unknown"},
        check=False,
    )
    assert result.returncode == 1
    assert not (runner / "calls").exists()
