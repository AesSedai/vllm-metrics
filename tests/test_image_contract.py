"""Image-only checks of real vLLM classes, serialization, and plugin discovery."""

import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest


pytestmark = pytest.mark.skipif(importlib.util.find_spec("vllm") is None,
                                reason="requires a vLLM image, no GPU/model needed")


def test_real_vllm_iteration_payload_reaches_discovered_plugin():
    checker = Path(__file__).resolve().parents[1] / "vllm_metrics_plugin" / "check.py"
    result = subprocess.run([sys.executable, str(checker)], capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "PASS" in result.stdout
    assert "4096 -> 8192 -> 10000" in result.stdout
