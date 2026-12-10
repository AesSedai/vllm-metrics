"""The mounted activation script must preserve each image's startup settings."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.parametrize("allowlist,expected", [
    (None, None), ("", "fleet_prefill"), ("b12x,other", "b12x,other,fleet_prefill"),
    ("b12x,fleet_prefill", "b12x,fleet_prefill"),
])
def test_activation_preserves_paths_and_existing_plugins(allowlist, expected):
    plugin_dir = Path(__file__).resolve().parents[1] / "vllm_metrics_plugin"
    env = {"PATH": os.environ["PATH"], "PYTHONPATH": "/existing-image-path",
           "FLEET_METRICS_PATH": str(plugin_dir)}
    if allowlist is not None:
        env["VLLM_PLUGINS"] = allowlist
    command = '. "$1/activate.sh" && "$2" -c \'import os,json; print(json.dumps({k:os.environ.get(k) for k in ("PYTHONPATH","VLLM_PLUGINS")}))\''
    result = subprocess.run(["sh", "-c", command, "--", str(plugin_dir), sys.executable],
                            env=env, text=True, capture_output=True)
    assert result.returncode == 0, result.stderr
    values = json.loads(result.stdout)
    assert values["PYTHONPATH"] == str(plugin_dir) + ":/existing-image-path"
    assert values["VLLM_PLUGINS"] == expected
