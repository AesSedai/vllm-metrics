"""Exercise activation and fallback without a model or Docker."""
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest


@pytest.mark.parametrize("compatible", [True, False])
def test_server_receives_metrics_only_after_successful_probe(tmp_path, compatible):
    source = Path(__file__).resolve().parents[1] / "vllm_metrics_plugin"
    (tmp_path / "activate.sh").write_bytes((source / "activate.sh").read_bytes())
    (tmp_path / "check.py").write_text(
        "import os\n"
        "assert 'PROMETHEUS_MULTIPROC_DIR' not in os.environ\n"
        f"raise SystemExit({0 if compatible else 1})\n"
    )
    server = "import os,sys,json; print(json.dumps([sys.argv[1:], os.environ['VLLM_PLUGINS'], os.environ['PYTHONPATH'], os.environ['PROMETHEUS_MULTIPROC_DIR']]))"
    env = dict(os.environ, FLEET_METRICS_PATH=str(tmp_path), VLLM_PLUGINS="existing",
               PYTHONPATH="/image", PROMETHEUS_MULTIPROC_DIR="/live")
    result = subprocess.run(["sh", str(source / "serve.sh"), sys.executable, "-c", server, "model name"],
                            env=env, capture_output=True, text=True, check=True)
    args, plugins, path, store = json.loads(result.stdout)
    assert args == (["model name", "--enable-logging-iteration-details"] if compatible else ["model name"])
    assert plugins == ("existing,fleet_prefill" if compatible else "existing")
    assert path == (f"{tmp_path}:/image" if compatible else "/image")
    assert store == "/live"
