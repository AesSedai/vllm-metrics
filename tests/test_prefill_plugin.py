"""Run against real vLLM in image checks; substitute only its base on the host."""

import importlib
import importlib.metadata
import importlib.util
import logging
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
from prometheus_client import REGISTRY


PLUGIN_PATH = Path(__file__).resolve().parents[1] / "vllm_metrics_plugin"


@pytest.fixture
def plugin(monkeypatch):
    monkeypatch.syspath_prepend(str(PLUGIN_PATH))
    # Host tests don't install the GPU serving stack. Container checks use the
    # actual StatLoggerBase and run these same behavior tests.
    if importlib.util.find_spec("vllm") is None:
        base_module = ModuleType("vllm.v1.metrics.loggers")
        base_module.StatLoggerBase = object
        monkeypatch.setitem(sys.modules, "vllm.v1.metrics.loggers", base_module)
    monkeypatch.delitem(sys.modules, "fleet_vllm_metrics", raising=False)
    before = set(REGISTRY._collector_to_names)
    logger = logging.getLogger("vllm.v1.metrics.loggers")
    filters_before = list(logger.filters)
    module = importlib.import_module("fleet_vllm_metrics")
    yield module
    for collector in set(REGISTRY._collector_to_names) - before:
        REGISTRY.unregister(collector)
    logger.filters[:] = filters_before
    sys.modules.pop("fleet_vllm_metrics", None)


def config(enabled=True):
    return SimpleNamespace(
        model_config=SimpleNamespace(served_model_name=["test-model"]),
        observability_config=SimpleNamespace(enable_logging_iteration_details=enabled),
    )


def record(logger, tokens, *, dummy=False, engine=0):
    logger.record(
        scheduler_stats=SimpleNamespace(iteration_details=SimpleNamespace(
            num_ctx_tokens=tokens, is_dummy=dummy,
        )),
        iteration_stats=None,
        engine_idx=engine,
    )


def value(name, engine="0"):
    return REGISTRY.get_sample_value(name, {"model_name": "test-model", "engine": engine})


def test_exports_every_prefill_chunk_before_any_generated_output(plugin):
    logger = plugin.FleetPrefillStatLogger(config())
    assert value("fleet:prefill_progress_available") == 0
    record(logger, 4096)
    assert value("fleet:prefill_computed_tokens_total") == 4096
    assert value("fleet:prefill_progress_available") == 1
    record(logger, 4096)
    assert value("fleet:prefill_computed_tokens_total") == 8192
    record(logger, 1808)
    assert value("fleet:prefill_computed_tokens_total") == 10000


def test_idle_dummy_and_decode_iterations_do_not_count_as_prefill(plugin):
    logger = plugin.FleetPrefillStatLogger(config())
    logger.record(None, None)
    logger.record(SimpleNamespace(iteration_details=None), None)
    record(logger, 999, dummy=True)
    assert value("fleet:prefill_progress_available") == 0
    record(logger, 0)
    assert value("fleet:prefill_progress_available") == 1
    assert value("fleet:prefill_computed_tokens_total") == 0


def test_engine_counters_share_collectors_without_double_counting(plugin):
    zero = plugin.FleetPrefillStatLogger(config(), engine_index=0)
    one = plugin.FleetPrefillStatLogger(config(), engine_index=1)
    record(zero, 100)
    record(one, 200, engine=1)
    assert value("fleet:prefill_computed_tokens_total", "0") == 100
    assert value("fleet:prefill_computed_tokens_total", "1") == 200


def records(*chunks):
    """Newer vLLM's SchedulerStats: the iterations completed since the last stats, as a list."""
    return SimpleNamespace(iteration_records=[
        SimpleNamespace(num_ctx_tokens=tokens, is_dummy=dummy) for tokens, dummy in chunks
    ])


def test_iteration_records_count_every_completed_iteration_once(plugin):
    logger = plugin.FleetPrefillStatLogger(config())
    logger.record(records((4096, False), (4096, False)), None)
    assert value("fleet:prefill_computed_tokens_total") == 8192
    assert value("fleet:prefill_progress_available") == 1
    logger.record(records((1808, False)), None)
    assert value("fleet:prefill_computed_tokens_total") == 10000
    logger.record(records(), None)
    assert value("fleet:prefill_computed_tokens_total") == 10000
    assert value("fleet:prefill_progress_available") == 1


def test_iteration_records_without_real_iterations_stay_pending(plugin):
    logger = plugin.FleetPrefillStatLogger(config())
    logger.record(records(), None)
    logger.record(records((999, True)), None)
    assert value("fleet:prefill_progress_available") == 0
    assert value("fleet:prefill_computed_tokens_total") == 0
    logger.record(records((999, True), (512, False)), None)
    assert value("fleet:prefill_computed_tokens_total") == 512
    assert value("fleet:prefill_progress_available") == 1


@pytest.mark.parametrize("enabled", [False, None])
def test_disabled_or_missing_option_marks_unavailable_without_breaking_inference(plugin, enabled, caplog):
    cfg = config(enabled)
    if enabled is None:
        del cfg.observability_config.enable_logging_iteration_details
    logger = plugin.FleetPrefillStatLogger(cfg)
    record(logger, 4096)
    assert value("fleet:prefill_progress_available") == 0
    assert value("fleet:prefill_computed_tokens_total") == 0
    assert "unavailable" in caplog.text.lower()


@pytest.mark.parametrize("stats", [
    SimpleNamespace(),
    SimpleNamespace(iteration_details=SimpleNamespace()),
    SimpleNamespace(iteration_details=SimpleNamespace(num_ctx_tokens=-1)),
    SimpleNamespace(iteration_records=[SimpleNamespace()]),
    SimpleNamespace(iteration_records=[SimpleNamespace(num_ctx_tokens=-1)]),
])
def test_incompatible_runtime_stats_disable_instrumentation(plugin, stats, caplog):
    logger = plugin.FleetPrefillStatLogger(config())
    logger.record(stats, None)
    record(logger, 4096)
    assert value("fleet:prefill_progress_available") == 0
    assert value("fleet:prefill_computed_tokens_total") == 0
    assert "unavailable" in caplog.text.lower()


def test_missing_fields_after_valid_iteration_clear_availability(plugin):
    logger = plugin.FleetPrefillStatLogger(config())
    record(logger, 100)
    logger.record(SimpleNamespace(iteration_details=SimpleNamespace()), None)
    assert value("fleet:prefill_progress_available") == 0
    assert value("fleet:prefill_computed_tokens_total") == 100


def test_mount_metadata_discovers_logger_without_pip_install(plugin):
    entries = importlib.metadata.entry_points(group="vllm.stat_logger_plugins")
    entry = next(ep for ep in entries if ep.name == "fleet_prefill")
    assert entry.load() is plugin.FleetPrefillStatLogger


def test_log_filter_preserves_normal_operational_messages(plugin):
    plugin.FleetPrefillStatLogger(config())
    logger = logging.getLogger("vllm.v1.metrics.loggers")
    iteration = logging.LogRecord(logger.name, logging.INFO, "", 0,
                                  "%sIteration(%d): %d context requests", ("", 0, 1), None)
    regular = logging.LogRecord(logger.name, logging.WARNING, "", 0,
                                "KV cache pressure is high", (), None)
    assert not logger.filter(iteration)
    assert logger.filter(regular)
