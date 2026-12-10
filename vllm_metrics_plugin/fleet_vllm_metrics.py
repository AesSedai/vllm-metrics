"""Add per-chunk prefill accounting through vLLM's stat logger interface.

Mount this directory on PYTHONPATH, including its .dist-info metadata, and pass
--enable-logging-iteration-details. No upstream modules are replaced.
"""

from __future__ import annotations

import logging
from functools import lru_cache
from typing import TYPE_CHECKING

from prometheus_client import Counter, Gauge
from vllm.v1.metrics.loggers import StatLoggerBase

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.metrics.stats import IterationStats, MultiModalCacheStats, SchedulerStats


LOG = logging.getLogger(__name__)


class _IterationLogFilter(logging.Filter):
    """Keep normal vLLM logs while avoiding one INFO line per model step."""

    def filter(self, record: logging.LogRecord) -> bool:
        return not (
            record.levelno == logging.INFO
            and isinstance(record.msg, str)
            and "Iteration(%d):" in record.msg
            and "context requests" in record.msg
        )


@lru_cache(maxsize=1)
def _collectors() -> tuple[Counter, Gauge]:
    # Several DP engines share the process and Prometheus registry. Create each
    # family once, then get a labeled child for each engine.
    return (
        Counter(
            "fleet:prefill_computed_tokens",
            "Prefill model input tokens counted after each completed iteration; excludes cache hits.",
            ("model_name", "engine"),
        ),
        Gauge(
            "fleet:prefill_progress_available",
            "1 after valid per-iteration prefill stats arrive; 0 when pending or unsupported.",
            ("model_name", "engine"),
            multiprocess_mode="mostrecent",
        ),
    )


class FleetPrefillStatLogger(StatLoggerBase):
    """Count context tokens in completed iterations, including partial prefills.

    Stats types are intentionally duck-typed: vLLM does not guarantee their
    stability. Unsupported capabilities disable only this extension. Availability
    stays zero until a real, non-dummy iteration validates the runtime payload.
    """

    def __init__(self, vllm_config: VllmConfig, engine_index: int = 0) -> None:
        model = vllm_config.model_config.served_model_name
        model_name = model[0] if isinstance(model, (list, tuple)) else model
        counter, available = _collectors()
        labels = {"model_name": str(model_name), "engine": str(engine_index)}
        self._tokens = counter.labels(**labels)
        self._available = available.labels(**labels)
        self._available.set(0)
        self._enabled = True
        obs = getattr(vllm_config, "observability_config", None)
        if not getattr(obs, "enable_logging_iteration_details", False):
            self._disable("pass --enable-logging-iteration-details on a compatible vLLM image")

        vllm_logger = logging.getLogger("vllm.v1.metrics.loggers")
        if not any(isinstance(f, _IterationLogFilter) for f in vllm_logger.filters):
            vllm_logger.addFilter(_IterationLogFilter())

    def _disable(self, reason: str) -> None:
        self._enabled = False
        self._available.set(0)
        LOG.warning("Fleet per-chunk prefill metrics unavailable: %s", reason)

    def record(
        self,
        scheduler_stats: SchedulerStats | None,
        iteration_stats: IterationStats | None,
        mm_cache_stats: MultiModalCacheStats | None = None,
        engine_idx: int = 0,
    ) -> None:
        if not self._enabled or scheduler_stats is None:
            return
        if hasattr(scheduler_stats, "iteration_records"):
            # Newer vLLM: the iterations completed since the last stats, each delivered once
            # (the timing worker pops finished iterations; EngineCore replaces, never extends).
            records = scheduler_stats.iteration_records
        elif hasattr(scheduler_stats, "iteration_details"):
            details = scheduler_stats.iteration_details
            records = [] if details is None else [details]
        else:
            self._disable("SchedulerStats has neither iteration_records nor iteration_details")
            return
        counted = False
        for details in records:
            if getattr(details, "is_dummy", False):
                continue
            tokens = getattr(details, "num_ctx_tokens", None)
            if type(tokens) is not int or tokens < 0:
                self._disable("iteration details have no nonnegative integer num_ctx_tokens")
                return
            self._tokens.inc(tokens)
            counted = True
        if counted:
            self._available.set(1)

    def log_engine_initialized(self) -> None:
        pass
