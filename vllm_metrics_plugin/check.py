"""GPU-free compatibility check: python /opt/fleet-metrics/check.py.

Uses installed vLLM types, plugin discovery and the real wire serializer. Does
not load a model, start a server, or exercise GPU execution/scheduler behavior.
"""

from __future__ import annotations

import dataclasses
import importlib.metadata
from types import SimpleNamespace


def main() -> int:
    try:
        from prometheus_client import REGISTRY
        from vllm.config import ObservabilityConfig
        from vllm.v1.engine import EngineCoreOutputs
        from vllm.v1.metrics.stats import SchedulerIterationDetails, SchedulerStats
        from vllm.v1.serial_utils import MsgpackDecoder, MsgpackEncoder
        from vllm.version import __version__

        entry = next(ep for ep in importlib.metadata.entry_points(group="vllm.stat_logger_plugins")
                     if ep.name == "fleet_prefill")
        logger = entry.load()(SimpleNamespace(
            model_config=SimpleNamespace(served_model_name="fleet-compatibility-check"),
            observability_config=ObservabilityConfig(enable_logging_iteration_details=True),
        ))
        labels = {"engine": "0", "model_name": "fleet-compatibility-check"}

        def chunk(index: int, tokens: int) -> SchedulerIterationDetails:
            return SchedulerIterationDetails(
                iteration_index=index, num_ctx_requests=1, num_ctx_tokens=tokens,
                num_generation_requests=0, num_generation_tokens=0, elapsed_ms=1.0,
            )

        fields = {f.name for f in dataclasses.fields(SchedulerStats)}
        if "iteration_records" in fields:
            # Newer vLLM sends the iterations completed since the last stats as a list.
            layout = "iteration_records"
            payloads = [SchedulerStats(iteration_records=[chunk(0, 4096), chunk(1, 4096)]),
                        SchedulerStats(iteration_records=[chunk(2, 1808)])]
            expected = (8192, 10000)
        else:
            layout = "iteration_details"
            payloads = [SchedulerStats(iteration_details=chunk(i, t))
                        for i, t in enumerate((4096, 4096, 1808))]
            expected = (4096, 8192, 10000)
        for stats, total in zip(payloads, expected):
            payload = EngineCoreOutputs(scheduler_stats=stats)
            received = MsgpackDecoder(EngineCoreOutputs).decode(MsgpackEncoder().encode(payload))
            logger.record(received.scheduler_stats, None)
            if REGISTRY.get_sample_value("fleet:prefill_computed_tokens_total", labels) != total:
                raise RuntimeError("serialized prefill chunk did not increment the exported counter")
        if REGISTRY.get_sample_value("fleet:prefill_progress_available", labels) != 1:
            raise RuntimeError("plugin did not mark per-chunk metrics available")
        print(f"PASS vLLM {__version__} ({layout}): discovery, stats, wire serialization, counters")
        print("Prefill chunks without output tokens: 4096 -> 8192 -> 10000")
        print("GPU execution and actual serving behavior were not tested.")
        return 0
    except Exception as exc:
        print(f"FAIL: {type(exc).__name__}: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
