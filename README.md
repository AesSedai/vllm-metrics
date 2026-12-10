# vllm-metrics: per-chunk prefill metrics for vLLM

A vLLM stat-logger plugin that exports how many prompt tokens have actually been
**computed** by prefill, counted after every completed engine iteration. With
chunked prefill, this includes the intermediate chunks of a long prompt.

vLLM's built-in prompt counters (`vllm:prompt_tokens_total` and friends) are
credited when a request's prefill **finishes**, when it emits its first output
token. A 200K-token prompt processed in 8K-token chunks shows up as nothing for
many seconds, then one 200K spike. That makes a "prefill tokens/s" graph wrong
in both directions. This plugin counts each chunk as it completes, so a
one-second poll sees steady progress through the prompt at chunk granularity.

It installs nothing into the image and patches no vLLM source. It is a plugin
directory you bind-mount, plus a launcher that turns it on only if a built-in
compatibility check passes on that image.

> **YMMV.** The plugin reads vLLM's per-iteration scheduler stats, which are an
> internal payload and not a stable API. It has been checked on the handful of
> images listed under [Tested images](#tested-images) and nothing else. It may
> not work on yours. It is written to fail safe: if the check fails, or the
> payload looks wrong at runtime, the plugin switches itself off, logs why, and
> vLLM keeps serving with its native metrics. Run the check on your image first.

## What it exports

Two series on vLLM's normal `/metrics` endpoint, labeled by `model_name` and
`engine` (the data-parallel engine index, not the TP rank or GPU):

| Metric | Type | Meaning |
|---|---|---|
| `fleet:prefill_computed_tokens_total` | counter | Cumulative prompt tokens computed by the model in completed iterations, including partial prefill chunks. Excludes prefix-cache hits and KV transferred from elsewhere, which cost no model compute. |
| `fleet:prefill_progress_available` | gauge | `0` until the first valid, non-dummy iteration arrives, then `1`. Drops back to `0`, with a warning in the log, if the plugin is disabled or the runtime payload turns out to be incompatible. |

`prometheus_client` also exports the usual `fleet:prefill_computed_tokens_created`
timestamp for the counter.

The counter can stay flat with `fleet:prefill_progress_available` at `0`, for
example when the server is idle. Gate on the gauge before trusting the counter.
With several data-parallel engines, use the plugin's rate only when every
engine reports available.

Prefill throughput in PromQL:

```promql
sum by (model_name) (rate(fleet:prefill_computed_tokens_total[1m]))
```

Generated tokens are not counted here; keep using vLLM's
`vllm:generation_tokens_total`. Which tokens count as context (prefill) versus
decode follows vLLM's own `num_ctx_tokens` classification.

It measures completed chunks: not progress inside a single GPU execution, and
not hardware-active token speed. Per-iteration overhead is a few counter
updates on the CPU with no GPU synchronization, but it has not been benchmarked.

## How it works

- `fleet_vllm_metrics.py` is a `StatLoggerBase` subclass that vLLM discovers
  through the `vllm.stat_logger_plugins` entry point. The `.dist-info`
  directory beside it is what makes Python find that entry point without a
  `pip install`.
- It needs vLLM's per-iteration details, which vLLM only produces with
  `--enable-logging-iteration-details`. That flag also makes vLLM log one INFO
  line per model step; the plugin filters out exactly those lines and leaves
  every other log message alone.
- It reads either of the two layouts vLLM has used for these stats:
  - older builds: one `SchedulerStats.iteration_details` per stats update;
  - newer builds: a list, `SchedulerStats.iteration_records`, of the iterations
    completed since the last update. Each iteration appears in exactly one
    list, so summing every list never double-counts.
- `check.py` is a GPU-free self-test. It discovers the plugin through the entry
  point, builds the installed vLLM's own stats objects in whichever layout that
  build uses, sends three prefill chunks (4096, 4096, 1808 tokens) through
  vLLM's real msgpack wire serializer, and checks that the exported counter
  reads `4096 -> 8192 -> 10000` and the gauge reads `1`.
- `serve.sh` runs `check.py` first. On `PASS` it activates the plugin and adds
  `--enable-logging-iteration-details` to the vLLM command line. On `FAIL` it
  prints why and starts vLLM unchanged.
- `activate.sh` prepends the plugin directory to `PYTHONPATH`, keeping the
  image's own paths. If the image sets an explicit `VLLM_PLUGINS` allowlist, it
  appends `fleet_prefill` and keeps the existing entries; if the allowlist is
  unset it stays unset, so vLLM's normal discovery applies.

## Usage

Mount the **whole** `vllm_metrics_plugin/` directory (the `.dist-info` folder
is required) at `/opt/fleet-metrics`, and put `serve.sh` in front of the vLLM
command. `serve.sh` takes the command to run as its arguments. If that command
is not a Python interpreter, it uses the `python3` next to it on `PATH` to run
the check.

### docker run

```sh
docker run --gpus all --ipc=host -p 8000:8000 \
  --mount type=bind,src=/path/to/vllm-metrics/vllm_metrics_plugin,dst=/opt/fleet-metrics,readonly \
  --entrypoint /bin/sh \
  vllm/vllm-openai:v0.30.0 \
  /opt/fleet-metrics/serve.sh vllm serve Qwen/Qwen3-8B --enable-chunked-prefill
```

Do not pass `--enable-logging-iteration-details` yourself: `serve.sh` adds it
only when the check passes, because an image that fails the check may not
accept the flag.

### Docker Compose

```yaml
services:
  vllm:
    image: vllm/vllm-openai:v0.30.0
    ipc: host
    ports: ["8000:8000"]
    entrypoint: ["/bin/sh", "/opt/fleet-metrics/serve.sh", "vllm"]
    command: ["serve", "Qwen/Qwen3-8B", "--enable-chunked-prefill"]
    volumes:
      - type: bind
        source: ./vllm-metrics/vllm_metrics_plugin
        target: /opt/fleet-metrics
        read_only: true
```

### Images with their own shell entrypoint

If an image's entrypoint script sets up an environment before starting vLLM,
call `serve.sh` as the last step instead of the image's own `exec`:

```sh
exec /bin/sh /opt/fleet-metrics/serve.sh python3 -m vllm.entrypoints.openai.api_server "$@"
```

To skip the launcher entirely, source `/opt/fleet-metrics/activate.sh` before
starting Python and pass `--enable-logging-iteration-details` yourself. You
lose the automatic fallback.

Set `FLEET_METRICS_PATH` if you mount the directory somewhere other than
`/opt/fleet-metrics`.

### Confirming it is active

At startup the container log shows one of:

```text
PASS vLLM 0.30.0 (iteration_details): discovery, stats, wire serialization, counters
Fleet prefill metrics unavailable for this image; continuing with native vLLM metrics.
```

With the server up, after one request:

```sh
curl -s localhost:8000/metrics | grep '^fleet:'
```

## Checking an image without starting a server

```sh
docker run --rm --network none \
  --mount type=bind,src=/path/to/vllm-metrics/vllm_metrics_plugin,dst=/opt/fleet-metrics,readonly \
  --entrypoint /bin/sh IMAGE_TAG \
  -c '. /opt/fleet-metrics/activate.sh && exec python3 /opt/fleet-metrics/check.py'
```

Some images keep vLLM in a virtualenv (for example `/opt/venv/bin/python`); use
that interpreter instead of `python3` there. The check needs no GPU, model or
network. A `PASS` means the plugin, vLLM's stats types and its serializer agree;
it does not exercise a real model. Watch the counter under a real workload
before relying on it.

## Tested images

Checks run with `check.py` on 2026-12-09.

| Image | vLLM | Stats layout | Result |
|---|---|---|---|
| `vllm/vllm-openai:v0.30.0` | 0.30.0 | `iteration_details` | PASS |
| `vllm/vllm-openai:qwen4` | 0.1.dev26393+gf247de72b | `iteration_records` | PASS |
| `vllm/vllm-openai:amazon-fmr-ergo` | 0.1.dev26190+g7fd7b0f93 | `iteration_records` | PASS |
| `ghcr.io/local-inference-lab/vllm:karmic-kraken-beta` | 0.1.dev21836+g6d66eed35 | `iteration_details` | PASS |
| `vllm/vllm-openai:minimax-m3` | | none | FAIL: no `SchedulerIterationDetails`; per-chunk accounting unsupported |

Checked on 2026-10-31 with the previous plugin version, which read only the
`iteration_details` layout (the current version reads it the same way):

| Image | Result |
|---|---|
| `localinferencelab/vllm:jovian-judgement-community-20260912-r36` | PASS; vLLM 0.26.1rc0 |
| `voipmonitor/vllm:eldritch-enlightenment-v8722ac7-b12x15cd38c-cu132-20260629` | FAIL: no `SchedulerIterationDetails` |

Version numbers promise nothing here. Many of these are custom or nightly
builds, and the stats payload has already changed shape once. Images without
stat-logger plugin discovery cannot load the plugin at all.

## Tests

```sh
uv run --with pytest --with prometheus-client pytest tests -q
```

On the host, the tests replace only vLLM's `StatLoggerBase` base class with a
stand-in, so vLLM itself need not be installed. Inside a vLLM image the same
tests run against the real class, and `tests/test_image_contract.py` also runs
`check.py`. Network access is only for installing pytest when the image lacks it:

```sh
docker run --rm \
  --mount type=bind,src=$PWD,dst=/src,readonly \
  --entrypoint /bin/sh IMAGE_TAG \
  -c 'python3 -m pip install -q pytest && python3 -m pytest -p no:cacheprovider /src/tests -q'
```

## Files

```text
vllm_metrics_plugin/
  fleet_vllm_metrics.py                 the stat logger
  fleet_vllm_metrics-0.1.0.dist-info/   entry point metadata, so no pip install is needed
  check.py                              GPU-free compatibility check
  serve.sh                              runs the check, then starts vLLM with or without the plugin
  activate.sh                           PYTHONPATH and VLLM_PLUGINS setup
tests/                                  host and in-image tests
```

The `fleet:` metric prefix comes from the monitoring tool this was written for.

## License

MIT. See [LICENSE](LICENSE).
