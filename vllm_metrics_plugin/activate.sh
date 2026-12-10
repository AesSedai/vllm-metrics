# Source from the container entrypoint before starting Python.
# Preserve image-specific paths and any explicit plugin allowlist.
export PYTHONPATH="${FLEET_METRICS_PATH:-/opt/fleet-metrics}${PYTHONPATH:+:$PYTHONPATH}"
if [ "${VLLM_PLUGINS+x}" = x ]; then
  case ",${VLLM_PLUGINS}," in
    *,fleet_prefill,*) ;;
    *) export VLLM_PLUGINS="${VLLM_PLUGINS:+$VLLM_PLUGINS,}fleet_prefill" ;;
  esac
fi
