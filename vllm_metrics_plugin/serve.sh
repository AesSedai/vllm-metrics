#!/bin/sh
# Run this after any image-specific shell initialization, immediately before vLLM.
set -eu
plugin_dir=${FLEET_METRICS_PATH:-/opt/fleet-metrics}
case "$1" in
    */python|*/python3) interpreter=$1 ;;
    *) bindir=$(dirname "$(command -v "$1")")
       interpreter=$bindir/python3
       if [ ! -x "$interpreter" ]; then interpreter=python3; fi ;;
esac

# The synthetic counters used by the probe must stay out of the live metrics store.
if (
    unset PROMETHEUS_MULTIPROC_DIR prometheus_multiproc_dir
    . "$plugin_dir/activate.sh"
    exec "$interpreter" "$plugin_dir/check.py"
); then
    . "$plugin_dir/activate.sh"
    set -- "$@" --enable-logging-iteration-details
else
    echo "Fleet prefill metrics unavailable for this image; continuing with native vLLM metrics." >&2
fi
exec "$@"
