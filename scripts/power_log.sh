#!/usr/bin/env bash
# Log Jetson power/utilisation while an experiment runs (run on each Jetson, in its own terminal).
# Usage: scripts/power_log.sh results/<run-id>/tegrastats_<device>.log [interval_ms]
# Stop with Ctrl+C. Align with the CSVs using the timestamps tegrastats prints.
set -euo pipefail
OUT=${1:?log path required}
INTERVAL=${2:-100}
mkdir -p "$(dirname "$OUT")"
echo "logging to $OUT every ${INTERVAL} ms (Ctrl+C to stop)"
sudo tegrastats --interval "$INTERVAL" --logfile "$OUT"
