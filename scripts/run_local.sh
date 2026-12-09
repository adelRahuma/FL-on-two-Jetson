#!/usr/bin/env bash
# Smoke test on one machine: server + 2 clients for each mode.
# Usage: scripts/run_local.sh [rounds] [dim] [rekey_every]
set -euo pipefail
cd "$(dirname "$0")/.."
ROUNDS=${1:-3}
DIM=${2:-784}
REKEY=${3:-2}
RUN="local-$(date +%Y%m%d-%H%M%S)"
[ -f psk.bin ] || python3 scripts/make_psk.py psk.bin

for MODE in none classical hybrid; do
  echo "=== mode=$MODE rounds=$ROUNDS dim=$DIM rekey_every=$REKEY ==="
  python3 server.py --mode "$MODE" --rounds "$ROUNDS" --dim "$DIM" --psk-file psk.bin \
      --flower-addr 127.0.0.1:8080 --key-host 127.0.0.1 --run-id "$RUN/$MODE" > "/tmp/pqfl_server_$MODE.log" 2>&1 &
  SPID=$!
  sleep 4
  for i in 0 1; do
    python3 client.py --mode "$MODE" --client-id "c$i" --partition "$i" --dim "$DIM" \
        --rekey-every "$REKEY" --psk-file psk.bin --run-id "$RUN/$MODE" > "/tmp/pqfl_client_${MODE}_$i.log" 2>&1 &
  done
  wait "$SPID"
  sleep 2
  grep -E "round [0-9]+: loss" "/tmp/pqfl_server_$MODE.log" | tail -n 2 || true
done
echo "CSV logs in results/$RUN/"
