#!/usr/bin/env bash
# Gaia Sophia — full run (voice + dashboard; the heartbeat follows GAIA_HEARTBEAT_ENABLED in .env)
# Port: $GAIA_PORT, else GAIA_PORT= from .env, else 8000 (e.g. GAIA_PORT=8010 ./run.sh).
set -u
cd "$(dirname "$0")"

if [ -z "${GAIA_PORT:-}" ] && [ -f .env ]; then
  GAIA_PORT=$(grep -E '^[[:space:]]*GAIA_PORT=' .env | tail -n 1 | cut -d= -f2- | tr -d ' "'"'"'\r')
fi
PORT="${GAIA_PORT:-8000}"

./stop.sh

# Wait for the port to come free (an old server may still be closing streams).
waited=0
while command -v lsof >/dev/null 2>&1 && lsof -ti "tcp:$PORT" -sTCP:LISTEN >/dev/null 2>&1; do
  if [ "$waited" -ge 30 ]; then
    echo "Port ${PORT} is still in use by another program — try GAIA_PORT=<free port> ./run.sh" >&2
    exit 1
  fi
  sleep 0.5
  waited=$((waited + 1))
done

echo "Starting Gaia on port ${PORT}…"
echo "  dashboard  → http://localhost:${PORT}/dashboard"
echo "  sphere     → http://localhost:${PORT}/sphere"
echo "  projection → http://localhost:${PORT}/projection"
GAIA_PORT="$PORT" GAIA_VOICE_ENABLED=true exec uv run gaia-server
