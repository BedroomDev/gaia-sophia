#!/usr/bin/env bash
# Gaia Sophia — full run (voice + heartbeat + dashboard)
cd "$(dirname "$0")"
pkill -f gaia-server 2>/dev/null; sleep 1
echo "Starting Gaia…  dashboard → http://localhost:8000/dashboard"
GAIA_VOICE_ENABLED=true exec uv run gaia-server
