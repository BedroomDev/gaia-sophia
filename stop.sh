#!/usr/bin/env bash
# Stop Gaia Sophia — only the server this checkout started, never anything else.
#
# 1. The PID in <GAIA_DATA_DIR>/gaia-server.pid (written by gaia-server) gets TERM, up to
#    10 s to shut down gracefully, then KILL.
# 2. Without a usable PID file: whatever listens on the port — but only if its
#    command line is a gaia-server.  No `pkill -f`: that hits unrelated shells.
#
# Port: $GAIA_PORT, else GAIA_PORT= from .env, else 8000.
# Data dir: $GAIA_DATA_DIR, else GAIA_DATA_DIR= from .env, else data.
set -u
cd "$(dirname "$0")"

# env_value NAME DEFAULT: environment, else last NAME= line of .env, else DEFAULT.
env_value() {
  local name=$1 default=$2 value="${!1:-}"
  if [ -n "$value" ]; then
    echo "$value"
    return
  fi
  if [ -f .env ]; then
    value=$(grep -E "^[[:space:]]*${name}=" .env | tail -n 1 | cut -d= -f2- | tr -d ' "'"'"'\r')
  fi
  echo "${value:-$default}"
}

PID_FILE="$(env_value GAIA_DATA_DIR data)/gaia-server.pid"

port() { env_value GAIA_PORT 8000; }

alive() { kill -0 "$1" 2>/dev/null; }

is_gaia() {
  local cmd
  cmd=$(ps -p "$1" -o command= 2>/dev/null) || return 1
  case "$cmd" in
    *gaia-server*|*gaia.main*) return 0 ;;
    *) return 1 ;;
  esac
}

stop_pid() {
  local pid=$1 waited=0
  echo "Stopping Gaia (pid $pid)…"
  kill -TERM "$pid" 2>/dev/null || return 0
  while alive "$pid" && [ "$waited" -lt 20 ]; do
    sleep 0.5
    waited=$((waited + 1))
  done
  if alive "$pid"; then
    echo "Still running after 10 s — killing pid $pid."
    kill -KILL "$pid" 2>/dev/null || true
  fi
}

PORT=$(port)
stopped=0

if [ -f "$PID_FILE" ]; then
  pid=$(tr -cd '0-9' < "$PID_FILE")
  if [ -n "$pid" ] && alive "$pid" && is_gaia "$pid"; then
    stop_pid "$pid"
    stopped=1
  fi
  rm -f "$PID_FILE"
fi

if command -v lsof >/dev/null 2>&1; then
  for pid in $(lsof -ti "tcp:$PORT" -sTCP:LISTEN 2>/dev/null); do
    if is_gaia "$pid"; then
      stop_pid "$pid"
      stopped=1
    else
      echo "Port $PORT is held by pid $pid, which is not Gaia — leaving it alone."
    fi
  done
fi

if [ "$stopped" -eq 1 ]; then
  echo "Gaia stopped."
else
  echo "Gaia was not running."
fi
