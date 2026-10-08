#!/usr/bin/env bash
# Smoke test for a running Gaia Sophia instance.
#
# Proves that every dashboard call really changes the scene / the sphere and
# that the matching event arrives in the live feed (/heartbeat/stream).
#
# Usage:
#   deploy/smoke.sh BASE_URL [USER PASSWORD]
#
#   BASE_URL   e.g. https://gaia.example.org or http://127.0.0.1:18000
#   USER       Basic Auth user     (or GAIA_SMOKE_USER)
#   PASSWORD   Basic Auth password (or GAIA_SMOKE_PASSWORD)
#
# Optional environment:
#   GAIA_SMOKE_TOOL_SECRET   also check that /tools/set_scene accepts this secret
#
# Exit codes: 0 = every check ok, 1 = at least one check failed,
#             2 = usage error or missing tool (curl/grep/sed).
#
# Needs only bash (3.2+), curl, grep and sed. Credentials and the tool secret are
# handed to curl through a config file in a private temp directory, never on the
# command line. The script changes the live scene and ends on "idle".

set -u

usage() {
  echo "usage: deploy/smoke.sh BASE_URL [USER PASSWORD]" >&2
  echo "       (or GAIA_SMOKE_USER / GAIA_SMOKE_PASSWORD; optional GAIA_SMOKE_TOOL_SECRET)" >&2
  exit 2
}

BASE_URL="${1:-}"
SMOKE_USER="${2:-${GAIA_SMOKE_USER:-}}"
SMOKE_PASSWORD="${3:-${GAIA_SMOKE_PASSWORD:-}}"
TOOL_SECRET="${GAIA_SMOKE_TOOL_SECRET:-}"

[ -n "${BASE_URL}" ] || usage
if [ -n "${SMOKE_USER}" ] && [ -z "${SMOKE_PASSWORD}" ]; then usage; fi
if [ -z "${SMOKE_USER}" ] && [ -n "${SMOKE_PASSWORD}" ]; then usage; fi
for tool in curl grep sed; do
  command -v "${tool}" >/dev/null 2>&1 || { echo "missing tool: ${tool}" >&2; exit 2; }
done
BASE_URL="${BASE_URL%/}"

TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/gaia-smoke.XXXXXX")" || { echo "mktemp failed" >&2; exit 2; }
chmod 700 "${TMP_DIR}"
STREAM_PID=""
STREAM_FILE="${TMP_DIR}/stream"
BODY_FILE="${TMP_DIR}/body"
AUTH_FILE=""
SECRET_FILE=""

cleanup() {
  if [ -n "${STREAM_PID}" ]; then
    kill "${STREAM_PID}" >/dev/null 2>&1
    wait "${STREAM_PID}" 2>/dev/null
  fi
  rm -rf "${TMP_DIR}"
}
trap cleanup EXIT
trap 'exit 130' INT TERM

# Quote a value for a curl config file ("..." with \ and " escaped).
curl_quote() {
  printf '"%s"' "$(printf '%s' "${1}" | sed -e 's/\\/\\\\/g' -e 's/"/\\"/g')"
}

if [ -n "${SMOKE_USER}" ]; then
  AUTH_FILE="${TMP_DIR}/auth.cfg"
  printf 'user = %s\n' "$(curl_quote "${SMOKE_USER}:${SMOKE_PASSWORD}")" > "${AUTH_FILE}"
fi
if [ -n "${TOOL_SECRET}" ]; then
  SECRET_FILE="${TMP_DIR}/secret.cfg"
  printf 'header = %s\n' "$(curl_quote "X-Gaia-Tool-Secret: ${TOOL_SECRET}")" > "${SECRET_FILE}"
fi

PASSED=0
FAILED=0
ok() { PASSED=$((PASSED + 1)); echo "ok   ${1}"; }
fail() { FAILED=$((FAILED + 1)); echo "FAIL ${1}"; }
note() { echo "     ${1}"; }

# req METHOD PATH AUTH(auth|noauth) [JSON_BODY] [CURL_CONFIG]
# Sets CODE to the HTTP status (000 = no answer); the body lands in BODY_FILE.
CODE="000"
req() {
  local method="${1}" path="${2}" auth="${3}" body="${4:-}" config="${5:-}"
  set -- -sS --max-time 20 -o "${BODY_FILE}" -w '%{http_code}' -X "${method}"
  if [ "${auth}" = "auth" ] && [ -n "${AUTH_FILE}" ]; then
    set -- "$@" -K "${AUTH_FILE}"
  fi
  if [ -n "${config}" ]; then
    set -- "$@" -K "${config}"
  fi
  if [ -n "${body}" ]; then
    set -- "$@" -H 'Content-Type: application/json' --data-binary "${body}"
  fi
  : > "${BODY_FILE}"
  CODE="$(curl "$@" "${BASE_URL}${path}" 2>"${TMP_DIR}/curl.err")" || true
  [ -n "${CODE}" ] || CODE="000"
}

expect() { # LABEL WANTED_CODE
  if [ "${CODE}" = "${2}" ]; then ok "${1} -> ${CODE}"; else fail "${1} -> ${CODE} (want ${2})"; fi
}

count_events() { # EVENT_TYPE -> number of such events captured so far
  local n
  n="$(grep -c "^event: ${1}\$" "${STREAM_FILE}" 2>/dev/null)"
  echo "${n:-0}"
}

# new_data_has EVENT_TYPE SKIP NEEDLE: does a data line of an event after the
# first SKIP events of that type contain NEEDLE (fixed string)?
new_data_has() {
  grep -A1 "^event: ${1}\$" "${STREAM_FILE}" 2>/dev/null \
    | grep '^data: ' \
    | sed -n "$((${2} + 1)),\$p" \
    | grep -F -q -- "${3}"
}

# wait_event EVENT_TYPE BEFORE NEEDLE: up to 5 s for a new event containing NEEDLE.
wait_event() {
  local i=0
  while [ "${i}" -lt 25 ]; do
    if [ "$(count_events "${1}")" -gt "${2}" ] && new_data_has "${1}" "${2}" "${3}"; then
      return 0
    fi
    sleep 0.2
    i=$((i + 1))
  done
  return 1
}

echo "Gaia smoke test against ${BASE_URL}"

# 1. Liveness probe, never behind a login.
req GET /healthz noauth
expect "1 GET /healthz without login" 200

# 2. Without a login the dashboard and its controls are closed.
if [ -n "${AUTH_FILE}" ]; then
  req GET /dashboard noauth
  expect "2 GET /dashboard without login" 401
  req POST /dashboard/control/set_scene noauth '{"scene":"idle","transition_seconds":2}'
  expect "2 POST /dashboard/control/set_scene without login" 401
else
  note "2 skipped: no USER/PASSWORD given (instance assumed to run without Basic Auth)"
fi

# 3. With the login: the page and the scene list.
req GET /dashboard auth
expect "3 GET /dashboard with login" 200
req GET /dashboard/config auth
SCENES=""
if [ "${CODE}" = "200" ]; then
  SCENES="$(grep -o '"name":"[^"]*"' "${BODY_FILE}" | sed -e 's/^"name":"//' -e 's/"$//')"
fi
SCENE_COUNT=0
for scene in ${SCENES}; do SCENE_COUNT=$((SCENE_COUNT + 1)); done
if [ "${SCENE_COUNT}" -ge 1 ]; then
  ok "3 GET /dashboard/config -> ${SCENE_COUNT} scenes: $(echo ${SCENES})"
else
  fail "3 GET /dashboard/config -> ${CODE}, no scenes found"
fi

# 4. Listen to the live feed in the background.
if [ -n "${AUTH_FILE}" ]; then
  curl -sN -K "${AUTH_FILE}" "${BASE_URL}/heartbeat/stream" > "${STREAM_FILE}" 2>/dev/null &
else
  curl -sN "${BASE_URL}/heartbeat/stream" > "${STREAM_FILE}" 2>/dev/null &
fi
STREAM_PID=$!
STREAM_OK=0
i=0
while [ "${i}" -lt 50 ]; do
  if grep -q '^event: vitals$' "${STREAM_FILE}" 2>/dev/null; then STREAM_OK=1; break; fi
  sleep 0.2
  i=$((i + 1))
done
if [ "${STREAM_OK}" = "1" ]; then
  ok "4 /heartbeat/stream delivers events (first vitals within 10 s)"
else
  fail "4 /heartbeat/stream: no 'event: vitals' within 10 s"
fi

# 5. Every scene, exactly as the dashboard sends it.
SCENES_OK=0
for scene in ${SCENES}; do
  before="$(count_events scene_changed)"
  req POST /dashboard/control/set_scene auth "{\"scene\":\"${scene}\",\"transition_seconds\":2}"
  if [ "${CODE}" != "200" ]; then
    fail "5 set_scene ${scene} -> ${CODE} (want 200)"
    continue
  fi
  if wait_event scene_changed "${before}" "\"scene\": \"${scene}\""; then
    SCENES_OK=$((SCENES_OK + 1))
    ok "5 set_scene ${scene} -> 200, scene_changed '${scene}' in the feed"
  else
    fail "5 set_scene ${scene} -> 200, but no scene_changed '${scene}' within 5 s"
  fi
done
note "5 scenes switched with scene_changed: ${SCENES_OK}/${SCENE_COUNT}"

# 6. Sphere effects.
sphere_check() { # LABEL JSON_BODY NEEDLE
  local before
  before="$(count_events sphere_changed)"
  req POST /dashboard/control/set_sphere auth "${2}"
  if [ "${CODE}" != "200" ]; then
    fail "6 set_sphere ${1} -> ${CODE} (want 200)"
  elif wait_event sphere_changed "${before}" "${3}"; then
    ok "6 set_sphere ${1} -> 200, sphere_changed with ${3} in the feed"
  else
    fail "6 set_sphere ${1} -> 200, but no sphere_changed with ${3} within 5 s"
  fi
}
sphere_check "color #ff3366" '{"color":"#ff3366"}' '"color": "#ff3366"'
sphere_check "effect sparkle" '{"effect":"sparkle"}' '"effect": "sparkle"'
sphere_check "brightness 0.6" '{"brightness":0.6}' '"brightness": 0.6'

# 7. The agent's tool endpoint keeps its own secret.
req POST /tools/set_scene noauth '{"scene":"idle","transition_seconds":2}'
expect "7 POST /tools/set_scene without tool secret" 401
if [ -n "${SECRET_FILE}" ]; then
  req POST /tools/set_scene noauth '{"scene":"idle","transition_seconds":2}' "${SECRET_FILE}"
  expect "7 POST /tools/set_scene with GAIA_SMOKE_TOOL_SECRET" 200
else
  note "7 tool secret check skipped (GAIA_SMOKE_TOOL_SECRET not set)"
fi

# 8. Status, then back to rest.
req GET /health auth
if [ "${CODE}" = "200" ]; then
  current="$(sed -n 's/.*"scene":{"scene":"\([^"]*\)".*/\1/p' "${BODY_FILE}")"
  chunks="$(sed -n 's/.*"knowledge":{"chunks":\([^}]*\)}.*/\1/p' "${BODY_FILE}")"
  ok "8 GET /health -> 200 (scene: ${current:-?}, knowledge.chunks: ${chunks:-?})"
else
  fail "8 GET /health -> ${CODE} (want 200)"
fi
req GET /talk/status auth
expect "8 GET /talk/status" 200
req POST /dashboard/control/set_scene auth '{"scene":"idle","transition_seconds":2}'
expect "8 set_scene idle (back to rest)" 200

echo "Summary: ${PASSED} ok, ${FAILED} failed"
[ "${FAILED}" -eq 0 ]
