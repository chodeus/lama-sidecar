#!/usr/bin/env bash
# Starts IMAGE with no /models mount, so the entrypoint downloads and verifies the model itself, and runs test_smoke.py on it.
# Then restarts the container, which must come up again with the model it already holds.
set -euo pipefail

image="${1:?usage: test_image.sh IMAGE}"
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
container=""
venv=""
url=""

cleanup() {
  local code=$?
  if [ -n "$container" ]; then
    if [ "$code" -ne 0 ]; then
      echo "--- the last lines of the container's log" >&2
      docker logs --tail 60 "$container" >&2 || true
    fi
    docker rm --force --volumes "$container" > /dev/null || true
  fi
  if [ -n "$venv" ]; then rm -rf "$venv"; fi
}
trap cleanup EXIT

running() {
  [ "$(docker inspect --format '{{.State.Running}}' "$container")" = true ]
}

# Sets url to the container's address once /health there reports the model as loaded. $1 names the start in the messages.
await_health() {
  local start="$1" address body="" try
  address=$(docker port "$container" 8418/tcp) || address=""
  if [ -z "$address" ]; then
    if running; then
      echo "Docker gave no address for port 8418 after ${start}." >&2
    else
      echo "The container stopped right after ${start}." >&2
    fi
    exit 1
  fi
  url="http://${address}"
  for try in $(seq 1 60); do
    if ! running; then
      echo "After ${start}, the container stopped before /health reported the model as loaded." >&2
      exit 1
    fi
    body=$(curl --silent --fail --max-time 5 "${url}/health" || true)
    case "$body" in *'"model_loaded":true'*) break ;; esac
    body=""
    sleep 5
  done
  if [ -z "$body" ]; then
    echo "After ${start}, /health did not report the model as loaded in 60 tries." >&2
    exit 1
  fi
  echo "Healthy after ${start}, in ${try} tries: ${body}"
}

container=$(docker run --detach --publish 127.0.0.1::8418 "$image")
# The first start downloads the model, about 200 MB, before /health answers.
await_health "the first start"

venv=$(mktemp -d)
python3 -m venv "$venv"
"$venv/bin/pip" install --quiet --disable-pip-version-check requests pillow numpy
"$venv/bin/python" "$here/test_smoke.py" "$url"

# The published port can change with the restart, so the address is read again.
docker restart "$container" > /dev/null
await_health "the restart"
