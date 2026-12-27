#!/usr/bin/env bash
# Starts IMAGE with no /models mount, so the entrypoint downloads and verifies the model itself, then runs test_smoke.py on it.
set -euo pipefail

image="${1:?usage: test_image.sh IMAGE}"
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
container=""
venv=""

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

container=$(docker run --detach --publish 127.0.0.1::8418 "$image")

running() {
  [ "$(docker inspect --format '{{.State.Running}}' "$container")" = true ]
}

# A container that has stopped has no port to ask for.
if ! running || ! address=$(docker port "$container" 8418/tcp) || [ -z "$address" ]; then
  echo "The container stopped as soon as it started." >&2
  exit 1
fi
url="http://${address}"

# The first start downloads the model, about 200 MB, before /health answers.
body=""
for try in $(seq 1 60); do
  if ! running; then
    echo "The container stopped before /health reported the model as loaded." >&2
    exit 1
  fi
  body=$(curl --silent --fail --max-time 5 "${url}/health" || true)
  case "$body" in *'"model_loaded":true'*) break ;; esac
  body=""
  sleep 5
done
if [ -z "$body" ]; then
  echo "/health did not report the model as loaded in 60 tries." >&2
  exit 1
fi
echo "Healthy after ${try} tries: ${body}"

venv=$(mktemp -d)
python3 -m venv "$venv"
"$venv/bin/pip" install --quiet --disable-pip-version-check requests pillow numpy
"$venv/bin/python" "$here/test_smoke.py" "$url"
