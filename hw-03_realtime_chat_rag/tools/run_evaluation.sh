#!/bin/sh
set -eu

root=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
cd "$root"
docker image inspect nimbusdesk-hw03-app:0.1.0 >/dev/null
mkdir -p reports/runs
output=$(mktemp -d "$root/reports/runs/eval-XXXXXXXX")
project="nimbus-eval-$(basename "$output" | tr '[:upper:]' '[:lower:]')"
revision=$(git rev-parse HEAD)
dirty=$(git status --porcelain -- .)

compose() {
    docker compose -f compose.yaml -f tools/compose.eval.yaml -p "$project" "$@"
}
cleanup() {
    compose down --volumes --remove-orphans >&2
    rmdir "$output" 2>/dev/null || true
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
echo "Результаты прогона: $output"
compose up --no-build --pull never --wait db qdrant domain
compose run -T --rm --no-deps --user "$(id -u):$(id -g)" \
    -e PGHOST=db -e NIMBUS_DOMAIN_URL=http://domain:8000 -e QDRANT_URL=http://qdrant:6333 \
    -e NIMBUS_EVAL_ISOLATED="$project" \
    -v "$root/agent:/app/agent:ro" -v "$root/nimbusdesk:/app/nimbusdesk:ro" \
    -v "$root/config:/app/config:ro" -v "$root/data:/app/data:ro" -v "$root/tools:/app/tools:ro" \
    -v "$root/uv.lock:/app/uv.lock:ro" -v "$output:/results" \
    agent -m tools.evaluate --output /results --revision "$revision" --dirty "$dirty" "$@"
