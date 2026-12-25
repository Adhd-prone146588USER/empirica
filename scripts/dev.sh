#!/bin/sh
# Start the API, one worker and the web application for development. Ctrl-C stops all three.
set -eu
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1
empirica-server migrate
trap 'kill 0' INT TERM EXIT
empirica-server serve --port 8000 &
empirica-worker &
(cd web && { [ -d node_modules ] || npm ci; } && npm run dev) &
wait
