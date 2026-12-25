#!/bin/sh
# Back up the database and every stored file into one directory. Usage: deploy/backup.sh DIR
# The database goes first: files are never changed, so all files it refers to exist.
set -eu
out="$1/$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p "$out"
# Workers remove files that are no longer needed; hold them until both parts are copied.
docker compose pause worker
trap 'docker compose unpause worker' EXIT
docker compose exec -T db pg_dump -U empirica --format=custom empirica > "$out/database.dump"
docker compose exec -T api tar -C /data -cf - blobs > "$out/blobs.tar"
(cd "$out" && sha256sum database.dump blobs.tar > SHA256SUMS)
echo "$out"
