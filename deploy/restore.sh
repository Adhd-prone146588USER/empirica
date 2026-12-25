#!/bin/sh
# Restore a backup into a running, EMPTY installation. Usage: deploy/restore.sh BACKUP_DIR
set -eu
(cd "$1" && sha256sum -c SHA256SUMS)
users=$(docker compose exec -T db psql -U empirica -tAc "select count(*) from users" empirica)
[ "$users" = 0 ] || { echo "refusing: this installation already has $users users" >&2; exit 1; }
docker compose stop api worker
docker compose exec -T db pg_restore -U empirica --clean --if-exists --single-transaction \
  -d empirica < "$1/database.dump"
docker compose run --rm -T --no-deps --entrypoint tar api -C /data -xf - < "$1/blobs.tar"
docker compose run --rm migrate
docker compose start api worker
