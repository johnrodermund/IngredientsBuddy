#!/usr/bin/env bash
# Nightly Postgres dump, kept 7 days. Lightsail's daily snapshot then carries the dump off the box.
set -euo pipefail
umask 077  # dumps (and their .tmp) readable by root only
cd "$(dirname "$0")/.."
dir=/var/backups/ib
mkdir -p "$dir"
out="$dir/$(date +%F).sql.gz"
docker compose -f deploy/compose.prod.yml exec -T db pg_dump -U ib ingredientsbuddy | gzip > "$out.tmp"
mv "$out.tmp" "$out"
find "$dir" -name '*.sql.gz' -mtime +7 -delete
