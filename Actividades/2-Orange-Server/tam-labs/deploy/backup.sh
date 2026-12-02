#!/usr/bin/env bash
# Respaldo diario de PostgreSQL. Instalar en /etc/cron.d/tam-backup:
#   17 3 * * * root /srv/apps/tam-labs/deploy/backup.sh >> /var/log/tam-backup.log 2>&1
set -euo pipefail
DIR=/srv/apps/tam-labs
mkdir -p "$DIR/backups"
set -a
# shellcheck disable=SC1091
. "$DIR/db.env"
set +a
STAMP=$(date +%Y%m%d-%H%M)
docker exec tam-db pg_dump -U "$POSTGRES_USER" -d "$POSTGRES_DB" -Fc \
  > "$DIR/backups/tam-$STAMP.dump"
find "$DIR/backups" -name 'tam-*.dump' -mtime +7 -delete
