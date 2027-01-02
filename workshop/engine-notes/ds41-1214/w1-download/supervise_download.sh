#!/usr/bin/env bash
# Supervisor for download_ds41_1214.py: keeps the (resumable) downloader running
# until it exits 0, i.e. until all 85 files are byte-size verified and the
# engram symlinks resolve. Each re-run resumes from the bytes already on disk,
# so a restart costs nothing but the in-flight partial chunks.
#
# Usage: nice -n 10 ./supervise_download.sh
set -u

WORK="/srv/dev-bulk/builds/vj-ds41-1214/w1-download"
SLEEP_BETWEEN=60
attempt=0

cd "$WORK" || exit 1

while :; do
  attempt=$((attempt + 1))
  echo "[$(date '+%Y-%m-%d %H:%M:%S')] supervisor: attempt $attempt starting" >> "$WORK/supervisor.log"

  nice -n 10 python3 "$WORK/download_ds41_1214.py"
  rc=$?

  echo "[$(date '+%Y-%m-%d %H:%M:%S')] supervisor: attempt $attempt exited rc=$rc" >> "$WORK/supervisor.log"

  if [ "$rc" -eq 0 ]; then
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] supervisor: complete, exiting" >> "$WORK/supervisor.log"
    exit 0
  fi

  echo "[$(date '+%Y-%m-%d %H:%M:%S')] supervisor: retrying in ${SLEEP_BETWEEN}s" >> "$WORK/supervisor.log"
  sleep "$SLEEP_BETWEEN"
done
