#!/usr/bin/env bash
# Bottleneck-table (d476e7) storage-path wrapper: strata-docker-wrapper.sh plus one extra
# read-only mount so a model copy on another filesystem is visible at its host path.
# STRATA_MODEL_MOUNT=<host dir> is passed through the config's "env" block.
set -u
IMAGE=sha256:518cb8e6d34c833a4fac0062b9f451254ab550ffbf8bf429109c167710bda52c
NAME=${STRATA_CONTAINER_NAME:-strata-serve}

sudo -n docker rm -f "$NAME" >/dev/null 2>&1 || true

envargs=()
extra=()
while IFS= read -r kv; do
  case "$kv" in
    STRATA_*) envargs+=(-e "$kv") ;;
  esac
done < <(env)

case "${STRATA_MODEL_MOUNT:-}" in
  "") ;;
  *) extra+=(-v "$STRATA_MODEL_MOUNT:$STRATA_MODEL_MOUNT:ro") ;;
esac

# Bound the page cache the engine may claim (it charges file-backed pages to this cgroup), so a
# 27 GB model load reclaims inside the container instead of evicting the desktop's pages.
mem=()
case "${STRATA_MEM:-}" in
  "") ;;
  *) mem+=(-m "$STRATA_MEM" --memory-swap="$STRATA_MEM") ;;
esac

exec sudo -n docker run -i --rm --init --name "$NAME" --network host \
  --user 1000:1000 --group-add 992 --group-add 44 \
  --device=/dev/kfd --device=/dev/dri --ipc=host --ulimit memlock=-1 \
  -v $HOME/src/strata-0.2.12/build-gfx906:/bin-strata:ro \
  -v $HOME/src/strata-native:$HOME/src/strata-native:ro \
  -v $MNT/d/LocalAI/models:$MNT/d/LocalAI/models:ro \
  -v $HOME/LocalAI-models:$HOME/LocalAI-models:ro \
  "${extra[@]}" \
  "${mem[@]}" \
  -e HSA_OVERRIDE_GFX_VERSION=9.0.6 \
  -e LD_LIBRARY_PATH=/bin-strata:/opt/rocm-6.4.4/lib \
  "${envargs[@]}" \
  --entrypoint /bin-strata/strata "$IMAGE" "$@"
