#!/usr/bin/env bash
# Bottleneck-table (d476e7) wrapper for the rocprofv3 profile of the real Strata engine.
# Same as btnlk-docker-wrapper.sh, but when STRATA_PROFILE=1 it inserts rocprofv3 (kernel trace, CSV)
# in front of /bin-strata/strata and writes the trace into the mounted /work.
set -u
IMAGE=sha256:518cb8e6d34c833a4fac0062b9f451254ab550ffbf8bf429109c167710bda52c
NAME=${STRATA_CONTAINER_NAME:-strata-serve}
PROF_DIR=${STRATA_PROF_DIR:-/tmp/btnlk-prof}

sudo -n docker rm -f "$NAME" >/dev/null 2>&1 || true
mkdir -p "$PROF_DIR"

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

mem=()
case "${STRATA_MEM:-}" in
  "") ;;
  *) mem+=(-m "$STRATA_MEM" --memory-swap="$STRATA_MEM") ;;
esac

ep=/bin-strata/strata
cmd=()
if [ "${STRATA_PROFILE:-0}" = "1" ]; then
  extra+=(-v "$PROF_DIR":/work)
  ep=/opt/rocm-6.4.4/bin/rocprofv3
  # the image ships no libdw; the profiler's child needs it, so mount the host's copy
  mkdir -p /tmp/btnlk-prof-libs
  ln -sf /usr/lib/x86_64-linux-gnu/libdw.so.1 /tmp/btnlk-prof-libs/libdw.so.1
  extra+=(-v /usr/lib/x86_64-linux-gnu/libdw-0.190.so:/opt/rocm-6.4.4/lib/libdw.so.1:ro)
  cmd=(--kernel-trace --output-format csv -o /work/trace -- /bin-strata/strata)
fi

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
  -e LD_LIBRARY_PATH=/bin-strata:/opt/rocm-6.4.4/lib:/prof-libs \
  "${envargs[@]}" \
  --entrypoint "$ep" "$IMAGE" "${cmd[@]}" "$@"
