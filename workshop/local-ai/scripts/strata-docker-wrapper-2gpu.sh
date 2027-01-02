#!/usr/bin/env bash
# Docker stdio wrapper for the Strata engine (serve.server spawns `exe --serve ...`).
# Host paths are mounted at identical container paths, so config args are host paths.
set -u
IMAGE=sha256:518cb8e6d34c833a4fac0062b9f451254ab550ffbf8bf429109c167710bda52c
NAME=${STRATA_CONTAINER_NAME:-strata-serve}

# Also protect launches outside the systemd user unit, before touching Docker.
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
for flag in TRIPPED NO-GPU-STOP; do
  if [[ -e "$ROOT/run/$flag" ]]; then
    echo "Refusing Strata start: $ROOT/run/$flag is present" >&2
    exit 1
  fi
done

sudo -n docker rm -f "$NAME" >/dev/null 2>&1 || true

envargs=()
while IFS= read -r kv; do
  case "$kv" in
    STRATA_*|HIP_VISIBLE_DEVICES) envargs+=(-e "$kv") ;;
  esac
done < <(env)

if [[ -n ${STRATA_PROFILE_DIR:-} ]]; then
  # Opt-in profiling. Verified against the pinned image: this rocprofv2 rejects
  # `-fi1000` (needs `-fi 1000`) and rejects a `--` separator; the app and its
  # args are passed positionally. Only the profile dir is bound writable.
  [[ $STRATA_PROFILE_DIR == /* ]] || {
    echo "Refusing Strata start: STRATA_PROFILE_DIR must be an absolute path" >&2
    exit 1
  }
  mkdir -p "$STRATA_PROFILE_DIR"
  # rocprofv2 prints an unconditional 3-line deprecation banner on stdout before
  # exec'ing the engine; drop those lines so the engine stdout protocol stays
  # clean (image pinned, banner stable). Exit code kept via PIPESTATUS.
  sudo -n docker run -i --rm --init --name "$NAME" --network host \
    --user 1000:1000 --group-add 992 --group-add 44 \
    --device=/dev/kfd --device=/dev/dri --ipc=host --ulimit memlock=-1 \
    -v $HOME/src/strata-0.2.12/build-gfx906:/bin-strata:ro \
    -v $HOME/src/strata-native:$HOME/src/strata-native:ro \
    -v $MNT/d/LocalAI/models:$MNT/d/LocalAI/models:ro \
    -v $MNT/ai-active/LocalAI/models:$MNT/ai-active/LocalAI/models:ro \
    -v $HOME/LocalAI-models:$HOME/LocalAI-models:ro \
    -v "$STRATA_PROFILE_DIR":/profile \
    -e HSA_OVERRIDE_GFX_VERSION=9.0.6 \
    -e LD_LIBRARY_PATH=/bin-strata:/opt/rocm-6.4.4/lib \
    "${envargs[@]}" \
    --entrypoint /opt/rocm-6.4.4/bin/rocprofv2 "$IMAGE" \
    --kernel-trace --hsa-trace --plugin file -fi 1000 -d /profile \
    /bin-strata/strata "$@" | tail -n +4
  status=${PIPESTATUS[0]}
else
  sudo -n docker run -i --rm --init --name "$NAME" --network host \
    --user 1000:1000 --group-add 992 --group-add 44 \
    --device=/dev/kfd --device=/dev/dri --ipc=host --ulimit memlock=-1 \
    -v $HOME/src/strata-0.2.12/build-gfx906:/bin-strata:ro \
    -v $HOME/src/strata-native:$HOME/src/strata-native:ro \
    -v $MNT/d/LocalAI/models:$MNT/d/LocalAI/models:ro \
    -v $MNT/ai-active/LocalAI/models:$MNT/ai-active/LocalAI/models:ro \
    -v $HOME/LocalAI-models:$HOME/LocalAI-models:ro \
    -e HSA_OVERRIDE_GFX_VERSION=9.0.6 \
    -e LD_LIBRARY_PATH=/bin-strata:/opt/rocm-6.4.4/lib \
    "${envargs[@]}" \
    --entrypoint /bin-strata/strata "$IMAGE" "$@"
  status=$?
fi
# Native watchdog aborts (134) and segmentation faults (139) must not restart-loop.
if [[ $status == 134 || $status == 139 ]]; then
  python3 - "$ROOT/run/TRIPPED" "$status" <<'PY'
import os, sys, time
try:
    fd = os.open(sys.argv[1], os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
except FileExistsError:
    pass
else:
    with os.fdopen(fd, "w") as out:
        out.write(f"{time.time():.0f} Strata engine failure exit={sys.argv[2]}; inspect engine watchdog log\n")
        out.flush()
        os.fsync(out.fileno())
PY
fi
exit "$status"
