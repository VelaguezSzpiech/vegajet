#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# Idempotent private installer for vegajet-vllm-plugin + pinned ttdxq/gfx906-vllm assets.
# Never modifies system libraries, native VegaJet, or global site-packages.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
VENV_DIR="${VEGAJET_VENV_DIR:-/srv/dev-bulk/builds/vj-product-8h-20261213-1125Z/venv}"
ASSETS_DIR="${VEGAJET_ASSETS_DIR:-/srv/dev-bulk/builds/vj-product-8h-20261213-1125Z/assets}"
ROCM_DIR="${ROCM_HOME:-/srv/dev-bulk/builds/vj-product-8h-20261213-1125Z/rocm-10.2}"
TENSILE_DIR="${ROCBLAS_TENSILE_LIBPATH:-/srv/dev/opt/therock-7.12/lib/rocblas/library}"
MODEL_DIR="${VEGAJET_MODEL_DIR:-${AI_MODELS:-/srv/ai/models}/qwen/qwen4-35b-a3b/unsloth/UD-Q4_K_XL}"
PYTHON_BIN="${VEGAJET_PYTHON_BIN:-}"
if [[ -z "$PYTHON_BIN" ]]; then
    if [[ -x "/srv/dev-bulk/builds/vj-product-8h-20261213-1125Z/py311-glibc243/bin/python3.11" ]]; then
        PYTHON_BIN="/srv/dev-bulk/builds/vj-product-8h-20261213-1125Z/py311-glibc243/bin/python3.11"
    else
        PYTHON_BIN="3.11"
    fi
fi
MANIFEST="$SCRIPT_DIR/manifests/Assets.sha256"
CHECK_ONLY=0
UNINSTALL=0
ALLOW_OFFLINE_ABI=0

usage() {
    cat <<EOF
Usage: $0 [options]
  --venv-dir PATH          Private Python 3.11 venv path (default: $VENV_DIR)
  --assets-dir PATH        Directory containing the 6 verified release assets
  --rocm-dir PATH          ROCm 10.2 root (default: $ROCM_DIR)
  --model-dir PATH         Qwen4-35B-A3B GGUF directory
  --allow-offline-abi      Install wheel/deps into private venv even if ROCm 10.2 is absent on host
  --check                  Verify installation & ABI without side effects
  --uninstall              Cleanly remove private venv and runtime marker
  -h, --help               Show this help
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --venv-dir) VENV_DIR="$2"; shift 2;;
        --assets-dir) ASSETS_DIR="$2"; shift 2;;
        --rocm-dir) ROCM_DIR="$2"; shift 2;;
        --tensile-dir) TENSILE_DIR="$2"; shift 2;;
        --model-dir) MODEL_DIR="$2"; shift 2;;
        --python-bin) PYTHON_BIN="$2"; shift 2;;
        --allow-offline-abi) ALLOW_OFFLINE_ABI=1; shift;;
        --check) CHECK_ONLY=1; shift;;
        --uninstall) UNINSTALL=1; shift;;
        -h|--help) usage; exit 0;;
        *) echo "Unknown argument: $1" >&2; exit 2;;
    esac
done

die() { echo "ERROR: $*" >&2; exit 1; }

if [[ "$CHECK_ONLY" -eq 1 && "$UNINSTALL" -eq 1 ]]; then
    die "--check and --uninstall are mutually exclusive"
fi

if [[ "$UNINSTALL" -eq 1 ]]; then
    if [[ -d "$VENV_DIR" && -f "$VENV_DIR/.vegajet-product-venv" ]]; then
        rm -rf -- "$VENV_DIR"
        echo "Uninstalled private runtime: $VENV_DIR"
    elif [[ -d "$VENV_DIR" ]]; then
        die "Refusing to remove $VENV_DIR (missing .vegajet-product-venv marker)"
    else
        echo "Nothing to uninstall at $VENV_DIR"
    fi
    exit 0
fi

[[ "$(uname -s)" == Linux && "$(uname -m)" == x86_64 ]] || die "Linux x86_64 required"
command -v uv >/dev/null || die "uv is required"
if [[ "$PYTHON_BIN" == "3.11" ]]; then
    command -v python3.11 >/dev/null || die "python3.11 is required"
else
    [[ -x "$PYTHON_BIN" ]] || die "Selected Python interpreter not executable: $PYTHON_BIN"
fi

if [[ "$CHECK_ONLY" -eq 1 ]]; then
    [[ -x "$VENV_DIR/bin/python" ]] || die "Private venv not installed at $VENV_DIR"
    exec "$VENV_DIR/bin/python" "$SCRIPT_DIR/scripts/preflight.py" \
        --rocm-dir "$ROCM_DIR" \
        --model-dir "$MODEL_DIR" \
        --assets-dir "$ASSETS_DIR" \
        --manifest "$MANIFEST"
fi

# 1. Verify all 6 prebuilt assets against SHA256 manifest
[[ -d "$ASSETS_DIR" ]] || die "Assets directory not found: $ASSETS_DIR"
[[ -f "$MANIFEST" ]] || die "Assets manifest not found: $MANIFEST"
(cd "$ASSETS_DIR" && sha256sum -c "$MANIFEST") || die "Asset SHA256 verification failed"

# 2. Check ROCm 10.2 ABI unless explicitly allowed for offline CPU packaging
if [[ ! -r "$ROCM_DIR/lib/libamd_smi.so.27" || ! -r "$ROCM_DIR/lib/librocsolver.so.0" ]]; then
    if [[ "$ALLOW_OFFLINE_ABI" -ne 1 ]]; then
        die "ROCm 10.2 ABI missing under $ROCM_DIR (need libamd_smi.so.27 and librocsolver.so.0). Pass --allow-offline-abi for CPU-only packaging/testing."
    else
        echo "WARNING: ROCm 10.2 ABI absent under $ROCM_DIR; proceeding with CPU-only offline install." >&2
    fi
fi

# 3. Verify model shards exist (no downloads)
for shard in Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf; do
    [[ -f "$MODEL_DIR/$shard" ]] || die "Missing model shard: $MODEL_DIR/$shard"
done

# 4. Build native HSACO + adapter if missing and build plugin wheel
if [[ ! -f "$SCRIPT_DIR/src/vegajet_vllm_plugin/artifacts/vj_qwen4_moe_gfx906.hsaco" || ! -f "$SCRIPT_DIR/src/vegajet_vllm_plugin/artifacts/libvj_qwen4_moe.so" ]]; then
    python3 "$SCRIPT_DIR/scripts/build_native.py"
fi

# 5. Create private Python 3.11 venv idempotently (refuse unowned non-empty dirs!)
if [[ -d "$VENV_DIR" && ! -f "$VENV_DIR/.vegajet-product-venv" ]]; then
    if [[ -n "$(ls -A "$VENV_DIR" 2>/dev/null)" ]]; then
        die "Refusing to install into non-empty unowned directory: $VENV_DIR"
    fi
fi
mkdir -p "$VENV_DIR"
touch "$VENV_DIR/.vegajet-product-venv"
if [[ ! -x "$VENV_DIR/bin/python" ]]; then
    uv venv --no-project --allow-existing --python "$PYTHON_BIN" "$VENV_DIR"
fi

# 6. Safely extract RCCL archive (reject path traversal)
RCCL_ARCHIVE="$ASSETS_DIR/rccl-gfx906-2.32.3-rocm10.2.tar.gz"
RCCL_DIR="$VENV_DIR/rccl-2.32.3"
"$VENV_DIR/bin/python" - "$RCCL_ARCHIVE" <<'PY'
import sys, tarfile
with tarfile.open(sys.argv[1]) as tf:
    for m in tf.getmembers():
        if m.name.startswith("/") or ".." in m.name.split("/"):
            raise SystemExit(f"Unsafe tar member: {m.name}")
PY
mkdir -p "$RCCL_DIR"
tar -xzf "$RCCL_ARCHIVE" --no-same-owner --no-same-permissions --strip-components=1 -C "$RCCL_DIR"
[[ -r "$RCCL_DIR/lib/librccl.so" && -r "$RCCL_DIR/lib/librccl.so.1" ]] || die "RCCL archive missing librccl.so"

# 7. Install verified stock wheels + amdsmi==27.2.0
uv pip install --link-mode=copy --python "$VENV_DIR/bin/python" \
    "$ASSETS_DIR/vllm-0.26.1rc1.dev6705+g32b28fcf0f.rocm102.gfx906-cp311-cp311-linux_x86_64.whl" \
    "$ASSETS_DIR/torch-2.15.0+rocm10.2.0.gfx906-cp311-cp311-linux_x86_64.whl" \
    "$ASSETS_DIR/torchvision-0.29.2+rocm10.2.0.gfx906-py3-none-linux_x86_64.whl" \
    "$ASSETS_DIR/torchaudio-2.11.1+rocm10.2.0.gfx906-py3-none-linux_x86_64.whl" \
    "$ASSETS_DIR/triton-3.9.0+git0a6e13e6.rocm10.2.0-cp311-cp311-linux_x86_64.whl" \
    "amdsmi==27.2.0" "pytest>=8,<9" "httpx>=0.27" "build>=1.2" "wheel>=0.43"

# 8. Build and install vegajet-vllm-plugin wheel (isolated wheel artifact in private dist dir)
WHEEL_OUT="$VENV_DIR/wheels"
mkdir -p "$WHEEL_OUT"
rm -f "$WHEEL_OUT"/vegajet_vllm_plugin-*.whl
"$VENV_DIR/bin/python" -m build --wheel --no-isolation --outdir "$WHEEL_OUT" "$SCRIPT_DIR"
shopt -s nullglob
PLUGIN_WHL=("$WHEEL_OUT"/vegajet_vllm_plugin-*.whl)
shopt -u nullglob
[[ "${#PLUGIN_WHL[@]}" -eq 1 && -f "${PLUGIN_WHL[0]}" ]] || die "Expected 1 plugin wheel, found ${#PLUGIN_WHL[@]}"
uv pip install --link-mode=copy --force-reinstall --no-deps --python "$VENV_DIR/bin/python" "${PLUGIN_WHL[0]}"

# 9. Write private runtime env & vllm-gfx906 launcher wrapper
cat > "$VENV_DIR/bin/.gfx906-env" <<ENVEOF
export ROCM_HOME=$(printf '%q' "$ROCM_DIR")
export ROCM_PATH="\$ROCM_HOME"
export ROCBLAS_TENSILE_LIBPATH=$(printf '%q' "$TENSILE_DIR")
export VLLM_NCCL_SO_PATH=$(printf '%q' "$RCCL_DIR/lib/librccl.so")
export PATH=$(printf '%q' "$VENV_DIR/bin"):"\$ROCM_HOME/bin:\$PATH"
export LD_LIBRARY_PATH=$(printf '%q' "$RCCL_DIR/lib"):"\$ROCM_HOME/lib\${LD_LIBRARY_PATH:+:\$LD_LIBRARY_PATH}"
export TRITON_LIBHIP_PATH="\$ROCM_HOME/lib/libamdhip64.so"
export PYTHONPATH="\$ROCM_HOME/share/amd_smi\${PYTHONPATH:+:\$PYTHONPATH}"
export VEGAJET_MODEL_DIR=$(printf '%q' "$MODEL_DIR")
ENVEOF

cat > "$VENV_DIR/bin/vllm-gfx906" <<'WRAPEOF'
#!/usr/bin/env bash
set -euo pipefail
bin_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
# shellcheck source=/dev/null
source "$bin_dir/.gfx906-env"
exec "$bin_dir/vllm" "$@"
WRAPEOF
chmod +x "$VENV_DIR/bin/vllm-gfx906"

# 10. Record transitive lockfile
uv pip freeze --python "$VENV_DIR/bin/python" > "$VENV_DIR/requirements.lock"
echo "Install complete: $VENV_DIR (wheel: ${PLUGIN_WHL[0]})"
