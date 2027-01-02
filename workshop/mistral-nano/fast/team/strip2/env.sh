export TMPDIR="$PWD/tmp" TMP="$PWD/tmp" TEMP="$PWD/tmp" VJ_ALLOW_GPU=0 CCACHE_DISABLE=1 PYTHONDONTWRITEBYTECODE=1
export VJ_THEROCK=/srv/dev/opt/therock-7.12
export P=/srv/dev/projects/m5n-fast B=/srv/dev-bulk/builds/m5n/fast
export PATH="$VJ_THEROCK/bin:$VJ_THEROCK/lib/llvm/bin:$PATH"
export D=$PWD
export XDG_CACHE_HOME=$TMPDIR/cache HOME=$TMPDIR
build() {
    local rc=0
    "$@" || rc=$?
    sha256sum --quiet -c "$B/PROTECTED.sha256" || exit 91
    printf 'protected OK after %s rc=%s\n' "$1" "$rc"
    return "$rc"
}
flags=(-DM5N_LONG_SWARM -DM5N_PACKED -DM5N_TEN -DM5N_WIDE30 -I"$P" -I"$P/ops/kernels/m5n")
