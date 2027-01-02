# Source this in all worker & coordinator shells for >95% cross-worktree ccache hit rate.
export HOME=$HOME
export PATH="/srv/dev-bulk/vj-swarm-v6/bin:$PATH"
export CCACHE_DIR=/srv/dev-bulk/cache/ccache
export CCACHE_BASEDIR=/srv
export CCACHE_NOHASHDIR=1
export CCACHE_COMPILERCHECK=content
export MAKEFLAGS=-j2
export NODE_OPTIONS="--max-old-space-size=256"
