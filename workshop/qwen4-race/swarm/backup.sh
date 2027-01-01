#!/bin/bash
# backup.sh: everything of the Qwen4 swarm work that cannot be downloaded again, into one checked archive on the other drive. Run again at any time.
set -eo pipefail; P=/srv/dev/projects/qwen4-race; T=$(date +%Y%m%d-%H%M); A=$HOME/Archive/qwen4-swarm; B=$(mktemp -d /srv/ai/work/qwen4-bk.XXXX); trap 'rm -rf "$B"' EXIT; umask 077; mkdir -p $A
G=$P/swarm-attn
git -C $G bundle create -q $B/qwen4-source.bundle $(git -C $G for-each-ref --format='%(refname)' refs/heads/qwen4)
git -C $G bundle verify -q $B/qwen4-source.bundle
for l in attn draft mix moe xchg; do git -C $P/lanes/$l/src status --short; git -C $P/lanes/$l/src diff HEAD; done > $B/lanes-uncommitted.diff
cp -aL /srv/dev-bulk/builds/qwen4-swarm/attn/k7 $B/kernels-k7; cp -a /srv/dev-bulk/builds/qwen4-swarm/attn/vj_q4_swarm5[2-5] $B/
mkdir $B/kernels-k10; cp -aL /srv/dev-bulk/builds/qwen4-swarm/attn/k10/*.co $B/kernels-k10/; cp -a /srv/dev-bulk/builds/qwen4-swarm/attn/vj_q4_{swarm,gate}_final /srv/dev-bulk/builds/qwen4-swarm/attn/gate3.ref $B/
cp -a /srv/dev/opt/vegajet-qwen4 $B/live-install; cp -a ~/.local/bin/vegajet-qwen4 $B/live-install/start-command
for m in /srv/ai/models/qwen/*/SHA256SUMS; do echo "# $m"; cat $m; done > $B/model-checksums.txt
tar -I 'zstd -10 -T4' -cf $A/qwen4-swarm-$T.tar.zst.part --exclude='lanes/*/src' --exclude='*/tmp/*' --exclude='__pycache__' -C $P swarm lanes -C $B $(ls $B)
mv $A/qwen4-swarm-$T.tar.zst.part $A/qwen4-swarm-$T.tar.zst; cd $A; sha256sum qwen4-swarm-$T.tar.zst >> SHA256SUMS
tar -I zstd -tf qwen4-swarm-$T.tar.zst | awk -F/ '{n[$1]++} END{for(k in n) print n[k], k}'; sha256sum -c --quiet SHA256SUMS && ls -la $A/qwen4-swarm-$T.tar.zst
