set -e
O=/srv/dev-bulk/builds/qwen4-swarm/lanes/moe
for m in 9 16 17 30 32; do for fmt in 4 5; do
 nice -n19 $O/check $m 13 $((fmt==4?192:160)) $fmt
done; done
echo 'PASS 10 cases'
