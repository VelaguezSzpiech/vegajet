set -e
cd /srv/dev-bulk/builds/m5n/moe-attn/src/tools/m5n
echo "== real"; python3 test_moe.py --backend gpu --hsaco /srv/dev-bulk/builds/m5n/moe-attn/work/build/vj_m5n_moe.hsaco --M 1,4,512 --hs 1376 --repeat 20
echo "== load-only"; python3 test_moe.py --backend gpu --hsaco /srv/dev-bulk/builds/m5n/moe-attn/work/build/probe_loadonly.hsaco --M 1,4,512 --hs 1376 --repeat 20 --no-check || true
