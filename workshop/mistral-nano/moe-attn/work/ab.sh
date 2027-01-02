echo "== prev"; cd /srv/dev-bulk/builds/m5n/moe-attn/work/prev && python3 test_moe.py --backend gpu --hsaco /srv/dev-bulk/builds/m5n/moe-attn/work/prev/prev.hsaco --M 512,1 --hs 1376 --repeat 5 | grep -v PASS
echo "== new"; cd /srv/dev-bulk/builds/m5n/moe-attn/src/tools/m5n && python3 test_moe.py --backend gpu --hsaco /srv/dev-bulk/builds/m5n/moe-attn/work/build/vj_m5n_moe.hsaco --M 512,1 --hs 1376 --repeat 5 | grep -v PASS
rocm-smi 2>/dev/null | tail -5 || true
for f in /sys/bus/pci/devices/<pci-45>/pp_dpm_sclk /sys/bus/pci/devices/<pci-45>/pp_dpm_mclk; do grep '\*' $f; done
