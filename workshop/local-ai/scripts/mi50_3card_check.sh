#!/bin/bash
# Read-only 3x MI50 post-boot parity check (2026-11-26). Writes nothing to hardware.
uptime
echo "autosetup: $(systemctl show mi50-autosetup -p ActiveState -p ExecMainStatus --value | tr '\n' ' ')"
journalctl -u mi50-autosetup -b --no-pager | grep -E 'parity|apply|readback|straps|FATAL|ERROR|WARN|complete|ACS|pp_table' | cut -c40-260 | tail -20
test -e ~/local-ai/run/TRIPPED && echo "TRIPPED PRESENT" || echo "TRIPPED absent"
echo "--- kernel faults: $(journalctl -k -b --no-pager | grep -Eci 'PERMISSION|ATHUB|uncorrect|BACO|ring .*timeout|amdgpu.*(error|fail)')"
journalctl -k -b --no-pager | grep -Ei 'PERMISSION|ATHUB|uncorrect|BACO|timeout|amdgpu.*(error|fail)' | tail -5
U=/usr/local/bin/upp
for b in 0c 45 48; do
  p=/sys/bus/pci/devices/0000:$b:00.0; h=$(ls -d $p/hwmon/hwmon*)
  echo "### $b vbios=$(cat $p/vbios_version) uid=$(cat $p/unique_id) vis=$(( $(cat $p/mem_info_vis_vram_total)>>30 ))/$(( $(cat $p/mem_info_vram_total)>>30 ))GiB BAR0=$(head -1 $p/resource | awk '{print $1}') cap=$(cat $h/power1_cap) vmax=$(sudo $U -p $p/pp_table get smcPPTable/MaxVoltageGfx | tr -d ' \n') perf=$(cat $p/power_dpm_force_performance_level) TMem=$(( $(cat $h/temp3_input)/1000 ))"
  echo "  mclk: $(tr '\n' ' ' < $p/pp_dpm_mclk)"
  echo -n "  ras:"; for f in $p/ras/*_err_count; do printf ' %s[%s]' "$(basename $f _err_count)" "$(tr '\n' ' ' < $f | sed 's/ *$//')"; done; echo
done
echo "--- P2P"
for n in /sys/class/kfd/kfd/topology/nodes/[1-9]; do
  echo "node$(basename $n) loc=$(awk '/location_id/{printf "%x",$2}' $n/properties)"
  for l in $n/p2p_links/*; do [ -e $l/properties ] && echo "  $(awk '/node_from|node_to|max_bandwidth|flags/{printf "%s=%s ",$1,$2}' $l/properties)"; done
done
grep -cE '^MI50_VBIOS_PARITY="OK"' /run/mi50/topology.env | sed 's/^/topology parity OK lines: /'
echo "--- services: $(systemctl is-active mi50-guard vifted mi50-vrmem1-watch | tr '\n' ' ')"
journalctl -u mi50-guard -b --no-pager | grep 'guard: MI50' | tail -3
tail -1 ~/local-ai/run/log.csv
journalctl -u mi50-vrmem1-watch -b --no-pager | tail -3
cat ~/local-ai/run/vrmem1.devices 2>&1
python3 -c "
import struct
for b in ['0c','45','48']:
    m=open(f'/sys/bus/pci/devices/0000:{b}:00.0/gpu_metrics','rb').read(); print(b,'edge/junc/HBM/VRGFX/VRSOC/VRMEM',struct.unpack_from('<6H',m,16))"
gpuq status | head -4
sudo /usr/local/sbin/amdmemtweak --current 2>&1 | grep -E 'GPU|REF|RFC' | head -12
