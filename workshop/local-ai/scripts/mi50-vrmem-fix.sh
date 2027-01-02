#!/bin/bash
# mi50-vrmem-fix: at boot, move the two trips on the MI50's hidden TemperatureVrMem1 sensor
# (FINDINGS.md "Addendum 3"/"Addendum 4", GOLDEN G-MS-08/09, G-SF-12/13/14):
#   1. runtime pp_table = stock table with Tvr_memLimit 115 -> 135 (one u16 at file offset 522)
#   2. power cap back to the policy value (the table write resets it to 225 W)
#   3. pp_features 0x18c0e2cf = VR0HOT/VR1HOT off (the table write switches them back on)
# Runs before mi50-power-cap, mi50-guard and coolercontrold, so nothing reads the card's sensors
# during the write (a table write with readers running once crashed the kernel, G-SF-12).
# Everything is RAM-only on the card. Undo: systemctl disable mi50-vrmem-fix; reboot.
#
# Crash-loop stop: a marker is written before the table write and removed after it succeeded.
# If the marker is still there at the next boot, the write is skipped and the card stays stock.
# Clear it with:  sudo rm /var/lib/mi50-vrmem-fix/attempt
#
# Fan: on success fan4 gets the quiet CoolerControl profile, otherwise load-max, because a stock
# card on the quiet curve collapses (G-MS-07). Safe here because coolercontrold is not running yet.
set -uo pipefail
CAP_W=${1:-200}
SHARE=/usr/local/share/mi50
TABLE=$SHARE/pp_table-vrmem135.bin
STOCK_SHA=26ccc80209352c0d8c8d0318904f2e697a58e00454ec221325f440d12ffcc48a
TABLE_SHA=$(cat "$SHARE/pp_table-vrmem135.sha256" 2>/dev/null)
FEAT_WANT=0x18c0e2cf
STATE=/var/lib/mi50-vrmem-fix
MARK=$STATE/attempt
CC=/etc/coolercontrol/config.toml
QUIET=<uuid>
LOUD=<uuid>
log() { echo "mi50-vrmem-fix: $*"; }

fan() {  # $1 = uid wanted; only swaps between the two known MI50 profiles
  [[ -w $CC ]] || return 0
  if systemctl is-active --quiet coolercontrold; then
    log "coolercontrold is running; fan profile left alone"; return 0
  fi
  sed -i -E "s/^(fan4 = \{ profile_uid = \")($QUIET|$LOUD)(\" \})/\1$1\3/" "$CC"
  log "fan4 profile: $(grep -m1 '^fan4 = ' "$CC")"
}
fail() { log "FAILED: $*"; fan $LOUD; exit 1; }

mkdir -p "$STATE"
dev=""
for d in /sys/bus/pci/devices/*; do
  [[ $(cat "$d/vendor" 2>/dev/null) == 0x1002 && $(cat "$d/device" 2>/dev/null) == 0x66a1 ]] && dev=$d && break
done
[[ -n $dev ]] || fail "no MI50 (1002:66a1) found"
h=""
for _ in $(seq 1 60); do
  h=$(ls -d "$dev"/hwmon/hwmon* 2>/dev/null | head -1 || true)
  [[ -n $h && -w $h/power1_cap && -w $dev/pp_table && -w $dev/pp_features ]] && break
  sleep 1
done
[[ -n $h ]] || fail "amdgpu power management not ready after 60 s"
[[ -r $TABLE && $(sha256sum < "$TABLE" | cut -d' ' -f1) == "$TABLE_SHA" ]] || fail "table file missing or changed"
size=$(stat -c %s "$TABLE")
live() { head -c "$size" "$dev/pp_table" | sha256sum | cut -d' ' -f1; }

now=$(live)
if [[ $now == "$TABLE_SHA" ]]; then
  log "table already applied"
elif [[ $now != "$STOCK_SHA" ]]; then
  fail "live pp_table is neither stock nor the fix (sha $now); not touching it"
elif [[ -e $MARK ]]; then
  fail "marker $MARK present: an earlier boot did not finish the table write. Card left stock. Remove the marker to retry"
else
  for s in mi50-guard coolercontrold; do
    systemctl is-active --quiet $s && fail "$s is running (a sensor reader); refusing the table write"
  done
  date -u +%FT%TZ > "$MARK"; sync
  t0=$(date +%s)
  dd if="$TABLE" of="$dev/pp_table" bs=4096 status=none || fail "pp_table write returned an error (marker kept)"
  sleep 3
  if journalctl -k --since "@$t0" --no-pager 2>/dev/null | grep -qiE "failed to send message|Failed to setup|BUG:"; then
    fail "kernel reported an SMU error after the write (marker kept)"
  fi
  [[ $(live) == "$TABLE_SHA" ]] || fail "table readback differs (marker kept)"
  rm -f "$MARK"; sync
  log "pp_table written: Tvr_memLimit 135"
fi

echo $((CAP_W * 1000000)) > "$h/power1_cap" || fail "power cap write failed"
[[ $(cat "$h/power1_cap") -eq $((CAP_W * 1000000)) ]] || fail "power cap readback differs"
cur=$(head -1 "$dev/pp_features" | awk '{print $NF}')
case $cur in
  0x0000000018f0e2ff|0x0000000018f0e2cf|0x0000000018c0e2ff|0x0000000018c0e2cf) ;;
  *) fail "unexpected pp_features $cur; VR-hot left as it is" ;;
esac
echo $FEAT_WANT > "$dev/pp_features" || fail "pp_features write failed"
sleep 1
cur=$(head -1 "$dev/pp_features" | awk '{print $NF}')
[[ $cur == 0x00000000${FEAT_WANT#0x} ]] || fail "pp_features readback $cur"
log "cap ${CAP_W} W, pp_features $cur (VR0HOT/VR1HOT off)"
fan $QUIET
exit 0
