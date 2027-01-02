#!/usr/bin/env python3
"""Add MI50_VMAX_BDF_OVERRIDES (BDF=MaxVoltageGfx pairs) to mi50-autosetup.sh; floor 3840 (960 mV). Run with sudo."""
import shutil, time
p = '/usr/local/sbin/mi50-autosetup.sh'
shutil.copy2(p, f'{p}.bak-vmaxbdf-{time.strftime("%Y%m%d-%H%M%S")}')
s = open(p).read()
if 'VMAX_BDF_OVERRIDES' in s:
    raise SystemExit('already patched')
a = 'target_uclk_for_bdf() {\n'
b = '''# Per-BDF MaxVoltageGfx overrides (comma-separated BDF=value; 2026-11-26). Values below 3840 (960 mV) are refused.
VMAX_BDF_OVERRIDES="${MI50_VMAX_BDF_OVERRIDES:-}"
declare -A BDF_VMAX_OVERRIDES=()
if [[ -n "$VMAX_BDF_OVERRIDES" ]]; then
  IFS=',' read -ra _vovr_items <<< "$VMAX_BDF_OVERRIDES"
  for _item in "${_vovr_items[@]}"; do
    [[ "$_item" == *=* ]] || continue
    _vv="${_item#*=}"
    [[ "$_vv" =~ ^[0-9]+$ && "$_vv" -ge 3840 && "$_vv" -le 4500 ]] || { echo "[mi50-autosetup] FATAL: bad MaxVoltageGfx override ${_item}" >&2; exit 1; }
    BDF_VMAX_OVERRIDES["${_item%%=*}"]="$_vv"
  done
fi
vmax_for_bdf() {
  local bdf_lc="${1,,}"
  echo "${BDF_VMAX_OVERRIDES[$bdf_lc]:-$MAX_VOLTAGE_GFX}"
}

''' + a
assert s.count(a) == 1; s = s.replace(a, b)
a = '  card_uclk="$(target_uclk_for_bdf "$bdf")"\n'
assert s.count(a) == 1; s = s.replace(a, a + '  card_vmax="$(vmax_for_bdf "$bdf")"\n')
# per-card uses of MAX_VOLTAGE_GFX after card_uclk is set
head, tail = s.split(a + '  card_vmax="$(vmax_for_bdf "$bdf")"\n', 1)
n = tail.count('${MAX_VOLTAGE_GFX}') + tail.count('"$MAX_VOLTAGE_GFX"')
tail = tail.replace('${MAX_VOLTAGE_GFX}', '${card_vmax}').replace('"$MAX_VOLTAGE_GFX"', '"$card_vmax"')
s = head + a + '  card_vmax="$(vmax_for_bdf "$bdf")"\n' + tail
open(p, 'w').write(s)
print('patched; per-card replacements:', n)
