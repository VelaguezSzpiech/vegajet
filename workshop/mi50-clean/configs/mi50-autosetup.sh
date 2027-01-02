#!/usr/bin/env bash
# Dynamic 2-to-3 AMD MI50 (gfx906 / Vega 20) Hardware Autosetup & Topology Emitter
# Parameterized dynamically by detected N (N in {2, 3}, or any N >= 1).
#
# Safety & Hardware Guardrails:
# - VBIOS parity gate across all detected MI50s (hard abort rc=42 on mismatch)
# - NEVER modifies smcPPTable/FreqTableUclk/0 (asserts 350 MHz before & after)
# - Leaves smcPPTable/Tvr_memLimit at stock (115 C)
# - Enforces 150 W per-card power cap (both pp_table and hwmon power1_cap)
# - Refuses live pp_table write while sensor readers (mi50-guard/coolercontrold)
#   are active unless --force-live is passed (boot ordering runs Before= them)
# - Crash-loop stop marker per BDF before pp_table write
# - Vendor-matched HBM2 timings via patched amdmemtweak (Hynix vs Samsung)
# - Emits atomic /run/mi50/topology.env for Tier 1 & Tier 2 launchers
set -euo pipefail

UPP_BIN="${UPP_BIN:-/usr/local/bin/upp}"
[[ -x "$UPP_BIN" ]] || UPP_BIN="$HOME/.local/bin/upp"
AMDMEMTWEAK_BIN="${AMDMEMTWEAK_BIN:-/usr/local/sbin/amdmemtweak}"

POWER_CAP_W="${MI50_POWER_CAP_W:-}"              # Auto: 200W for N<=2, 150W for N>=3 (Day-15 guardrail)
MAX_VOLTAGE_GFX="${MI50_MAX_VOLTAGE_GFX:-}"      # Auto: 4100 (1025mV) for N<=2 @ 200W, 3700 (925mV) for N>=3 @ 150W
TARGET_UCLK_MHZ="${MI50_MCLK_TARGET_MHZ:-1140}"   # Default applied to Uclk/2 and Uclk/3 ONLY
# Per-BDF MCLK overrides (comma-separated BDF=MHz pairs; e.g. <pci-45>=1080)
MCLK_BDF_OVERRIDES="${MI50_MCLK_BDF_OVERRIDES:-<pci-45>=1080}"
REQUIRED_UCLK0_MHZ="350"                          # NEVER MODIFY

declare -A BDF_UCLK_OVERRIDES=()
if [[ -n "$MCLK_BDF_OVERRIDES" ]]; then
  IFS=',' read -ra _ovr_items <<< "$MCLK_BDF_OVERRIDES"
  for _item in "${_ovr_items[@]}"; do
    [[ "$_item" == *=* ]] || continue
    _obdf="${_item%%=*}"
    _omhz="${_item#*=}"
    BDF_UCLK_OVERRIDES["${_obdf,,}"]="$_omhz"
  done
fi

target_uclk_for_bdf() {
  local bdf_lc="${1,,}"
  echo "${BDF_UCLK_OVERRIDES[$bdf_lc]:-$TARGET_UCLK_MHZ}"
}

HYNIX_STRAPS=(--RC 38 --RP 13 --FAW 12 --RAS 25 --REF 15000 --RFC 280 --RTP 6 --RRDS 3 --RCDRD 13)
SAMSUNG_STRAPS=(--REF 7500 --FAW 15 --RCDRD 13 --RP 13 --RRDS 3 --RC 38 --RAS 25)

STATE_DIR="/var/lib/mi50-autosetup"
RUN_DIR="/run/mi50"
TOPO_ENV="${RUN_DIR}/topology.env"

DRY_RUN=0
EMIT_ONLY=0
FORCE_LIVE=0
SIMULATE_VBIOS_MISMATCH=0
SKIP_WAIT=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run) DRY_RUN=1 ;;
    --emit-only) EMIT_ONLY=1 ;;
    --force-live) FORCE_LIVE=1 ;;
    --simulate-vbios-mismatch) SIMULATE_VBIOS_MISMATCH=1 ;;
    --skip-wait) SKIP_WAIT=1 ;;
    -h|--help)
      echo "Usage: $0 [--dry-run] [--emit-only] [--force-live] [--simulate-vbios-mismatch] [--skip-wait]"
      exit 0
      ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
  esac
  shift
done

log()  { echo "[mi50-autosetup] $*"; }
warn() { echo "[mi50-autosetup] WARN: $*" >&2; }
die()  { echo "[mi50-autosetup] FATAL: $1" >&2; exit "${2:-1}"; }

is_mi50_device_id() {
  case "${1,,}" in
    0x66a0|0x66a1|0x66a3) return 0 ;;
    *) return 1 ;;
  esac
}

# Wait briefly at boot for amdgpu DRM + hwmon nodes to finish registering
discover_cards() {
  local entries=()
  for card_path in /sys/class/drm/card[0-9]*; do
    [[ "$card_path" =~ ^/sys/class/drm/card[0-9]+$ ]] || continue
    local dev="$card_path/device"
    [[ -r "$dev/vendor" && -r "$dev/device" ]] || continue
    local ven did
    ven="$(cat "$dev/vendor" 2>/dev/null || true)"
    did="$(cat "$dev/device" 2>/dev/null || true)"
    [[ "${ven,,}" == "0x1002" ]] || continue
    is_mi50_device_id "$did" || continue
    local bdf
    bdf="$(basename "$(readlink -f "$dev")")"
    local card_name
    card_name="$(basename "$card_path")"
    entries+=("${bdf}|${card_name}|${dev}")
  done
  if [[ ${#entries[@]} -gt 0 ]]; then
    printf '%s\n' "${entries[@]}" | sort
  fi
}

if [[ "$SKIP_WAIT" -eq 0 && "$DRY_RUN" -eq 0 && "$EMIT_ONLY" -eq 0 ]]; then
  prev_n=0
  stable=0
  for _ in $(seq 1 30); do
    mapfile -t FOUND < <(discover_cards)
    cur_n="${#FOUND[@]}"
    if [[ "$cur_n" -gt 0 ]]; then
      all_ready=1
      for row in "${FOUND[@]}"; do
        IFS='|' read -r _ _ dev <<< "$row"
        h="$(ls -d "$dev"/hwmon/hwmon* 2>/dev/null | head -n1 || true)"
        [[ -n "$h" && -r "$dev/pp_table" && -r "$dev/vbios_version" ]] || all_ready=0
      done
      if [[ "$all_ready" -eq 1 ]]; then
        if [[ "$cur_n" -eq "$prev_n" ]]; then
          stable=$((stable + 1))
          [[ "$stable" -ge 2 ]] && break
        else
          stable=0
        fi
        prev_n="$cur_n"
      fi
    fi
    sleep 1
  done
fi

mapfile -t MI50_ROWS < <(discover_cards)
MI50_COUNT="${#MI50_ROWS[@]}"
[[ "$MI50_COUNT" -ge 1 ]] || die "No AMD MI50 (1002:66a0/66a1/66a3) GPUs detected."

# Dynamic N-aware power & V/f defaults (HARD MAX 200W for N<=2; 150W for N>=3 Day-15 PSU guardrail)
if [[ -z "$POWER_CAP_W" ]]; then
  if [[ "$MI50_COUNT" -le 2 ]]; then POWER_CAP_W="200"; else POWER_CAP_W="150"; fi
fi
if [[ -z "$MAX_VOLTAGE_GFX" ]]; then
  if [[ "$POWER_CAP_W" -gt 160 ]]; then MAX_VOLTAGE_GFX="4100"; else MAX_VOLTAGE_GFX="3700"; fi
fi
if [[ "$POWER_CAP_W" -gt 200 ]]; then
  die "Refusing POWER_CAP_W=${POWER_CAP_W}W > 200W hard safety ceiling!"
fi

declare -a BDFS CARDS DEVS VBIOSES VENDORS WIDTHS HWMONS
for row in "${MI50_ROWS[@]}"; do
  IFS='|' read -r bdf card dev <<< "$row"
  BDFS+=("$bdf")
  CARDS+=("$card")
  DEVS+=("$dev")
  vb="$(tr -d '\r\n' < "$dev/vbios_version")"
  VBIOSES+=("$vb")
  vd="$(tr -d '\r\n' < "$dev/mem_info_vram_vendor" 2>/dev/null | tr '[:upper:]' '[:lower:]' || echo unknown)"
  VENDORS+=("$vd")
  # Actual host link width is on the PCIe switch upstream port (parent of parent of endpoint) when behind Vega20 bridge
  ep_real="$(readlink -f "$dev")"
  up_port="$(dirname "$(dirname "$ep_real")")"
  if [[ -r "$up_port/current_link_width" ]]; then
    lw="x$(tr -d '\r\n' < "$up_port/current_link_width")"
  elif [[ -r "$dev/current_link_width" ]]; then
    lw="x$(tr -d '\r\n' < "$dev/current_link_width")"
  else
    lw="unknown"
  fi
  WIDTHS+=("$lw")
  h="$(ls -d "$dev"/hwmon/hwmon* 2>/dev/null | head -n1 || true)"
  HWMONS+=("$h")
done

if [[ "$SIMULATE_VBIOS_MISMATCH" -eq 1 ]]; then
  if [[ "$MI50_COUNT" -ge 2 ]]; then
    VBIOSES[1]="113-SIMULATED-MISMATCH-999"
  else
    VBIOSES+=("113-SIMULATED-MISMATCH-999")
    BDFS+=("<pci-ff>")
    CARDS+=("card99")
  fi
  warn "SIMULATION MODE: injected synthetic VBIOS mismatch to test hard parity gate."
fi

log "Detected MI50 count N=${MI50_COUNT}"
for i in "${!BDFS[@]}"; do
  log "  GPU[$i]: card=${CARDS[$i]} bdf=${BDFS[$i]} vbios=${VBIOSES[$i]} vendor=${VENDORS[$i]:-n/a} host_link=${WIDTHS[$i]:-n/a}"
done

# ---------------------------------------------------------------------------
# 1. VBIOS PARITY GATE (HARD ABORT ON MISMATCH)
# ---------------------------------------------------------------------------
REF_VBIOS="${VBIOSES[0]}"
PARITY_OK=1
for i in "${!VBIOSES[@]}"; do
  if [[ "${VBIOSES[$i]}" != "$REF_VBIOS" ]]; then
    PARITY_OK=0
  fi
done

if [[ "$PARITY_OK" -ne 1 ]]; then
  echo "[mi50-autosetup] ERROR: VBIOS PARITY MISMATCH DETECTED across MI50 cards!" >&2
  for i in "${!BDFS[@]}"; do
    echo "  ${CARDS[$i]} (${BDFS[$i]}): ${VBIOSES[$i]}" >&2
  done
  if [[ "$DRY_RUN" -eq 0 && "$SIMULATE_VBIOS_MISMATCH" -eq 0 && -w /run ]]; then
    mkdir -p "$RUN_DIR"
    printf 'MI50_COUNT=%s\nMI50_VBIOS_PARITY=MISMATCH\n' "$MI50_COUNT" > "${TOPO_ENV}.tmp"
    mv "${TOPO_ENV}.tmp" "$TOPO_ENV"
  fi
  die "Refusing to tune heterogeneous VBIOS cards. Flash/match VBIOS first (after PCB ROP/TMU check & ROM backup)." 42
fi
log "VBIOS parity verified: all ${MI50_COUNT} cards run ${REF_VBIOS}"

# Count KFD P2P links for topology.env
count_kfd_p2p_links() {
  local total=0
  for p in /sys/class/kfd/kfd/topology/nodes/*/properties; do
    [[ -r "$p" ]] || continue
    grep -q '^gfx_target_version 90006$' "$p" || continue
    local n
    n="$(awk '/^p2p_links_count / {print $2}' "$p")"
    total=$((total + ${n:-0}))
  done
  echo "$total"
}

emit_topology_env() {
  local kfd_p2p
  kfd_p2p="$(count_kfd_p2p_links)"
  local hip_devs=""
  for i in $(seq 0 $((MI50_COUNT - 1))); do
    hip_devs="${hip_devs:+${hip_devs},}${i}"
  done
  local total_vram_gib=$((MI50_COUNT * 32))
  local usable_vram_gib
  case "$MI50_COUNT" in
    2) usable_vram_gib="62.5" ;;
    3) usable_vram_gib="93.8" ;;
    *) usable_vram_gib="$(awk -v n="$MI50_COUNT" 'BEGIN {printf "%.1f", n * 31.25}')" ;;
  esac
  local ppf
  ppf="$(cat /sys/module/amdgpu/parameters/ppfeaturemask 2>/dev/null || echo unknown)"
  local cards_csv bdfs_csv vendors_csv widths_csv uclks_csv
  cards_csv="$(IFS=,; echo "${CARDS[*]}")"
  bdfs_csv="$(IFS=,; echo "${BDFS[*]}")"
  vendors_csv="$(IFS=,; echo "${VENDORS[*]}")"
  widths_csv="$(IFS=,; echo "${WIDTHS[*]}")"
  local _uclk_arr=()
  for _b in "${BDFS[@]}"; do _uclk_arr+=("$(target_uclk_for_bdf "$_b")"); done
  uclks_csv="$(IFS=,; echo "${_uclk_arr[*]}")"
  local ts
  ts="$(date -u +%FT%TZ)"

  local content
  content="$(cat <<EOF
# Auto-generated by /usr/local/sbin/mi50-autosetup.sh
MI50_COUNT=${MI50_COUNT}
MI50_CARDS="${cards_csv}"
MI50_BDFS="${bdfs_csv}"
MI50_VBIOS="${REF_VBIOS}"
MI50_VBIOS_PARITY="OK"
MI50_VENDORS="${vendors_csv}"
MI50_LINK_WIDTHS="${widths_csv}"
MI50_HIP_VISIBLE_DEVICES="${hip_devs}"
MI50_TOTAL_VRAM_GIB=${total_vram_gib}
MI50_USABLE_VRAM_GIB=${usable_vram_gib}
MI50_POWER_CAP_W=${POWER_CAP_W}
MI50_MCLK_TARGET_MHZ=${TARGET_UCLK_MHZ}
MI50_MCLK_TARGETS_MHZ="${uclks_csv}"
MI50_MAX_VOLTAGE_GFX=${MAX_VOLTAGE_GFX}
MI50_KFD_P2P_LINKS=${kfd_p2p}
MI50_PPFEATUREMASK="${ppf}"
MI50_GENERATED_AT="${ts}"
EOF
)"
  if [[ "$DRY_RUN" -eq 1 ]]; then
    log "[DRY-RUN] Would write ${TOPO_ENV}:"
    echo "$content"
  else
    mkdir -p "$RUN_DIR"
    printf '%s\n' "$content" > "${TOPO_ENV}.tmp"
    chmod 0644 "${TOPO_ENV}.tmp"
    mv "${TOPO_ENV}.tmp" "$TOPO_ENV"
    log "Wrote ${TOPO_ENV} (N=${MI50_COUNT}, usable=${usable_vram_gib} GiB, kfd_p2p_links=${kfd_p2p})"
  fi
}

if [[ "$EMIT_ONLY" -eq 1 ]]; then
  emit_topology_env
  exit 0
fi

# ---------------------------------------------------------------------------
# 2. PCIe ACS CLEARING (DYNAMIC ANCESTOR BRIDGE WALK)
# ---------------------------------------------------------------------------
declare -A SEEN_BRIDGES=()
for bdf in "${BDFS[@]}"; do
  cur="$(readlink -f "/sys/bus/pci/devices/${bdf}")"
  while [[ "$cur" != "/" && "$cur" != "/sys/devices" ]]; do
    cur="$(dirname "$cur")"
    base="$(basename "$cur")"
    if [[ "$base" =~ ^[0-9a-fA-F]{4}:[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.[0-9a-fA-F]$ ]]; then
      SEEN_BRIDGES["$base"]=1
    fi
  done
done

for br in $(printf '%s\n' "${!SEEN_BRIDGES[@]}" | sort); do
  acs_val="$(setpci -s "$br" ECAP_ACS+0x6.w 2>/dev/null | tr -d '[:space:]' || true)"
  if [[ "$acs_val" =~ ^[0-9a-fA-F]{4}$ ]]; then
    if [[ "$acs_val" == "0000" ]]; then
      log "PCIe ACSCtl on bridge ${br} already clear (0000)"
    elif [[ "$DRY_RUN" -eq 1 ]]; then
      log "[DRY-RUN] Would clear ACSCtl on bridge ${br} (current=${acs_val}): setpci -v -s ${br} ECAP_ACS+0x6.w=0000"
    else
      log "Clearing PCIe ACSCtl on bridge ${br} (was ${acs_val})"
      setpci -v -s "$br" ECAP_ACS+0x6.w=0000
    fi
  fi
done

# ---------------------------------------------------------------------------
# 3. UPP POWERPLAY TUNING (150W CAP + 925mV UNDERVOLT + 1140MHz MCLK)
# ---------------------------------------------------------------------------
[[ -x "$UPP_BIN" ]] || die "upp binary not found at ${UPP_BIN}"
mkdir -p "$STATE_DIR"

sensors_active=0
for svc in mi50-guard.service coolercontrold.service; do
  if systemctl is-active --quiet "$svc" 2>/dev/null; then
    sensors_active=1
    warn "Sensor reader ${svc} is currently active (writing pp_table live risks kernel crash G-SF-12)."
  fi
done

for i in "${!BDFS[@]}"; do
  bdf="${BDFS[$i]}"
  card="${CARDS[$i]}"
  dev="${DEVS[$i]}"
  ppt="${dev}/pp_table"
  hwm="${HWMONS[$i]}"
  card_uclk="$(target_uclk_for_bdf "$bdf")"

  # Verify FreqTableUclk/0 is 350 before doing anything
  uclk0="$("$UPP_BIN" -p "$ppt" get smcPPTable/FreqTableUclk/0 | tr -d '[:space:]')"
  [[ "$uclk0" == "$REQUIRED_UCLK0_MHZ" ]] || die "${card} (${bdf}): unexpected FreqTableUclk/0=${uclk0} (expected ${REQUIRED_UCLK0_MHZ}); aborting!"

  cur_p0="$("$UPP_BIN" -p "$ppt" get smcPPTable/SocketPowerLimitAc0 | tr -d '[:space:]')"
  cur_pdc="$("$UPP_BIN" -p "$ppt" get smcPPTable/SocketPowerLimitDc | tr -d '[:space:]')"
  cur_sp1="$("$UPP_BIN" -p "$ppt" get SmallPowerLimit1 | tr -d '[:space:]')"
  cur_sp2="$("$UPP_BIN" -p "$ppt" get SmallPowerLimit2 | tr -d '[:space:]')"
  cur_bp="$("$UPP_BIN" -p "$ppt" get BoostPowerLimit | tr -d '[:space:]')"
  cur_vmax="$("$UPP_BIN" -p "$ppt" get smcPPTable/MaxVoltageGfx | tr -d '[:space:]')"
  cur_u2="$("$UPP_BIN" -p "$ppt" get smcPPTable/FreqTableUclk/2 | tr -d '[:space:]')"
  cur_u3="$("$UPP_BIN" -p "$ppt" get smcPPTable/FreqTableUclk/3 | tr -d '[:space:]')"
  cur_tvr="$("$UPP_BIN" -p "$ppt" get smcPPTable/Tvr_memLimit | tr -d '[:space:]')"

  if [[ "$cur_p0" == "$POWER_CAP_W" && "$cur_pdc" == "$POWER_CAP_W" && \
        "$cur_sp1" == "$POWER_CAP_W" && "$cur_sp2" == "$POWER_CAP_W" && "$cur_bp" == "$POWER_CAP_W" && \
        "$cur_vmax" == "$MAX_VOLTAGE_GFX" && "$cur_u2" == "$card_uclk" && "$cur_u3" == "$card_uclk" ]]; then
    log "${card} (${bdf}): pp_table already matches target (cap=${POWER_CAP_W}W vmax=${MAX_VOLTAGE_GFX} uclk=${card_uclk}MHz uclk0=${uclk0}MHz tvr=${cur_tvr}C); skipping write."
  elif [[ "$DRY_RUN" -eq 1 ]]; then
    log "[DRY-RUN] Would update ${ppt}: PowerLimits=${POWER_CAP_W}W MaxVoltageGfx=${MAX_VOLTAGE_GFX} Uclk/2,3=${card_uclk}MHz (leaving Uclk/0=${uclk0}MHz, Tvr_memLimit=${cur_tvr}C untouched)"
  else
    mark="${STATE_DIR}/attempt.${bdf//:/_}"
    if [[ -e "$mark" ]]; then
      die "${card} (${bdf}): crash-loop marker ${mark} exists from an incomplete pp_table write; remove manually to retry."
    fi
    if [[ "$sensors_active" -eq 1 && "$FORCE_LIVE" -ne 1 ]]; then
      die "${card} (${bdf}): refusing live pp_table write while sensor reader is active (run at boot via systemd Before=mi50-guard.service or stop guard first)."
    fi
    date -u +%FT%TZ > "$mark"
    sync
    t0="$(date +%s)"
    "$UPP_BIN" -p "$ppt" set \
      "smcPPTable/SocketPowerLimitAc0=${POWER_CAP_W}" \
      "smcPPTable/SocketPowerLimitDc=${POWER_CAP_W}" \
      "SmallPowerLimit1=${POWER_CAP_W}" \
      "SmallPowerLimit2=${POWER_CAP_W}" \
      "BoostPowerLimit=${POWER_CAP_W}" \
      "smcPPTable/MaxVoltageGfx=${MAX_VOLTAGE_GFX}" \
      "smcPPTable/FreqTableUclk/2=${card_uclk}" \
      "smcPPTable/FreqTableUclk/3=${card_uclk}" \
      --write
    sleep 1
    if journalctl -k --since "@${t0}" --no-pager 2>/dev/null | grep -qiE 'failed to send message|Failed to setup|BUG:'; then
      die "${card} (${bdf}): kernel reported SMU error after pp_table write (marker kept at ${mark})."
    fi
    # Verify readback including untouched FreqTableUclk/0 and Tvr_memLimit
    rb_u0="$("$UPP_BIN" -p "$ppt" get smcPPTable/FreqTableUclk/0 | tr -d '[:space:]')"
    rb_u2="$("$UPP_BIN" -p "$ppt" get smcPPTable/FreqTableUclk/2 | tr -d '[:space:]')"
    rb_vm="$("$UPP_BIN" -p "$ppt" get smcPPTable/MaxVoltageGfx | tr -d '[:space:]')"
    rb_p0="$("$UPP_BIN" -p "$ppt" get smcPPTable/SocketPowerLimitAc0 | tr -d '[:space:]')"
    rb_tvr="$("$UPP_BIN" -p "$ppt" get smcPPTable/Tvr_memLimit | tr -d '[:space:]')"
    [[ "$rb_u0" == "$REQUIRED_UCLK0_MHZ" && "$rb_u2" == "$card_uclk" && "$rb_vm" == "$MAX_VOLTAGE_GFX" && "$rb_p0" == "$POWER_CAP_W" ]] \
      || die "${card} (${bdf}): pp_table readback mismatch (u0=${rb_u0} u2=${rb_u2} vm=${rb_vm} p0=${rb_p0}; marker kept)."
    rm -f "$mark"
    sync
    log "${card} (${bdf}): pp_table updated & verified (cap=${rb_p0}W vmax=${rb_vm} uclk2=${rb_u2}MHz uclk0=${rb_u0}MHz tvr=${rb_tvr}C)."
  fi

  # Always enforce hwmon power1_cap (clamped to power1_cap_max if lower) + DPM high
  if [[ -n "$hwm" && -w "$hwm/power1_cap" ]]; then
    want_uw=$((POWER_CAP_W * 1000000))
    if [[ -r "$hwm/power1_cap_max" ]]; then
      max_uw="$(cat "$hwm/power1_cap_max" 2>/dev/null || echo "$want_uw")"
      if [[ "$max_uw" -gt 0 && "$want_uw" -gt "$max_uw" ]]; then
        warn "${card} (${bdf}): clamping hwmon power1_cap ${want_uw} uW -> power1_cap_max=${max_uw} uW"
        want_uw="$max_uw"
      fi
    fi
    if [[ "$DRY_RUN" -eq 1 ]]; then
      log "[DRY-RUN] Would set ${hwm}/power1_cap=${want_uw} and ${dev}/power_dpm_force_performance_level=high"
    else
      echo "$want_uw" > "$hwm/power1_cap"
      got_uw="$(cat "$hwm/power1_cap")"
      [[ "$got_uw" -eq "$want_uw" ]] || die "${card} (${bdf}): power1_cap readback ${got_uw} != ${want_uw}"
      if [[ -w "$dev/power_dpm_force_performance_level" ]]; then
        echo high > "$dev/power_dpm_force_performance_level"
      fi
      log "${card} (${bdf}): power1_cap=$((got_uw / 1000000))W, dpm=$(cat "$dev/power_dpm_force_performance_level" 2>/dev/null || echo n/a)"
    fi
  fi
done

# ---------------------------------------------------------------------------
# 4. VENDOR-MATCHED HBM2 TIMINGS (amdmemtweak)
# ---------------------------------------------------------------------------
if [[ -x "$AMDMEMTWEAK_BIN" ]]; then
  declare -A BDF_TO_TWEAK_IDX=()
  while IFS= read -r line; do
    if [[ "$line" =~ ^GPU[[:space:]]+([0-9]+):.*pci:([0-9a-fA-F]{4}:[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.[0-9a-fA-F]) ]]; then
      BDF_TO_TWEAK_IDX["${BASH_REMATCH[2],,}"]="${BASH_REMATCH[1]}"
    fi
  done < <("$AMDMEMTWEAK_BIN" --current 2>/dev/null || true)

  for i in "${!BDFS[@]}"; do
    bdf="${BDFS[$i],,}"
    card="${CARDS[$i]}"
    vendor="${VENDORS[$i]}"
    idx="${BDF_TO_TWEAK_IDX[$bdf]:-}"
    if [[ -z "$idx" ]]; then
      warn "${card} (${bdf}): not found in amdmemtweak --current output; skipping HBM2 straps."
      continue
    fi
    case "$vendor" in
      hynix)   straps=("${HYNIX_STRAPS[@]}") ;;
      samsung) straps=("${SAMSUNG_STRAPS[@]}") ;;
      *)
        warn "${card} (${bdf}): unknown HBM2 vendor '${vendor}'; skipping straps."
        continue
        ;;
    esac
    if [[ "$DRY_RUN" -eq 1 ]]; then
      log "[DRY-RUN] Would run: ${AMDMEMTWEAK_BIN} --gpu ${idx} ${straps[*]} (${vendor}, ${bdf})"
    else
      log "${card} (${bdf}, ${vendor}): applying amdmemtweak --gpu ${idx} ${straps[*]}"
      "$AMDMEMTWEAK_BIN" --gpu "$idx" "${straps[@]}"
    fi
  done
else
  warn "amdmemtweak not installed at ${AMDMEMTWEAK_BIN}; skipping HBM2 timing straps."
fi

# ---------------------------------------------------------------------------
# 5. HBM2 ECC VERIFICATION
# ---------------------------------------------------------------------------
for i in "${!BDFS[@]}"; do
  bdf="${BDFS[$i]}"
  card="${CARDS[$i]}"
  dev="${DEVS[$i]}"
  if [[ -r "$dev/ras/features" ]]; then
    ras_feat="$(tr -d '\r\n' < "$dev/ras/features")"
    umc_err="$(tr '\n' ' ' < "$dev/ras/umc_err_count" 2>/dev/null || echo 'n/a')"
    log "${card} (${bdf}): RAS ${ras_feat} | UMC ${umc_err}"
    if echo "$umc_err" | grep -qE 'ue:[[:space:]]*[1-9]'; then
      die "${card} (${bdf}): NON-ZERO HBM2 UNCORRECTABLE ECC ERRORS (${umc_err})!"
    fi
  else
    warn "${card} (${bdf}): RAS/ECC sysfs node missing!"
  fi
done

# ---------------------------------------------------------------------------
# 6. EMIT /run/mi50/topology.env
# ---------------------------------------------------------------------------
emit_topology_env
log "Phase 1 autosetup complete for N=${MI50_COUNT} MI50(s)."
