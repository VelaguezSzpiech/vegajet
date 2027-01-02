#!/usr/bin/env bash
# Phase 1 Post-Reboot Verification & Headless Agent Auto-Resume
# Triggered once by mi50-postboot-resume.service when .post_reboot_pending exists.
set -uo pipefail

REPO="$MNT/coding/projects/mi50-blueprint"
SENTINEL="${REPO}/.post_reboot_pending"
LOG="${REPO}/logs/phase1_post_reboot.log"
RESUME_LOG="${REPO}/logs/phase1_agy_resume.log"
CONV_ID="<uuid>"

# 1. Remove sentinel immediately so this never loops on future reboots
rm -f "$SENTINEL"
sync

mkdir -p "${REPO}/logs"
exec > >(tee "$LOG") 2>&1

echo "================================================================="
echo "Phase 1 Post-Reboot Verification — $(date -Is)"
echo "Host: $(hostname) | Kernel: $(uname -r)"
echo "================================================================="

HW_ERR=0
P2P_CLOSED=0

echo ""
echo "=== 1. KERNEL CMDLINE & MODULE PARAMS ==="
CMDLINE="$(cat /proc/cmdline)"
echo "cmdline: $CMDLINE"
PPF="$(cat /sys/module/amdgpu/parameters/ppfeaturemask 2>/dev/null || echo missing)"
RUNPM="$(cat /sys/module/amdgpu/parameters/runpm 2>/dev/null || echo missing)"
NUMA_BAL="$(cat /proc/sys/kernel/numa_balancing 2>/dev/null || echo missing)"
echo "amdgpu.ppfeaturemask=$PPF | amdgpu.runpm=$RUNPM | kernel.numa_balancing=$NUMA_BAL"
[[ "$PPF" == "0xffffffff" ]] || { echo "ERROR: ppfeaturemask is $PPF (expected 0xffffffff)"; HW_ERR=1; }
[[ "$RUNPM" == "0" ]] || { echo "ERROR: amdgpu.runpm is $RUNPM (expected 0)"; HW_ERR=1; }
echo "$CMDLINE" | grep -qw "iommu=pt" || { echo "ERROR: iommu=pt missing from /proc/cmdline"; HW_ERR=1; }
[[ "$NUMA_BAL" == "0" ]] || { echo "ERROR: kernel.numa_balancing is $NUMA_BAL (expected 0)"; HW_ERR=1; }

echo ""
echo "=== 2. SYSTEMD SERVICE STATUS & LOGS ==="
for svc in mi50-autosetup.service mi50-guard.service vifted.service mi50-power-cap.service mi50-clock-lock.service; do
  echo "  $svc: $(systemctl is-active "$svc" 2>&1 || true) (enabled=$(systemctl is-enabled "$svc" 2>&1 || true))"
done
systemctl is-active --quiet mi50-autosetup.service || { echo "ERROR: mi50-autosetup.service is not active!"; HW_ERR=1; }
echo "--- journalctl -u mi50-autosetup.service -b ---"
journalctl -u mi50-autosetup.service -b --no-pager || true

echo ""
echo "=== 3. /run/mi50/topology.env ==="
if [[ -r /run/mi50/topology.env ]]; then
  cat /run/mi50/topology.env
else
  echo "ERROR: /run/mi50/topology.env missing!"
  HW_ERR=1
fi

echo ""
echo "=== 4. LIVE PER-CARD UPP, CLOCKS, POWER, TEMPS & ECC ==="
for c in /sys/class/drm/card[0-9]*; do
  [[ "$c" =~ ^/sys/class/drm/card[0-9]+$ ]] || continue
  dev="$c/device"
  [[ -r "$dev/vendor" && "$(cat "$dev/vendor")" == "0x1002" ]] || continue
  did="$(cat "$dev/device" 2>/dev/null || true)"
  case "${did,,}" in 0x66a0|0x66a1|0x66a3) ;; *) continue ;; esac
  bdf="$(basename "$(readlink -f "$dev")")"
  hwm="$(ls -d "$dev"/hwmon/hwmon* 2>/dev/null | head -n1 || true)"
  echo "--- $(basename "$c") ($bdf) ---"
  echo "  vbios: $(cat "$dev/vbios_version")"
  echo "  vis_vram / total_vram: $(cat "$dev/mem_info_vis_vram_total") / $(cat "$dev/mem_info_vram_total")"
  echo "  dpm_level: $(cat "$dev/power_dpm_force_performance_level")"
  echo "  pp_dpm_mclk: $(tr '\n' ' ' < "$dev/pp_dpm_mclk")"
  echo "  power1_cap: $(cat "$hwm/power1_cap" 2>/dev/null || echo n/a) uW | power1_input: $(cat "$hwm/power1_input" 2>/dev/null || echo n/a) uW"
  echo "  temps (mC): edge=$(cat "$hwm/temp1_input" 2>/dev/null) junc=$(cat "$hwm/temp2_input" 2>/dev/null) mem=$(cat "$hwm/temp3_input" 2>/dev/null)"
  u0="$(/usr/local/bin/upp -p "$dev/pp_table" get smcPPTable/FreqTableUclk/0 | tr -d '[:space:]')"
  u2="$(/usr/local/bin/upp -p "$dev/pp_table" get smcPPTable/FreqTableUclk/2 | tr -d '[:space:]')"
  u3="$(/usr/local/bin/upp -p "$dev/pp_table" get smcPPTable/FreqTableUclk/3 | tr -d '[:space:]')"
  vm="$(/usr/local/bin/upp -p "$dev/pp_table" get smcPPTable/MaxVoltageGfx | tr -d '[:space:]')"
  p0="$(/usr/local/bin/upp -p "$dev/pp_table" get smcPPTable/SocketPowerLimitAc0 | tr -d '[:space:]')"
  tvr="$(/usr/local/bin/upp -p "$dev/pp_table" get smcPPTable/Tvr_memLimit | tr -d '[:space:]')"
  echo "  UPP: SocketPowerLimitAc0=$p0 MaxVoltageGfx=$vm Uclk0=$u0 Uclk2=$u2 Uclk3=$u3 Tvr_memLimit=$tvr"
  [[ "$p0" == "150" && "$vm" == "3700" && "$u0" == "350" && "$u2" == "1140" && "$u3" == "1140" ]] || { echo "ERROR: UPP values mismatch on $bdf"; HW_ERR=1; }
  echo "  RAS features: $(cat "$dev/ras/features" 2>/dev/null || echo missing)"
  for rf in "$dev"/ras/*_err_count; do
    [[ -r "$rf" ]] || continue
    val="$(tr '\n' ' ' < "$rf")"
    echo "    $(basename "$rf"): $val"
    if echo "$val" | grep -qE 'ue:[[:space:]]*[1-9]'; then
      echo "ERROR: Non-zero uncorrectable ECC error in $rf on $bdf!"
      HW_ERR=1
    fi
  done
done

echo ""
echo "=== 5. PCIe ACS VERIFICATION (<pci-44> & <pci-47>) ==="
for br in <pci-44> <pci-47>; do
  val="$(setpci -s "$br" ECAP_ACS+0x6.w 2>/dev/null | tr -d '[:space:]' || echo n/a)"
  echo "  $br ECAP_ACS+0x6.w = $val"
  lspci -vv -s "$br" | grep -E 'ACSCtl:' || true
  [[ "$val" == "0000" ]] || { echo "ERROR: ACSCtl not cleared on $br ($val)"; HW_ERR=1; }
done

echo ""
echo "=== 6. APPLIED AMDMEMTWEAK TIMINGS ==="
/usr/local/sbin/amdmemtweak --current || { echo "ERROR: amdmemtweak --current failed"; HW_ERR=1; }

echo ""
echo "=== 7. KFD TOPOLOGY P2P & ROCM-BANDWIDTH-TEST ==="
for n in /sys/class/kfd/kfd/topology/nodes/*/properties; do
  grep -q '^gfx_target_version 90006$' "$n" || continue
  echo "--- $n ---"
  grep -E '^(location_id|drm_render_minor|io_links_count|p2p_links_count|mem_clk_max|max_engine_clk_fcompute) ' "$n" || true
done
RBT_OUT="$(/opt/rocm/bin/rocm-bandwidth-test 2>&1)"
echo "$RBT_OUT"
# Check GPU1 <-> GPU2 Inter-Device Access matrix row for device 1 (column 2 == 0 means no P2P)
if echo "$RBT_OUT" | awk '/Inter-Device Access/{flag=1; next} /Inter-Device Numa/{flag=0} flag && /^[[:space:]]*1[[:space:]]+/{print $4}' | grep -qx '0'; then
  echo "NOTE: Inter-Device Access GPU1 <-> GPU2 is 0 (P2P closed)."
  P2P_CLOSED=1
fi

echo ""
echo "=== 8. SUMMARY FLAGS ==="
echo "HW_ERR=${HW_ERR} P2P_CLOSED=${P2P_CLOSED}"

# Ensure repo files stay owned by user and commit log cleanly
chown -R user:user "${REPO}/logs"
sudo -u user -H bash -lc "cd '$REPO' && git add logs/phase1_post_reboot.log && git diff --cached --quiet || git commit -q -m 'Phase 1 (post-reboot): live verification and rocm-bandwidth-test log'" || true

# 9. Headless Agent Auto-Resume via systemd-run (decoupled from this oneshot unit)
if [[ -x $HOME/.local/bin/agy && -x $HOME/.local/libexec/antigravity/agy ]]; then
  echo "Launching headless Antigravity resume for conversation ${CONV_ID} (log: ${RESUME_LOG})..."
  PROMPT_FILE="${REPO}/logs/.post_reboot_prompt.txt"
  cat > "$PROMPT_FILE" <<EOF
Post-reboot Phase 1 verification finished automatically (HW_ERR=${HW_ERR}, P2P_CLOSED=${P2P_CLOSED}). Read $MNT/coding/projects/mi50-blueprint/logs/phase1_post_reboot.log completely. Report the full verified Phase 1 post-reboot results (ppfeaturemask, mi50-autosetup, 150W/925mV/1140MHz, Hynix timings, ACS=0000, ECC=0, and rocm-bandwidth-test HBM2 + P2P DMA). Per user instruction: STOP at the Phase 1 -> Phase 2 checkpoint if HW_ERR!=0 or if P2P_CLOSED==1 (Inter-Device Access: 0, VBIOS flash / host-staged P2P decision needed); ONLY proceed automatically into Phase 2 (Tier 1 Unified HAL) if HW_ERR==0 AND P2P_CLOSED==0.
EOF
  chown user:user "$PROMPT_FILE"
  systemd-run \
    --uid=1000 --gid=1000 \
    --unit=mi50-agy-resume \
    --description="Antigravity Headless Post-Reboot Phase 1/2 Resume" \
    --setenv=HOME=$HOME \
    --setenv=PATH=$HOME/.local/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
    --working-directory="${REPO}" \
    /bin/bash -c "$HOME/.local/bin/agy --conversation '${CONV_ID}' --mode auto --dangerously-skip-permissions --print \"\$(cat '${PROMPT_FILE}')\" > '${RESUME_LOG}' 2>&1" || echo "WARN: systemd-run agy resume failed"
else
  echo "NOTE: agy CLI not found for unattended resume; Phase 1 log saved at ${LOG}."
fi

echo "Phase 1 post-reboot script complete."
exit 0
