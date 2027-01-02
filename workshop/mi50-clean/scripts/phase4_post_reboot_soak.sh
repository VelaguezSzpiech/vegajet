#!/usr/bin/env bash
# One-shot post-reboot Phase 4 verification:
# - Verifies per-BDF MCLK backoff (<pci-45> = 1080 MHz, <pci-48> = 1140 MHz)
# - Runs the 5-iteration Tier 1 deterministic SHA-256 & zero-ECC soak
# - Triggers headless Antigravity resume to close out Phase 4 (or report if CE persists)
set -uo pipefail

REPO="$MNT/coding/projects/mi50-clean"
SENTINEL="${REPO}/.post_reboot_pending"
LOG="${REPO}/logs/phase4_post_reboot_1080mhz.log"
RESUME_LOG="${REPO}/logs/phase4_agy_resume.log"
SOAK_JSON="${REPO}/benchmarks/phase4_soak_tier1.json"
CONV_ID="<uuid>"

# Immediately remove sentinel so this one-shot hook NEVER loops on future reboots
rm -f "$SENTINEL"

mkdir -p "${REPO}/logs" "${REPO}/benchmarks"
exec > >(tee "$LOG") 2>&1

echo "=== MI50 Phase 4 Post-Reboot Verification (Per-BDF 1080/1140 MHz) ==="
echo "Timestamp UTC: $(date -u +%FT%TZ)"
echo "Kernel: $(uname -r)"

echo ""
echo "=== 1. mi50-autosetup.service & /run/mi50/topology.env ==="
systemctl status mi50-autosetup.service --no-pager -l | head -n 30 || true
cat /run/mi50/topology.env || true

echo ""
echo "=== 2. Per-BDF UPP / MCLK / Power / Pre-Soak RAS Verification ==="
HW_ERR=0
for dev in /sys/class/drm/card[0-9]*/device; do
  [[ -r "$dev/vendor" && -r "$dev/device" ]] || continue
  [[ "$(cat "$dev/vendor" 2>/dev/null)" == "0x1002" ]] || continue
  did="$(cat "$dev/device" 2>/dev/null)"
  [[ "$did" == "0x66a0" || "$did" == "0x66a1" || "$did" == "0x66a3" ]] || continue
  bdf="$(basename "$(readlink -f "$dev")")"
  want_uclk="1140"
  [[ "$bdf" == "<pci-45>" ]] && want_uclk="1080"

  u0="$(/usr/local/bin/upp -p "$dev/pp_table" get smcPPTable/FreqTableUclk/0 | tr -d '[:space:]')"
  u2="$(/usr/local/bin/upp -p "$dev/pp_table" get smcPPTable/FreqTableUclk/2 | tr -d '[:space:]')"
  u3="$(/usr/local/bin/upp -p "$dev/pp_table" get smcPPTable/FreqTableUclk/3 | tr -d '[:space:]')"
  p0="$(/usr/local/bin/upp -p "$dev/pp_table" get smcPPTable/SocketPowerLimitAc0 | tr -d '[:space:]')"
  vm="$(/usr/local/bin/upp -p "$dev/pp_table" get smcPPTable/MaxVoltageGfx | tr -d '[:space:]')"
  tvr="$(/usr/local/bin/upp -p "$dev/pp_table" get smcPPTable/Tvr_memLimit | tr -d '[:space:]')"
  mclk_live="$(grep '\*' "$dev/pp_dpm_mclk" 2>/dev/null || echo n/a)"
  cap_uw="$(cat "$dev"/hwmon/hwmon*/power1_cap 2>/dev/null || echo n/a)"
  umc_pre="$(tr '\n' ' ' < "$dev/ras/umc_err_count" 2>/dev/null || echo n/a)"

  echo "--- ${bdf} (want Uclk=${want_uclk} MHz) ---"
  echo "  UPP: cap=${p0}W vmax=${vm} uclk0=${u0} uclk2=${u2} uclk3=${u3} tvr=${tvr}C"
  echo "  Live: mclk='${mclk_live}' power1_cap=${cap_uw} uW | pre-soak UMC: ${umc_pre}"
  [[ "$p0" == "150" && "$vm" == "3700" && "$u0" == "350" && "$u2" == "$want_uclk" && "$u3" == "$want_uclk" && "$tvr" == "115" ]] || HW_ERR=1
done

echo ""
echo "=== 3. Applied amdmemtweak Timings ==="
/usr/local/sbin/amdmemtweak --current | grep -E '^GPU |Memory:|Timing 1:|Timing 2:|Timing 3:|Timing 4:|Timing 12:' || true

echo ""
echo "=== 4. Phase 4 Tier 1 Deterministic SHA-256 & Zero-ECC Soak (5 iterations) ==="
SOAK_RC=0
sudo -u user -H python3 "${REPO}/scripts/soak_test.py" \
  --mode tier1 \
  --iterations 5 \
  --max-tmem 70 \
  --max-cap-w 150 \
  --llama-cli "${REPO}/engines/llama-qwen4exp-mtp/bin/llama-cli" \
  --out "${SOAK_JSON}" || SOAK_RC=$?

echo ""
echo "=== 5. Post-Soak RAS Summary ==="
for dev in /sys/class/drm/card[0-9]*/device; do
  [[ "$(cat "$dev/vendor" 2>/dev/null)" == "0x1002" ]] || continue
  bdf="$(basename "$(readlink -f "$dev")")"
  echo "--- ${bdf} ---"
  for rf in "$dev"/ras/*_err_count; do
    echo "  $(basename "$rf"): $(tr '\n' ' ' < "$rf")"
  done
  echo "  bad_pages: $(cat "$dev/ras/gpu_vram_bad_pages" 2>/dev/null || true)"
done

echo "SUMMARY: HW_ERR=${HW_ERR} SOAK_RC=${SOAK_RC}"
chown -R user:user "${REPO}/logs" "${REPO}/benchmarks"

if [[ -x $HOME/.local/bin/agy && -x $HOME/.local/libexec/antigravity/agy ]]; then
  PROMPT_FILE="${REPO}/logs/.phase4_resume_prompt.txt"
  cat > "$PROMPT_FILE" <<EOF
Post-reboot Phase 4 per-BDF MCLK backoff (<pci-45>=1080 MHz, <pci-48>=1140 MHz) verification finished automatically (HW_ERR=${HW_ERR}, SOAK_RC=${SOAK_RC}). Read $MNT/coding/projects/mi50-clean/logs/phase4_post_reboot_1080mhz.log and $MNT/coding/projects/mi50-clean/benchmarks/phase4_soak_tier1.json completely. Per user instruction: if <pci-45> hit 0 UMC CE / 0 UE across all 5 iterations (SOAK_RC=0), also run a quick Tier 2 HBM2 BW check on the new 1080/1140 MHz clock split, update DAY15_RUNBOOK.md with the verified per-BDF override, commit the final clean-slate state in $MNT/coding/projects/mi50-clean/, and close out Phase 4. If <pci-45> still logged UMC CE at 1080 MHz, STOP and report back so the user can approve testing stock 1000 MHz.
EOF
  chown user:user "$PROMPT_FILE"
  systemd-run \
    --uid=1000 --gid=1000 \
    --unit=mi50-phase4-agy-resume \
    --description="Antigravity Headless Post-Reboot Phase 4 Resume" \
    --setenv=HOME=$HOME \
    --setenv=PATH=$HOME/.local/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
    --working-directory="${REPO}" \
    /bin/bash -c "$HOME/.local/bin/agy --conversation '${CONV_ID}' --mode auto --dangerously-skip-permissions --print \"\$(cat '${PROMPT_FILE}')\" > '${RESUME_LOG}' 2>&1" || echo "WARN: systemd-run agy resume failed"
fi

exit 0
