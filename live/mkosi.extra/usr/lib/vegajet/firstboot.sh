#!/bin/bash
# SPDX-License-Identifier: AGPL-3.0-only
#
# VegaJet first boot (VJ-308 / C308-3). Runs once per VEGAJET-DATA partition and
# turns a bare image into a node:
#
#   1. `vegajet doctor --json`   read-only inventory (never opens /dev/kfd)
#   2. `vegajet setup`           DRY RUN first: prints the plan, writes nothing
#   3. `vegajet setup --yes`     applies vegajet.toml for this card set
#   4. API key + EnvironmentFile, then the console block (URL, key, next steps)
#   5. `vegajet doctor --report` anonymised inventory, for support and the rig job
#
# Idempotent: /var/lib/vegajet/firstboot.done short-circuits every later boot, so
# the same stick can be re-plugged without regenerating the API key or the config.

set -euo pipefail

STATE=/var/lib/vegajet
WIZARD=/usr/lib/vegajet/vegajet_setup.py
CATALOG=/usr/lib/vegajet/catalog.json
PORT=8080

# VEGAJET-DATA is mounted nofail: when it did not come up, /var/lib/vegajet sits
# on the read-only verity root and nothing can be written there. Fall back to
# tmpfs so the wizard and the console block still run; nothing persists, which is
# exactly the wiped/reprovisioned-stick case the fstab entry exists for.
install -d -m 0755 "$STATE" "$STATE/models" 2>/dev/null || true
if ! touch "$STATE/.writable" 2>/dev/null; then
    STATE=/run/vegajet
    mkdir -p "$STATE/models"
    echo "vegajet-firstboot: data partition not mounted; using $STATE (nothing persists)" >&2
else
    rm -f "$STATE/.writable"
fi

CFG="$STATE/vegajet.toml"
ENVFILE="$STATE/vegajet.env"
DOCTOR_JSON="$STATE/doctor.json"
DONE="$STATE/firstboot.done"

if [ -e "$DONE" ]; then
    echo "vegajet-firstboot: already provisioned ($DONE); nothing to do"
    exit 0
fi

# ---- 1. inventory -------------------------------------------------------------------------------
# A board without a card (qemu smoke, or a dead GPU) must still finish first boot:
# a failed doctor is recorded, not fatal, and a documented default card set is used.
mkdir -p /run/vegajet
if vegajet doctor --json >"$DOCTOR_JSON" 2>"$STATE/doctor.err"; then
    echo "vegajet-firstboot: doctor inventory written to $DOCTOR_JSON"
else
    echo "vegajet-firstboot: doctor --json failed (rc=$?); see $STATE/doctor.err" >&2
    printf '{}' >"$DOCTOR_JSON"
fi

# ---- 2/3. wizard: dry run, then apply -----------------------------------------------------------
# `vegajet setup` is still the VJ-218 python tool, not a CLI subcommand, so the
# hook calls the shipped script. Drop the python3 prefix when the CLI grows it.
wizard_args=(--config "$CFG" --host 127.0.0.1 --port "$PORT" --catalog "$CATALOG")
if python3 -c 'import json,sys; sys.exit(0 if json.load(open(sys.argv[1])).get("gpus") else 1)' \
        "$DOCTOR_JSON"; then
    wizard_args+=(--doctor-json "$DOCTOR_JSON")
else
    # No card visible: provision for the reference card so the UI and doctor have
    # a plan to show; the owner re-runs setup after fixing the card.
    wizard_args+=(--cards "${VEGAJET_CARDS:-mi50-32:1}")
fi

echo "vegajet-firstboot: wizard dry run (writes nothing)"
python3 "$WIZARD" "${wizard_args[@]}" || {
    rc=$?
    echo "vegajet-firstboot: dry run failed (rc=$rc); leaving $CFG absent" >&2
    exit "$rc"
}

echo "vegajet-firstboot: wizard apply"
python3 "$WIZARD" "${wizard_args[@]}" --yes

# ---- 4. API key + console block -----------------------------------------------------------------
# 32 random bytes, base64url, no padding: generated here and only here. The unit
# reads VEGAJET_API_KEY from the EnvironmentFile, so the key never enters
# vegajet.toml or the read-only root.
if [ ! -s "$ENVFILE" ]; then
    api_key=$(python3 -c 'import base64,secrets; print(base64.urlsafe_b64encode(secrets.token_bytes(32)).rstrip(b"=").decode())')
    umask 077
    printf '%s=%s\n' VEGAJET_API_KEY "$api_key" >"$ENVFILE"
    chown root:vegajet "$ENVFILE"
    chmod 0640 "$ENVFILE"
else
    # Re-provisioning with a kept EnvironmentFile must print the same key it serves.
    api_key=$(sed -n 's/^VEGAJET_API_KEY=//p' "$ENVFILE" | head -n1)
fi

host=$(hostnamectl --static 2>/dev/null || cat /etc/hostname)
{
    echo
    echo "=================================================================="
    echo " VegaJet node is configured"
    echo "=================================================================="
    echo " UI (this box) : http://127.0.0.1:$PORT/"
    echo " UI (LAN/mDNS) : http://${host}.local:$PORT/   (after enabling LAN)"
    echo " API key       : $api_key"
    echo " models        : $STATE/models   (drop a model.GGUF here)"
    echo
    echo " Next:"
    echo "   1. copy a model into $STATE/models"
    echo "   2. systemctl restart vegajet-serve"
    echo "   3. from another machine: ssh -L $PORT:127.0.0.1:$PORT <user>@${host}.local"
    echo "=================================================================="
} | tee /dev/console 2>/dev/null || true

# ---- 5. anonymised report ------------------------------------------------------------------------
if ! vegajet doctor --report >"$STATE/doctor-report.txt" 2>&1; then
    echo "vegajet-firstboot: doctor --report failed; see $STATE/doctor-report.txt" >&2
fi

date -u +%Y-%m-%dT%H:%M:%SZ >"$DONE"
echo "vegajet-firstboot: done"
