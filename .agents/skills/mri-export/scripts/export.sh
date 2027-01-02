#!/bin/bash
# export.sh [CONFIG] [OUTDIR]   Page, tables, picture of the page and zip from one MRI trace. CONFIG: config.json (paths in it are relative to its folder). OUTDIR: folder for the zip and picture.
set -e; S=$(dirname "$(readlink -f "$0")"); c=$(readlink -f "${1:-config.json}"); cd "$(dirname "$c")"; out=${2:-$PWD}; mkdir -p "$out"; out=$(readlink -f "$out")
python3 -B "$S/mri_export.py" "$c"
log=$(python3 -c 'import json,sys;x=json.load(open(sys.argv[1]));print(x["cards_dir"].rstrip("/")+"/"+x["trace"])' "$c")
python3 - "$out/mri-data.zip" "$log" "$c" <<'P'
import sys,zipfile,os
with zipfile.ZipFile(sys.argv[1],'w',zipfile.ZIP_DEFLATED) as z:
    for f in ('mri_layers.csv','mri_parts.csv','mri_experts.csv','mri_4_tokens.csv','runs.csv','simulator_what_if.csv'): z.write(f)
    z.write(sys.argv[2],os.path.basename(sys.argv[2])); z.write(sys.argv[3],'config.json')
P
b=$(command -v chromium google-chrome || ls /opt/helium/chrome 2>/dev/null | head -1) || true; b=$(echo "$b" | head -1); d=$(mktemp -d); rm -f "$out/mri-page.png"
[ -n "$b" ] && { timeout 60 "$b" --headless --disable-gpu --user-data-dir="$d" --window-size=1100,6400 --screenshot="$out/mri-page.png" "file://$PWD/mri.html" > /dev/null 2>&1 || true; }; rm -rf "$d"
[ -s "$out/mri-page.png" ] || echo 'WARNING: page not rendered, open mri.html and look at it before sending'
ls -la "$PWD/mri.html" "$out/mri-data.zip" "$out/mri-page.png" 2>/dev/null
