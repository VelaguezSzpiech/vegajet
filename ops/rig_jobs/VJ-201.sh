#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# Metadata envelopes can now be CPU-materialized, but are NOT serveable packs.
# Integration owner must bind the stream to GPU planes and serve those exact
# placements (no fresh independent solve). pack-verify does not open a device.
set -euo pipefail
if [[ ${1:-} == --measure ]]; then
    python3 - <<'PY'
import json, os, pathlib, subprocess, time, urllib.request
pack = os.environ['VJ201_PACK']
prediction = json.loads(pathlib.Path(os.environ['VJ201_PREDICTION']).read_text())['placement']
# Operator supplies the future adapter's REAL argv; no unimplemented flag is guessed.
command = [s.replace('{pack}', pack) for s in json.loads(os.environ['VJ201_SERVE_PACK_ARGV'])]
if not any(pack in s for s in command):
    raise SystemExit('serving adapter argv must include {pack}')
files = [pathlib.Path(p) for p in json.loads(os.environ['VJ201_VRAM_USED_FILES'])]
cards = prediction['cards']
if len(files) != len(cards) or not prediction['fits']:
    raise SystemExit('rank-ordered telemetry files and fitting prediction required')
base = [int(p.read_text()) for p in files]
url = os.environ.get('VJ201_URL', 'http://127.0.0.1:8080')
with pathlib.Path(os.environ.get('VJ201_SERVER_LOG', 'vj201-server.log')).open('wb') as log:
    proc = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
    try:
        ready = False
        for _ in range(120):
            if proc.poll() is not None:
                raise SystemExit('pack serving exited before health check; inspect server log')
            try:
                with urllib.request.urlopen(url + '/health', timeout=1) as r:
                    ready = r.status == 200
                if ready:
                    break
            except OSError:
                time.sleep(1)
        if not ready:
            raise SystemExit('pack serving readiness timeout')
        request = urllib.request.Request(url + '/v1/completions',
            data=json.dumps({'model':'default','prompt':'Explain row sharding.','max_tokens':32}).encode(),
            headers={'Content-Type':'application/json'})
        with urllib.request.urlopen(request, timeout=120) as r:
            response = json.load(r)
            if not response.get('choices'):
                raise SystemExit('no generated completion')
        for rank, (f, initial, card) in enumerate(zip(files, base, cards)):
            used = int(f.read_text()) - initial
            predicted = card['total'] - card['reserve']
            error = abs(used-predicted) / max(1,predicted)
            print(json.dumps({'rank':rank,'measured_bytes':used,'predicted_bytes':predicted,'relative_error':error}))
            if used <= 0 or used > card['total'] or error > .10:
                raise SystemExit('FAIL per-card prediction/VRAM comparison')
        print('VJ-201 serving prediction within 10% on every card')
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
PY
    exit
fi
: "${VJ201_MODEL:?set source model.GGUF}"
: "${VJ201_PACK:?set output .vjpack path}"
: "${VJ201_PREDICTION:?set output prediction JSON path}"
# Pass: placement fits every mixed MI50-16/32 card; pack read-back succeeds.
tools/rig_queue.sh --cards 0,1 --label VJ-201 -- bash -c '"${VJ201_BIN:-./build/vegajet}" plan "$VJ201_MODEL" --cards mi50-16,mi50-32 --context "${VJ201_CONTEXT:-32768}" --write-pack "$VJ201_PACK" --json > "$VJ201_PREDICTION"'
# CPU-only, real model: pass iff all source extents materialize, rank/host bytes
# and checksums print, and exit is zero. No rig lock or device is needed.
"${VJ201_PACK_VERIFY_BIN:-./build/vj_pack_verify}" "$VJ201_MODEL" "$VJ201_PACK"
# BLOCKED until GPU upload/serving ABI integration. The adapter MUST consume this pack,
# matching context/batch/KV, allocate the full envelope, and log its pack identity.
# Set VJ201_SERVE_PACK_ARGV to JSON argv containing {pack}; VJ201_VRAM_USED_FILES
# to JSON paths to mem_info_vram_used in identical rank order (exclusive cards).
# Pass: real completion, positive VRAM delta <= predicted total, <=10% error per card.
tools/rig_queue.sh --cards 0,1 --label VJ-201 -- bash "$0" --measure
