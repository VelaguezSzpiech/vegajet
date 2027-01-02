#!/usr/bin/env bash
# New A2 (evaluator 2026-11-08): 68 K slot-steal + prompt-cache round trip under MTP n3.
# Server = post-reboot winner on port 18113 with --ctx-checkpoints 8 --cache-ram 8192 -lv 3.
# Gate: T3 prompt_n <= 2000, T3 prefill <= 15 s, T3 decode within 5 % of 29.78 t/s,
#       no "exceeds cache size limit", no "forcing full prompt".
set -u
cd $HOME/local-ai
IMAGE=sha256:518cb8e6d34c833a4fac0062b9f451254ab550ffbf8bf429109c167710bda52c
LOG=/tmp/a2-steal.log
PORT=18113

# preflight
# Resolve the MI50 by PCI device id, never by DRM index: cardN numbering on this box
# has already flipped once (guard start logged the MI50 as card1; it is now card0),
# and a stale index turns these preflights into false aborts or, worse, checks the 3070.
MI50_DEVID=0x66a1
AMDD=""
for d in /sys/class/drm/card*/device; do
  [ "$(cat "$d/device" 2>/dev/null)" = "$MI50_DEVID" ] && { AMDD="$d"; break; }
done
[ -n "$AMDD" ] || { echo "ABORT no MI50 sysfs node ($MI50_DEVID)"; exit 1; }
HWM=$(ls -d "$AMDD"/hwmon/hwmon* 2>/dev/null | head -1)
[ -n "$HWM" ] || { echo "ABORT no hwmon under $AMDD"; exit 1; }
cap=$(cat "$HWM/power1_cap" 2>/dev/null)
[ "$cap" = 200000000 ] || { echo "ABORT cap=$cap (device $AMDD)"; exit 1; }
pgrep -f 'scripts/guard.py' >/dev/null || { echo "ABORT guard down"; exit 1; }
[ -r $HOME/local-ai/run/heartbeat ] || { echo "ABORT no guard heartbeat"; exit 1; }
hb_age=$(( $(date +%s) - $(stat -c %Y $HOME/local-ai/run/heartbeat) ))
[ "$hb_age" -le 10 ] || { echo "ABORT guard heartbeat stale: ${hb_age}s"; exit 1; }
vram=$(cat "$AMDD/mem_info_vram_used" 2>/dev/null)
[ -n "$vram" ] && [ "$vram" -lt 1073741824 ] || { echo "ABORT VRAM in use: ${vram:-unreadable}"; exit 1; }
ss -ltn 2>/dev/null | grep -q ":$PORT " && { echo "ABORT port $PORT busy"; exit 1; }

# Testable without touching the GPU: bash scripts/run_a2_slotsteal.sh --preflight-only
[ "${1:-}" = "--preflight-only" ] && {
  echo "PREFLIGHT OK dev=$AMDD hwmon=$HWM cap=$cap vram=${vram}B hb=${hb_age}s"
  exit 0
}

sudo -n docker run --rm --name mi50-a2-slotsteal --network host --user 1000:1000 \
  --group-add 992 --group-add 44 --device=/dev/kfd --device=/dev/dri \
  -v $HOME/src/llama.cpp/build/bin:/bin-llama:ro -v $MNT/d/LocalAI/models:/models:ro \
  --device=/dev/nvidia0 --device=/dev/nvidiactl --device=/dev/nvidia-uvm \
  -v /usr/local/cuda:/usr/local/cuda:ro \
  -v /usr/lib/x86_64-linux-gnu/libcuda.so.615.71.09:/driver/libcuda.so.1:ro \
  -v /usr/lib/x86_64-linux-gnu/libnvidia-ptxjitcompiler.so.615.71.09:/driver/libnvidia-ptxjitcompiler.so.1:ro \
  -e LD_LIBRARY_PATH=/bin-llama:/opt/rocm-6.4.4/lib:/usr/local/cuda/targets/x86_64-linux/lib:/driver \
  --entrypoint /bin-llama/llama-server "$IMAGE" \
  -m $AI_MODELS/flash-next/Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00002.gguf -dev ROCm0,CUDA0 -ngl 99 \
  -ncmoe 6 -lm mmap -lzm on -fa on -t 16 -b 2048 -sm layer -ts 42,6 -tb 16 -c 73728 -np 1 \
  --fit off --jinja --host 127.0.0.1 --port "$PORT" --moe-cache-mib 0 -ub 1024 -ctk q8_0 -ctv q8_0 \
  --spec-type draft-mtp -md $AI_MODELS/flash-next-drafts/mtp-Qwen3.8-Flash-Next-Q4_0.gguf -ncmoed 1 \
  -devd ROCm0 --spec-draft-n-max 3 --ctx-checkpoints 8 --cache-ram 8192 -lv 3 >"$LOG" 2>&1 &

for _ in $(seq 1 240); do
  curl -sf "127.0.0.1:$PORT/health" >/dev/null 2>&1 && break
  sleep 2
done
curl -sf "127.0.0.1:$PORT/health" >/dev/null || { echo "SERVER FAILED"; tail -30 "$LOG"; exit 1; }

python3 - "$PORT" <<'PY'
import json, sys, time, urllib.request
P = sys.argv[1]
U = f'http://127.0.0.1:{P}/v1/chat/completions'
def call(b):
    t = time.time()
    r = json.load(urllib.request.urlopen(urllib.request.Request(U, json.dumps(b).encode(),
        {'Content-Type': 'application/json'}), timeout=3600))
    return r, time.time() - t
R = '$HOME/local-ai/results/'
main = json.load(open(R + 'flash-20261108-68k.request.json'))
r1, w1 = call(main)
json.dump(r1, open('/tmp/a2-t1.json', 'w'))
foreign = json.load(open(R + 'flash-20261108-8k.request.json'))
r2, w2 = call(foreign)
json.dump(r2, open('/tmp/a2-t2.json', 'w'))
main['messages'].append({'role': 'assistant', 'content': r1['choices'][0]['message']['content']})
main['messages'].append({'role': 'user', 'content': 'Restate both configuration constants and the bug in one line.'})
main['max_tokens'] = 256
r3, w3 = call(main)
json.dump(r3, open('/tmp/a2-t3.json', 'w'))
t = r3['timings']
print('T1 wall %.0f s prefill %.2f tg %.2f | T2 wall %.0f s prompt_n %s | T3 prompt_n %s cache_n %s prefill_ms %.0f tg %.2f wall %.1f' % (
    w1, r1['timings']['prompt_per_second'], r1['timings']['predicted_per_second'], w2,
    r2['timings'].get('prompt_n'), t['prompt_n'], t.get('cache_n'), t['prompt_ms'],
    t['predicted_per_second'], w3))
ok = t['prompt_n'] <= 2000 and t['prompt_ms'] <= 15000 and abs(t['predicted_per_second'] - 29.78)/29.78 <= 0.05
print('GATE', 'PASS' if ok else 'FAIL')
sys.exit(0 if ok else 1)
PY
rc=$?
grep -E "exceeds cache size limit|forcing full prompt|restored context checkpoint|prompt cache|created context checkpoint" "$LOG" | tail -12
sudo -n docker kill mi50-a2-slotsteal >/dev/null 2>&1
stamp=$(date +%Y%m%d-%H%M%S)
cp "$LOG" "results/a2-slotsteal-$stamp.log"
cp /tmp/a2-t1.json "results/a2-slotsteal-$stamp.turn1.json"
cp /tmp/a2-t2.json "results/a2-slotsteal-$stamp.turn2.json"
cp /tmp/a2-t3.json "results/a2-slotsteal-$stamp.turn3.json"
echo "A2 client rc=$rc evidence=results/a2-slotsteal-$stamp.*"
exit "$rc"
