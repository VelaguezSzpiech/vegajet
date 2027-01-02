#!/usr/bin/env bash
# C7: quality checks for the Coder via the running serve switch.
# Requires: scripts/strata-model.sh coder (max-context 131072) already started.
set -u
cd $HOME/src/strata-0.2.12
URL=http://127.0.0.1:8080
OUT=$HOME/local-ai/results/coder-quality-$(date +%Y%m%d-%H%M%S)

echo "== needle 32k/128k =="
.venv/bin/python tools/needle_bench.py --url "$URL" --lengths 32k,128k --depths 10,50,90 \
  --out "$OUT-needle.json" 2>&1 | tail -20

echo "== coding sanity (edit fixture) =="
python3 - "$URL" "$OUT-edit.json" <<'PY'
import json, sys, urllib.request
url, out = sys.argv[1], sys.argv[2]
req = json.load(open('$HOME/local-ai/results/edit8k.request.json'))
body = {"model": "qwen38-coder-iq1m-strata", "messages": req["messages"],
        "max_tokens": 600, "temperature": 0, "reasoning_effort": "none"}
r = json.load(urllib.request.urlopen(urllib.request.Request(
    url + '/v1/chat/completions', json.dumps(body).encode(),
    {'Content-Type': 'application/json'}), timeout=1800))
json.dump(r, open(out, 'w'))
c = r['choices'][0]['message'].get('content') or ''
print('finish', r['choices'][0]['finish_reason'], 'chars', len(c),
      'has_diff', ('---' in c and '+++' in c), 'tg', r['timings']['predicted_per_second'])
PY

echo "== standard-v1 sanity =="
.venv/bin/python tools/strata_bench.py --url "$URL" --runs 1 --out "$OUT-std" 2>&1 | tail -25

echo "results prefix: $OUT"
