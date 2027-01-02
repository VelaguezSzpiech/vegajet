#!/usr/bin/env bash
# Run the three fixed correctness prompts against an already-running engine and save the outputs
# for scripts/compare_tokens.py. Engine-agnostic: works for llama.cpp (/completion) and for the
# Strata q36 serve path (/v1/chat/completions).
#
#   scripts/ornith-gate-short.sh <label> [port] [api=llama|openai]
#
# Writes run/gate/<label>-c1..c3.txt and prints the three answers' first lines.
set -euo pipefail
LABEL=${1:?usage: ornith-gate-short.sh <label> [port] [api]}
PORT=${2:-8102}
API=${3:-llama}
DIR=$HOME/local-ai/run/gate
mkdir -p "$DIR"
PROMPTS=$HOME/local-ai/results/prompts

call() { # $1 = prompt text
  python3 - "$PORT" "$API" "$1" <<'PY'
import json, sys, urllib.request
port, api, content = sys.argv[1], sys.argv[2], sys.argv[3]
if api == "openai":
    url = f"http://127.0.0.1:{port}/v1/chat/completions"
    body = {"model": "ornith", "messages": [{"role": "user", "content": content}],
            "max_tokens": 256, "temperature": 0, "stream": False}
else:
    url = f"http://127.0.0.1:{port}/completion"
    body = {"prompt": content, "n_predict": 256, "temperature": 0, "cache_prompt": False}
req = urllib.request.Request(url, data=json.dumps(body).encode(),
                             headers={"Content-Type": "application/json"})
r = json.load(urllib.request.urlopen(req, timeout=1800))
if api == "openai":
    print(r["choices"][0]["message"]["content"])
else:
    print(r.get("content", ""))
PY
}

for n in 1 2 3; do
  out="$DIR/$LABEL-c$n.txt"
  call "$(cat "$PROMPTS/correct-$n.txt")" > "$out"
  echo "--- $LABEL c$n: $(head -c 120 "$out" | tr '\n' ' ')"
done
echo "[gate] outputs in $DIR"
