curl --noproxy '*' -fsS http://127.0.0.1:8137/v1/models
curl --noproxy '*' -fsS http://127.0.0.1:8137/v1/chat/completions \
  -H 'Content-Type: application/json' --data-binary @- <<'JSON' |
{"model":"mistral-5-nano","nano_profile":"q8","reasoning_effort":"low","max_completion_tokens":4096,
 "messages":[{"role":"user","content":"Give one practical concurrency test."}]}
JSON
jq '.choices[0] | {text: .message.content, finish_reason}'
