nano-delegate --batch --session agy-review-42 --context README.md <<'JSON'
{"tasks":[
  {"lane":1,"prompt":"Identify contradictory instructions. Quote the lines."},
  {"lane":2,"prompt":"Which prerequisites are assumed? Cite the relevant section."},
  {"lane":3,"prompt":"Propose a minimal smoke test based on this guide."}
]}
JSON
