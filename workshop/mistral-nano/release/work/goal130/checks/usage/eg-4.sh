python3 - <<'PY' | nano-delegate --batch --session codex-review-17 --context README.md
import json
topics = ["setup", "dependencies", "flags", "examples", "testing", "security",
          "paths", "version claims", "troubleshooting", "cleanup"]
print(json.dumps({"tasks": [
    {"lane": n, "prompt": f"Review {topic}. Quote one questionable claim or say no finding."}
    for n, topic in enumerate(topics, 1)]}))
PY
