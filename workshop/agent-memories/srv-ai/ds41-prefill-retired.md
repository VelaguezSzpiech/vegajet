---
name: ds41-prefill-retired
description: DeepSeek V4.1 Flash prefill is finished and retired by the user on 2026-12-26; no more work on it
metadata:
  node_type: memory
  type: feedback
  originSessionId: <uuid>
  modified: 2026-12-26T00:37:07.394Z
---

On 2026-12-26 the user retired prefill for the DeepSeek engine: goal reached (about 1,020 tok/s at 1,200 tokens), take the fastest version, merge, done. It is in the test version (`overnight/staging`), see HANDOFF.md in `/srv/dev/projects/ds41-iq1m`.

**Why:** The user had asked several times to stop spending effort on prefill and was annoyed that runs, reviews and kernels for it went on.

**How to apply:** No card runs, no kernels, no CPU work and no status paragraphs about prefill unless the user brings it up. When the user calls something done, stop the follow-up checks too, instead of finishing them first. All effort goes to decode. Replaces the active part of [[ds41-prefill8-precise]].
