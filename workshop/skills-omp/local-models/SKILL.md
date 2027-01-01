---
name: local-models
description: Select and verify an existing Linux local-model server without changing services or GPU limits.
---
# Local models

Use `/localmodel` to list available local models. Select an exact listed provider/model with `/localmodel provider/model`.
The command does not download models or start, stop or reconfigure a server.
The supported existing provider IDs are `Local`, `llama.cpp` and `ornith`.
Configure another provider through the native model catalog, not a PowerShell launcher.

Inspect the model catalog through a secret-safe native interface, or ask for a redacted model entry.
Do not read models.yml into model context. Read the server documentation before an approved configuration change.
Use the GPU lease before GPU work shared with another agent. Check current ownership before a release.
Do not change clocks, fan curves, thermal limits, services or model files without separate approval.
Test the actual chosen model with a small authorized request. Report its observed result and any untested hardware path.
The local-lean hook reduces only long tool descriptions. It preserves policies, messages, schemas and tool choice.
