# Independent Nano delegation client review

**PASS. Open findings are 0 P0, 0 P1 and 0 P2.**

Scope covers tools/m5n/nano_delegate.py, nano-swarm, its Turbo symlink, nano.py and tests/test_m5n_delegate.py in the release tree. This was an offline CPU review. No Pi process, inference process, GPU or queue command was started. Tests disabled network connections and binding. There was no connection to port 8137.

## Entry points and transport

- The executable at $HOME/.local/bin/nano-delegate resolves to the reviewed Python source. cli.py ran it in child processes with isolated temporary homes and projects. Its fixture replaces HTTPConnection in memory and rejects socket operations. All 60 CLI invocations passed, including a ten-worker barrier and unsorted lane IDs. Output used input order.
- profile.py dry-parses the two installed shell entry points, verifies both manifests and stops the server command before Python could start the engine. Q8 selects n32sparse and production/sessions. Turbo selects n32sparse-i8 and production/sessions-turbo. Both use the matching host, frequency map, ten independent slots, depth two, a 175 W request and the corresponding profile parameter.
- handler.py used the actual server argument parser, GET and POST handlers and local Tekken tokenizer with an in-memory engine stand-in. Both profiles advertised their model, ten lanes and 250880 capacity. The client refused the old eight-lane metadata. Supplying the wrong profile on a completion returned HTTP 400 before inference. Omitting the optional field retained compatibility with the earlier Pi request format. Foreign Host and browser Origin requests were rejected.
- The client uses fixed numeric loopback HTTP connections with no proxy lookup, redirect following, server startup, shell evaluation or provider fallback. The check is an operational compatibility test. It assumes the workstation and local listener are trusted. A profile string alone cannot authenticate a server or its binary.
- Readiness, delayed availability, profile mismatch, HTTP refusals, malformed responses, connection failure, oversized response and the 16 MiB request cap passed. CLI tests covered stdin, literal text, UTF-8 shared context, JSON batches, missing files, duplicate and malformed lanes, out-of-range budgets, unsupported flag combinations and mixed success. Invalid task schemas triggered no HTTP request.

## Sessions and output

- The default is stateless. A session is scoped by HOME, current directory, profile, explicit name and logical lane. The name is hashed and cannot escape its directory. Session directories were 0700 and lock and transcript files 0600. A contended lane failed without overwriting prior state. Other lanes in the same batch could finish and save independently.
- Only a successful visible answer with finish_reason stop appends a user and assistant pair. The history includes the caller-supplied context in the user turn. Server reasoning fields and token IDs were absent from the returned and persisted text. A transport refusal, missing output, truncated answer or corrupted history left the last good history intact. Capped visible text remains available in the returned result, with a nonzero exit.
- Two early review findings were fixed during the audit. An explicit --status --turbo check now exits 1 on a running Q8 service. Empty and capped answers no longer advance named histories. The server verifies nano_profile on each new-client POST as an additional profile consistency check. All three behaviors were retested.
- For callers, prefer stdin or --context FILE for long or sensitive material. Process arguments and shell history can expose positional text. A named session intentionally persists local plaintext. Retry just the unsuccessful lanes of a mixed batch. Reuse the same HOME, working directory, name, profile and logical lane to resume a conversation. An older server that lacks profile metadata must be restarted by its owner before use with this client.

## Evidence

cli.log records the 60 installed-link runs. handler.log records the server interoperability checks. profile.log records the two launcher resolutions. project-tests.log records seven passing project tests. reviewed.sha256 identifies the inputs. These tests establish CLI and API behavior offline. They make no claim of a live model run, GPU timing or end-to-end Antigravity and Pi execution.
