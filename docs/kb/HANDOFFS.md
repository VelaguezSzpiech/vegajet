# Agent run handoffs

Before starting, use `python3 tools/kb/search.py TOPIC --include-handoffs` from the checkout being reviewed. It searches both the curated historical KB and this checkout's validated public run records. `--kind handoff` searches only those records; omit both switches for the original curated-only search. Handoffs have no inferred model tag (engine is `repo`). Inspect the linked JSONL or `report` for the full event sequence, including failures; do not copy the rows into `tools/kb/kb.jsonl`. Draft records become visible to other checkouts only after a push and checkout of that branch or after merge.

Use [the CPU-only qualification guide](../OFFLINE_TESTING.md) to choose tests; the [workshop snapshot](https://github.com/VelaguezSzpiech/vegajet-workshop) provides historical evidence, not a second API. Cite a public tool, test name or artifact and whether it passed, failed or was blocked. Do not copy raw trace payloads, local locations or prompts from workshop records into a handoff.

The judge's local SQLite history is the source of detailed optimization evidence.
This is its **public handoff**, not another judge. Use it for model, kernel,
tooling and test work, including CPU-only and unsuccessful experiments. Each
agent/coordinator owns a unique run ID (date plus topic). From the repository root:

```sh
python3 tools/vj_handoff.py begin 20270101-example "Hypothesis or question to test"
python3 tools/vj_handoff.py result 20270101-example "Explain what changed or failed" \
  --scope cpu --outcome fail --evidence "test name, safe artifact ID or reproducible command"
python3 tools/vj_handoff.py run --scope cpu --evidence "test_vj_handoff" \
  20270101-example "Run handoff CLI tests" -- python3 -m unittest discover -s tests -p test_vj_handoff.py
python3 tools/vj_handoff.py handoff 20270101-example "Next reproducible step and why"
python3 tools/vj_handoff.py report
```

Prefer the wrapper for CPU checks and other noninteractive commands. It requires
an open record, writes the exit result automatically and returns the child exit
code. It records **only** the public label, evidence reference, scope and status,
not the arguments, output or environment. An exit of zero means that command
succeeded, not that performance improved. The child still displays normal output.
If interrupted before logging, leave the run open and record the interruption when resuming.


Append a result **as each meaningful attempt finishes**, before retrying or
switching harnesses. Keep failures even when a later attempt wins. Scope is
`static`, `cpu`, `simulation` or `gpu`; outcome is `pass`, `fail`, `neutral`
or `blocked`. CPU tests and simulation do not establish rig speed. Name the
comparison and unit for a measured claim; note missing qualification explicitly.
For a blocked or abandoned run, record the blocker and the next useful action;
no code change is needed for a handoff-only PR. Use one writer per ID; don't
share a file between agents. Review each record and run the privacy audit **before committing or pushing**.
Commit checkpoints to your working branch so other
harnesses can resume; unpublished local work is invisible to remote scouts.

**Privacy:** write each field deliberately for a public repository. Use a short
test name, public artifact reference or non-sensitive judge run identifier.
Never paste stdout, private prompts, credentials, personal details, machine paths,
model filenames, or hardware addresses. No automatic log capture or guarantee
that free text is safe: review the record and run `tools/privacy_audit.sh`.
Leave all raw judge data in its existing untracked location.

For `vj_loop.py`, the parent/coordinator records the hypothesis and sanitized
worker/judge outcomes on the **separate PR-assembly worktree**, not in the clean
loop controller or detached worker's
allowlisted tree. Do not change the measured candidate just to add evidence.
The handoff does not bypass the loop, judge, rig queue or qualification policy.

PR CI checks committed changes from the merge base: non-documentation changes
require a new, complete record with hypothesis, evidence and next action.
Prose-only Markdown/reStructuredText edits do not need a record; agent instructions,
skills and workflow configuration do. Existing published
records are immutable: use a new ID referencing the old one for corrections.
Use `python3 tools/vj_handoff.py check origin/main` after committing, before
opening the PR. The standard CPU-only CTest suite includes `test_vj_handoff`; `ctest --test-dir build/cpu-release -R ^test_vj_handoff$ --output-on-failure` exercises the CLI and KB integration without compiling GPU code. Link the record from the PR and scout report. Reports can read
the JSONL directly or use `report`; include failed/blocked results and note any
open runs. Check open draft branches as well as main so unmerged experiments are visible.
CI checks the submitted record, not whether an external agent logged
at the right moment or reported truthfully. It does not configure branch protection.
