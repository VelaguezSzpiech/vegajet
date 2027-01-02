---
name: independent-claim-review
description: "Get a report or research claim set independently checked by a same-model subagent with its own web research, then reconcile its verdicts without trusting either side"
---

# Independent claim review

Use when a research report, model shortlist or hardware conclusion is about to be acted on and you want a second pass that is not your own reasoning repeated back.

## 1. Write the claims as a numbered checklist

Extract every load-bearing claim into one numbered list, one sentence each, phrased so it can be falsified. Include the ones you are confident about — those are where a reviewer earns its keep. Typical shapes:

- "Model X decodes at N t/s on hardware Y."
- "Model X fits Z GB at quant Q."
- "Architecture A is supported in build B."
- "Setting S is a dead end."

## 2. Spawn a same-model reviewer with an adversarial brief

```
agent(brief, { label: "Review<Name>" })   // eval/js; omit `agent` to use the session model
```

The brief must contain: the local file paths to read (read-only), the hardware context, the numbered claims, an explicit "find what the report missed" task, the output path, and these rules:

- Public information only — never put repository contents, file paths, hostnames or project names into a web query.
- Do not run GPU work, start services, or edit anything except its own review file.
- Verdict per claim: AGREE / DISAGREE / UNVERIFIED, each with a URL and the exact check that would settle it.
- Be adversarial; its value is finding what is stale, overbroad or unsupported.

The result auto-delivers; do not poll.

## 3. Reconcile — the reviewer is also fallible

For every DISAGREE, re-derive the claim yourself before accepting it. Real examples from one run:

- Reviewer said "[quote removed]". Wrong premise: the cards are 2×32 **GiB** = 68.7 GB, so 44.2 GiB weights + 6.0 GiB KV leaves ~14 GiB. The claim stood once expressed in bytes.
- Reviewer said "[quote removed]". Half-right: the files exist but fall back to 4.5 bpw because the expert rows are not divisible by 256. The precise claim survived; the absolute one did not.
- Reviewer said "[quote removed]". Correct — a PR had landed upstream, but the local build still had no `raon` arch string. Verify support against the *built binary*, not the PR.

Separate three outcomes: claim withdrawn, claim narrowed (add the condition), claim kept with better evidence.

## 4. What a review reliably catches

- Absolute words ("no", "only", "never") that are true only under conditions.
- "Fits" claims that ignore GiB-vs-GB, KV cache and runtime headroom.
- Support claims that cite a PR or model card instead of the binary you actually run.
- Extrapolations from another GPU presented as measurements.
- Missing candidates: ask explicitly for models that meet the stated screen.

## 5. Reporting discipline

- Declare a proof whose command runs **literally** and whose expected string appears **verbatim** in the output. Do not elide paths (`…/manifest.json`) — an elided command never matches.
- Never bake a live-varying value into an expected result (fan PWM, temperatures). Prove the invariant (who owns the header), not the sample.
- When a claim is later corrected, fix every place it appears — report, FINDINGS, STATUS, and the managed skill — and say plainly which earlier statement was wrong.
