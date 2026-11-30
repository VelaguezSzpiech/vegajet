# Spec — Model Advisor ("What should I run?")

**CLI:** v0.1.3 (Dec 7) as `vegajet fit` · **Live catalog + UI panel:** v0.1.5 (Jan 4)

## User story
> I start VegaJet. It detects my cards and RAM, then tells me the best models for **coding / chat / reasoning / long-context**, how fast each will run **on my machine**, and how smart each is compared to the others. It stays current as new models come out.

## How it works
```
hw_profile.json ─┐
                 ├─► planner (AutoPack + AutoCut) ─► feasible plans ─► rank by goal ─► table / UI
catalog.json  ───┘        (per model × quant)          tok/s, quality      + "why" text
```
- **Speed** is computed locally from the planner's roofline, calibrated on your own `hw_profile`. It's accurate to ±10% on qualified rigs.
- **Intelligence** = public benchmark score (normalised 0–100 per category) × quant retention × prune retention. It's labelled **"estimated"** until community `vj-eval` results exist for that exact model+quant+rig class, and **"measured"** after that.
- **Ranking** = best quality that clears the user's speed floor (default 20 tok/s interactive; 5 tok/s "patient" mode).

## Catalog
- Lives in a separate repo, `vegajet-catalog`, as a **signed** JSON (minisign/sigstore) so a compromised mirror can't push malicious URLs.
- **Update cadence:** an hourly CI job **detects new GGUF uploads** (Hugging Face API, curated org list); a **daily** job refreshes benchmark scores and publishes. "Hourly" for discovery is fine. Benchmarks don't change hourly, and more frequent pulls risk rate limits.
- Each entry is reviewed by a bot plus one human before it's marked "recommended" (licence check, architecture supported by the IR, GGUF sanity).
- **Privacy:** the client only *downloads* the catalog (one GET, no identifiers). Auto-update is opt-in, and `--offline` uses the bundled snapshot. That matches VegaJet's sovereignty pitch.

Example entry: `specs/catalog.example.json`.

## CLI output (target)
```
$ vegajet fit --goal coding
Detected: 3× Instinct MI50 32GB (gfx906) · 128 GB DDR4 @ ~40 GB/s

 #  model                     plan             tok/s   coding   overall   notes
 1  GLM-4.5-Air 106B-A12B     Q4  all-VRAM       163     est 71    est 74    best coding/speed balance
 2  Ornith-122B               Q5  all-VRAM       158     meas 69   meas 75   your current model
 3  gpt-oss-120b              MXFP4 all-VRAM     277     est 66    est 70    fastest
 4  Qwen3-235B-A22B           Q4  prune 10%       54 ⚠   est 75    est 78    below 90% speed; add 1 card → 82 tok/s
Scores: est = public benchmarks × quant/prune retention; meas = community vj-eval.
```
(Benchmark scores above are illustrative placeholders, not real data.)

## Accuracy rules
1. Never show a benchmark number without its source and date (tooltip in the UI).
2. Never mix benchmark versions in one column. Normalise per suite.
3. Show `est` / `meas` on every quality figure.
4. When the planner can't meet a target, say what would fix it (see AutoCut).
