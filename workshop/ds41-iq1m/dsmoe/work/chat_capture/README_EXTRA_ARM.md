# New-chat route recording — prepared extra arm (CPU, no card run)

Coordinator UPDATE 99 cancelled `chat_capA` for now: card time goes to the speed goal first, and this
recording should join a run that loads the model anyway. No service or waiter is left running.

## Prepared fixtures

- Generator: `dsmoe/work/gen_chat_corpus.py` (deterministic; DeepSeek-V4.1 chat template from
  `$MNT/e/models-test/deepseek-v4.1-flash-1214/chat_template.jinja`).
- Export: `dsmoe/work/chat_corpus/` — 10 everyday dialogues, **8,153 tokens** total, each <=850
  tokens, exact 1214 Engram rows exported with `ram_t1_compare.export`:
  - 5 English, 5 German; 5 `thinking_mode=chat`, 5 `thinking_mode=thinking` (with reasoning_content
    on the final assistant turn, template `drop_thinking=True`).
  - `corpus.json` lists name, language, thinking mode, token count and `.in` path per dialogue.
- Fixed-name input dirs for the existing main-26c survey binary (`dsdense/work/qual6/build/ram_t1_decode`):
  `qinA/` (5 dialogues in the six fixed slots; `tool-calls` uses the 8-token `text.in`),
  `qinB/` (other 5 dialogues). Dry check passed with `S302_draft.place`.
- Dynamic extra-arm input dir: `extra_arm/in/` — `text.in` plus all ten `*.in` symlinks.
- Dynamic survey binary: `extra_arm/ram_t1_dynamic` (built from qual6 tool source + dynamic
  `ram_t1_survey.hpp`: `VJ_SURVEY_DOCS=name1,name2,...`, `VJ_SURVEY_ARMS=full=`). Dry check with all
  ten dialogues passed (`--dry`, `S302_draft.place`, rc=0). It records segments named
  `full@<dialogue>` and supports joining any survey run that loads the model anyway by appending
  our docs to its `VJ_SURVEY_DOCS` (time cap permitting).

## Command if run as a separate arm when allowed

One load of the main-26c survey stack takes ~137 s; 8,153 tokens at ~24.6 ms take ~200 s, so two
300 s jobs of five dialogues each are needed with this loader (or all ten in one run if a newer
faster loader build is used). Existing dry-verified commands are in `run_chat_captures.sh`; note
that under UPDATE 99 `-m trace` is reserved to clmri/clmega/clprefill, so this command must be run as
part of a coordinator-approved run (or with a valid proof/assignment), not by a standalone dsmoe
card.sh call.

Example dynamic two-run split (5 docs each) using `extra_arm/ram_t1_dynamic`:

```bash
DOCS1=en_kitchen_chat,en_travel_thinking,en_moving_chat,de_backen_chat,de_wohnung_chat
DOCS2=en_email_thinking,en_weekend_chat,de_termine_thinking,de_reise_thinking,de_werkstatt_chat
VJ_SURVEY_DOCS="$DOCS1" VJ_SURVEY_ARMS=full= VJ_IQ_SURVEY_SEC=135 VJ_IQ_PAUSE_SEC=3 \
  extra_arm/ram_t1_dynamic --iq1m-ram <shard1> <S302_draft.place> iq1s/work/hs \
  extra_arm/in <out1> survey layer
VJ_SURVEY_DOCS="$DOCS2" VJ_SURVEY_ARMS=full= VJ_IQ_SURVEY_SEC=135 VJ_IQ_PAUSE_SEC=3 \
  extra_arm/ram_t1_dynamic --iq1m-ram <shard1> <S302_draft.place> iq1s/work/hs \
  extra_arm/in <out2> survey layer
```

## Refit and judging (CPU, ready)

`dsmoe/work/chat_place/refit.py` reads the six `qual6` domain traces plus the ten chat traces from
one or more survey outputs (fixed `outA/outB` layout or dynamic `full@name` segments), fits all
15,360 experts (cold experts keep their line with hot=0), and writes:

- `S315_chat7.place` — 31.5 GiB/card capacity (same expert bytes as existing `S315.place`), no draft reserve.
- `S315_draft_chat7.place` — same capacity minus 2.4 GiB per card (three cards) for the draft.
- half-fit variants (`S315_chat7_fitfirst.place`, `S315_draft_chat7_fitfirst.place`) for honest
  held-out scoring on the second half of every domain (chat is split per dialogue).
- `report.json` and `report.md`: per-domain held-out outside-card %, cold experts/token, MB/token,
  wait us/token, 36-slot cache hit %, and per-six-row-step equivalents using the clmri `sim.py`
  model; final placements are also checked with the clmri prefill engine `--dry` at
  `VJ_IQ_CARD_LIMIT_GIB=31.5` and the result is written into the report.

Never fitted on `noram/work/out/q-ref1`; the corpus is entirely new text written for this task.
