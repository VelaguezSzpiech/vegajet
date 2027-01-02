# Building blocks of a loop file

Use the fewest steps needed to reach the goal. Workers can choose a technique or propose several strategies. Use the existing choose step for decisions that affect later work and keep validation independent of the proposal.

```json
{"about": "what this loop is for",
 "files": {"spec": "spec.md"},
 "vars":  {"best": null, "queue": []},
 "steps": [ ... ],
 "until": "best.score >= 1",
 "progress": "best.score",
 "output": ["best"]}
```
All steps together are one cycle. The loop ends when `until` is true, when `progress` has not grown for `--patience` cycles, after `--rounds` cycles, or when time is up. `until` or `progress` is required. Paths count from the loop file. `files` are read once at the start.

Everything is an **item**: `{"text": "...", more fields}`, or a list of items. Names that always exist: `task`, `context`, `notes` (hints from `nano-loop note`), `cycle`.

| Step | Does | Keys |
|---|---|---|
| `ask` | sends questions to the workers | `prompt`; `times` N or `each` LIST; `want`; answers go to `as` (new list) or `into` (field of each item); `roles` [..] in turn; `votes` N with want `yes` |
| `check` | runs your program on each item in the sandbox, writes `score` and `notes` | `of`, `cmd` with `{}`, optional `field` |
| `keep` | filters, removes duplicates, sorts, cuts | `of`, `as`; `where`, `unique` FIELD, `by` FIELD (highest first), `top` N, `rest` NAME for what is left |
| `add` | appends to a list | `of`, `to`, optional `last` N |
| `duel` | blind votes: candidates among each other, the winner against the best so far; replaces it only with a clear majority | `of`, `best`, `criteria`; `votes` 10, `need` 0.7; sets `won` |
| `set` | computes a value | `name`, `value` |
| `if` | branches | `when`, `then`, `else` |
| `repeat` | inner loop | `steps`, `max` 5, `until` |
| `choose` | three workers pick the next move from the state | `question`, `from` {name: {`about`, `steps`}}; the first move is taken if there is no majority; sets `move` |
| `save` | writes a file into the run folder | `of`, `file` |

`"why": "..."` on a step appears in the log.

**want:** `text` (default), `answer` (a complete result between tags; use it for code and documents), `list` (one JSON object per line, each becomes an item), `json` (one object), `yes` (yes or no, counted over `votes`). The engine adds the format sentence itself. For `list` show the fields in the prompt, always with a `text` field if the item is used as text.

**In prompts:** `{{name}}`, `{{name.field}}`, and with `each` also `{{item}}`, `{{item.field}}`, `{{index}}`, `{{role}}`. A list is printed as bullet points. Put long shared text first: the server reads it only once.

**Expressions** (`where`, `when`, `until`, `progress`, `value`): names and fields, numbers, `"text"`, `+ - * /`, comparisons, `and or not in`, and `len min max sum count best quoted`. `best(list)` is the item with the highest score. `quoted(item.quote, material)` is true if the quote really stands in the material. A missing field counts as 0 or empty.

## Patterns to combine
| Need | Steps |
|---|---|
| Many ideas, few good ones | `ask` times 10 with `roles` > `keep` unique > check or votes > `keep` top |
| Work that uncovers more work | `keep` top 10 of `queue`, rest back to `queue` > work > `ask` for new questions > `add` to `queue`; until `len(queue) == 0` |
| Catch wrong claims | `ask` list with a `quote` field > `keep` where `quoted(...)` > `ask` want yes votes 3 "try to refute" > `keep` |
| Learn from failures | `check` > `keep` the failed > `ask` for the mistake in one sentence > `add` to `tried`, last 12 > show `{{tried}}` to the next authors |
| Repair instead of rewrite | inner `repeat`: `ask` each `into` "text" with `{{item.notes}}` > `check` |
| Opponents | one `ask` attacks, one defends, a third judges with votes |
| Path depends on what was found | `choose`, or `if` when a number decides |
| Long document | first cycle: `ask` for sections as `list`; then one section per item; last a `duel` of complete versions |

## Examples (all tested, copy and change)
`examples/split-and-merge.json` research or a big question, `code-against-tests.json` programming, `decide.json` a decision, `extract-with-evidence.json` tables from long material.

## Rules
- Commands stand only in the loop file and never contain worker text. Do not add a step that would run what a worker proposes.
- A worker sees only its prompt: everything it needs must be in there.
- Every list that grows needs `unique`, `top` or `last`, or prompts grow until they no longer fit (250,000 tokens together with the answer).
- Test the shape cheaply first: `--rounds 1`, look at `state.json`, then let it run.
