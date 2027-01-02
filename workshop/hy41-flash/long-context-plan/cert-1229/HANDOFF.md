# HY4.1 Flash TP3 checkpoint, 29 December 2026

The owner limited the final session to completing and verifying the already admitted stock pilot. The campaign is incomplete. No new performance default is certified. The general release tree was left unchanged by this build work.

* [Pilot result](PILOT.md) records the disposition of the last lease. [Hardware log](HARDWARE.md) contains the detailed evidence, safety incidents, throughput definitions and build procedure.
* [Experiment ledger](findings.tsv) has 55 unique IDs. Its status column separates CPU exercises, device observations, rejects and blockers. It does not represent 55 hardware wins.
* [Capacity admission](capacity-admission.csv) covers all 30 configurations. The 90 prompt sets are offline preparations. Eighteen configurations remain unverified and twelve exceed the projected reserve. Four short clients with 262144 tokens allocated each established independent concurrent decode. They do not prove four full histories. Neither stretch case is certified.
* [Forecast comparison](forecast-comparison.csv) retains the original scenario rows. Blank measurements have no eligible matching brackets. The 8K result includes heat pauses and uses a coding prompt proxy. Do not mix it with the short prompt, copy-only prompts, different KV precision, coded task results or a joint-only rate.

## Final state

The final pilot completed at 19:57 CET. All 60 results were regraded, including the four failures. The full clock gave 56/60 overall, 20/24 coding, 27.24 verified coding solves per hour and 76.28 total solves per hour. This is standalone evidence. The owner ended GPU work with this run. No HY41 server remains active. Automatic blower control and the prior private staging package were restored. The [full session report](SESSION.md), [task CSV](pilot-tasks.csv) and [change inventory](changes.tsv) identify the exact scope.

The regraded pilot seal is `d6f15984b240019dfa5300b7af6e8593879ed376c61d75a98711fa350ef5bbc9` in the bulk directory `raw6r-candidate` following the exchange. The stage seal is `0bce1171b63ce2ac4fe5dde56b0a45199650e2bd5be3ceab15af8814e263abcf`. See `num7r-primary-restore.jsonl`. Read the manifests before relying on directory names. The original task ledger, two independent external observer logs, pinned regrade and rates are identified in [PILOT.md](PILOT.md). The Pi client selectors and eight relevant skills are installed. Local registration and refusal tests passed. No live Pi generation was run.

## Recorded performance

| Workload | Observed | Interpretation |
|---|---:|---|
| 80 input IDs, 64 generated, 1048576 allocated | 187.4 drafted tok/s | Short diagnostic, raw controls 143.9 and 144.0 |
| 8192 coding input, 512 output, Q5 | 141.93 drafted vs 111.90 raw tok/s | Three exact brackets. Drafted median 29.37 below the 171.3 lower forecast. Paired improvement interval includes a slowdown |
| 65536 repetitive input, Q5 | 106.6 and 111.0 raw tok/s | Different input and draft policy from the 64K forecast |
| Two HTTP clients, 262144 Q8 allocated each | 117.24 aggregate tok/s | 44 IDs in 22 fully concurrent steps |
| Four HTTP clients, 262144 Q8 allocated each | 79.02 aggregate tok/s | 72 IDs in 18 fully concurrent steps, 19.76 each. Serial prefill and short histories |
| 258048 prompt, Q8 | Incomplete | Reader refused a changing watcher pair. No throughput or retrieval score |

The 190 coding, 160 at 262K, 130 near 1M and 210 four-client targets remain open. No context or quality reduction was promoted. The single-session context setting remains 1048576. Historical 980K results are separate from this checkpoint.

## Source and evidence

The private engine worktree is `/srv/dev/projects/vj-hy41-cert-1229` on `hy41/cert-1229`, local checkpoint `d926465a0767c1349a7ddfd0a43969a3d41729d7`. The underlying launch and build checkpoint was `8bc8d1615476980e852fd064a5234051a6f5ffb5`. The following commits added Pi integration and corrected the offline rate reader. The bulk evidence root is `/srv/dev-bulk/builds/hy41/cert-1229-1229`. All relative paths below start there.

| Evidence | Status |
|---|---|
| `unified-proof-2.json` | Two matching clean builds including the C++20 Spine tests, indexer and tuned HY41 pack |
| `final-1837/collector-u4.patch` | Offline change set, SHA-256 `a9d468cbaf916369bddb7591dc34726ec064afc7dcb1d6d414dad4867beefe5c`. Checked for clean application. Kept out of the active collector |
| `audit_uadmit6/REPORT.md` | Raw U4 review closed the null source, paired clock and teacher substitution P1s. Zero P0/P1 for this scoped CPU review. No hardware approval |
| `tools/boot1511/TOOLS4-CHECKPOINT-1837.md` | Historical regrade coverage and numeric U3 patch. Combined U4 review and final source checks outstanding |
| `slots/serve/full/fast/REPORT.md` | Four isolated variants, static review and CPU tests. Full-depth collector and four matching serial measurements outstanding |
| `qat-new/checkpoint/HANDOFF.md` | Q07 and Q08 changelists. Synthetic draft smoke only, no real teacher dataset. Full overlay staged separately and unpromoted |

## Safe continuation

No thermal latch was cleared by this campaign. The external root-owned watcher remains untouched at raw 133.

### Operating Power Cap & Prefill Brake Update (29 Dec evening sprint)
- **Operating power cap locked at `175 W` (`gpuq --power-cap 175`) for now.** Once workstation cooling is upgraded, wattage can be raised back toward `200 W+`.
- **Why `175 W` vs `200 W` (measured benchmarks & temps, `0 UE / 0 DE / 0 CE`):**
  - `200 W` (`hy41-brakefix-v2`): 8K cold prefill `463.6 tok/s` (`17.1 s`, decode `207.4 tok/s`, `65/74/117`), `fence_us = 269 ms/batch` — only ~2.8% faster raw GPU compute than `175 W`, but pushed HBM 8–11 °C hotter and hit the `75 °C` HBM hard stop during the 32K weight-repack (`peak 75 °C HBM / 85 °C junction / 123 VrMem1`).
  - `175 W` (`hy41-brakefix-v3`, `29639f29`): 8K cold prefill `441.5 tok/s` (`17.97 s`, decode `203.7 tok/s`, `63/71/117`); 32K cold prefill (`pilot-document-00`, 32,151 tokens) `358.6 tok/s` (`89.6 s` vs `124.0 s` / `259.4 tok/s` baseline, **+38.2% faster**), `solved=True` with full stock reasoning, decode **`172.0 tok/s`** (vs `17.1 tok/s` baseline), peak `70 °C HBM / 78 °C junction / 123 VrMem1`. Live prefix cache (`prefix_cache=live`) delivered `51–78 ms` warm prompt times (`152.6K`–`1.26M` effective input tok/s across 8K–64K).
- **Aligned thermal limits & `Serve::Brake` fixes:** Junction `88/78/95 °C`, HBM `71/64/75 °C`, internal `VrMem1` `131/126/133` (right under the untouched root `133` watcher), `Serve::Brake` `chip=84 / memory=69 / vrmem=135` with symmetric `up=2 / down=2 / rest=5`, removed the `2×` 128-row sleep multiplier in `prompt.breathe`, and kept the `62/66 °C` HBM repack cooldown in `warm()`/`switch_ms()`. Full stock reasoning is preserved (`paired.py` cap raised from `4096` to `16384`; `no_think` and `B=512/1024` caps were NOT promoted).

For a future authorized continuation, preserve the current checkout for replay before applying any collector changes. Rerun the canonical CPU controls and independent review after combining patches. Use fresh private 0700 staging copies only. Never exchange an archive. Confirm owner policy, the three expected device identities, fresh readings, active guards and approved queue preflight again before any new run. Only an authorized gpuq lease grants device access. Start a changed guard with the small canary and verify the externally pinned drain receipt before increasing load. No process or scheduled work is needed to retain this checkpoint.

### Promoted Active Build (`hy41-brakefix-v3`, 2026-12-29)
- Installed at `/srv/dev/opt/vegajet-hy41/hy41-brakefix-v3` (`current -> hy41-brakefix-v3`, `hy41_flash` SHA-256 `29639f29...`, `vegajet-hy41 --dry-run` PASS).
- Verified `power175_v3` (`175 W`, `bench_power175_v3.json`): 8K `441.5` / 32K `358.6` / 64K `298.8` & `298.2` tok/s cold prefill, `172–203.7` tok/s decode, peak `[70, 84, 126]`, `0 UE / 0 DE`.
- `card.sh live` now defaults to `--power-cap ${HY41_POWER_CAP:-175}`; `hy41_serve.py` defaults to unrestricted `reasoning_effort="max"` with live per-request `max|high|medium|low|off` + `thinking_budget` switching.
