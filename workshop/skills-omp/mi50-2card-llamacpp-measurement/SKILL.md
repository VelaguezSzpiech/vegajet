---
name: mi50-2card-llamacpp-measurement
description: "[quote removed]"
---

<!-- workstation-gpuq:begin -->
## MI50 GPU access on this workstation
For GPU work read `/etc/workstation/GPUQ.md`. Use `/usr/local/bin/gpuq explain --cards 1` for JSON blockers (choose the required subset). Prepare on CPU without a reservation. Once authorized, use `gpuq run --cards 1 --wait 30 --max-sec 120 --purpose LABEL -- COMMAND` with appropriate cards and limits. Inside use `gpuq verify`. No nesting, token commands, FREE/HELD parsing, or waiting on gpu.lock. Safety holds that lock continuously. Preserve visibility, stop flags and project approvals. Disjoint cards can run concurrently. Only run grants access.
<!-- workstation-gpuq:end -->

The system GPUQ guide supersedes older queue commands, power figures and locking examples below. Preserve stricter project gates.


# 2-card llama.cpp measurement on the MI50 box

Use when measuring decode/prefill of a big GGUF on both MI50s in `~/local-ai`.

## 1. Free the cards (the part that bites)

`strata-flash-next.service` is a **systemd --user** unit that holds both cards and auto-restarts.
Killing its processes or `docker stop strata-serve` just respawns it.

```bash
systemctl --user stop strata-flash-next.service
sleep 6
systemctl --user is-active strata-flash-next.service   # must print inactive
sudo -n docker ps --format '{{.Names}}'                # only searxng
rocm-smi --showmeminfo vram | grep Used                # both < 100 MB
```

Restore afterwards with `systemctl --user start strata-flash-next.service` and wait for
`curl -s 127.0.0.1:8080/v1/models` to answer (load takes ~2 min, 60 GB).

## 2. Preflight gates

- no `run/TRIPPED`, `run/NO-GPU-STOP`, `run/THERMAL-TEST-STOP`
- `mi50-guard.service` active; cap <= 150 W (`rocm-smi --showmaxpower`)
- blower: `it8686` `fan4_input` > 1000 RPM at idle; vifte ramps it under load (seen 1436 -> 3409)

## 3. Run under the lock, recorded

`flock` must be held by a script process, never `exec 9<lock` in an interactive shell.

```bash
python3 scripts/bench_record.py run --id "$(date -u +%Y%m%dT%H%MZ)-<session>-<slug>" \
  --session <id> --purpose "..." --kind benchmark --model <gguf> --image <img> \
  --context <ctx> --flags "..." -- \
  flock -w 900 run/gpu.lock bash run/<your-script>.sh
```

Inside the script: `sudo -n docker run -d --device=/dev/kfd --device=/dev/dri --ipc=host --ulimit memlock=-1 --network host --user 1000:1000 --group-add 992 --group-add 44 -e HSA_OVERRIDE_GFX_VERSION=9.0.6 -e HIP_VISIBLE_DEVICES=0,1 ...` and `trap 'docker rm -f $NAME' EXIT`.

## 4. Measurement rules that keep the numbers honest

- **Prompt + `n_predict` must fit in `n_ctx`**, or `/completion` returns HTTP 400 and you measure nothing.
- **Full context is the user's standing requirement**: `--ctx-size 262144`, 4K prompt is fine. Context size costs ~6% (47.19 at 32K vs 44.23 at 262K).
- **A/B only within one build and one harness, same day.** Cross-build comparisons produced a false +19%; the true same-build kernel gain was +5.6%.
- MTP weights (`blk.48`) are ignored unless `--spec-type draft-mtp`; check the load log for "unused tensor blk.48".
- `-sm layer` is sequential: a second card buys capacity, not bandwidth.

## 5. Report

`bench_record.py result --id ... key=value ... --verdict ...`, then `audit`. Write one results doc; cite run ids.
