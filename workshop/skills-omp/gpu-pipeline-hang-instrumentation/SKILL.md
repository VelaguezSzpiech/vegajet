---
name: gpu-pipeline-hang-instrumentation
description: "Locate an intermittent hang in a multi-stage GPU producer/consumer pipeline by adding flushed stage markers and async-error checks, instead of guessing from a frozen log"
---

# Locating an intermittent hang in a staged GPU pipeline

Use when an engine prints its startup lines and then goes silent while the process stays alive and the GPU sits busy — and the log only says something useless like `warmed up`.

## 1. Find the concurrency, not the kernels

A hang after "warmup complete" in a prefill path is almost always a **wait**, not a kernel. Look for a function with a worker thread plus condition variables:

```cpp
template <class G> int64_t process_piped(const int32_t* toks, int64_t n, G&& on_chunk) {
    std::mutex mu; std::condition_variable cv;
    int64_t in_ready = 0, in_used = 0, out_ready = 0, out_used = 0;
    std::thread worker([&]{ ... cv.wait(lk, [&]{ return in_ready > k; }); ... });
    auto embed  = [&](int64_t k){ ... cv.wait(lk, [&]{ return in_used  >= k - 1; }); ... };
    auto finish = [&](int64_t k){ ... cv.wait(lk, [&]{ return out_ready > k; }); ... };
}
```

Three waits, three threads, one shared mutex: a missed `notify_all` or an off-by-one in a predicate blocks forever and produces exactly this symptom.

## 2. Mark every stage, flushed

Add one lambda at the top of the function, gated by an env var so it costs nothing by default:

```cpp
static const bool stage_log = std::getenv("STRATA_Q36_STAGE_LOG") != nullptr;
auto mark = [&](const char* what, int64_t k) {
    if (!stage_log) return;
    std::fprintf(stderr, "stage %-14s k=%lld\n", what, (long long) k);
    std::fflush(stderr);          // without the flush the last marker is lost in a pipe
};
```

Mark **before and after every wait**, and after each long GPU stage:

```
w-wait-in / w-got-in          worker waiting for its input buffer
w-layers-done                 after the layer loop
w-wait-outbuf / w-got-outbuf  worker waiting for the output buffer to drain
e-wait-inbuf / e-got-inbuf    producer waiting for a free input buffer
f-wait-out / f-got-out        consumer waiting for the worker's output
f-stage1-done                 after the stage-1 forward
```

The last marker printed names the wait that is blocked. `w-wait-in` with no `w-got-in` means the producer never published; `f-wait-out` alone means the worker died or stalled.

## 3. Surface async faults at the stage that caused them

A GPU fault is asynchronous and often shows up as a hang. After each long stage:

```cpp
CK(cudaGetLastError());   // at the stage, not only at the end of the request
```

## 4. Preserve the log on timeout

A harness that kills the process can leave nothing diagnostic. Redirect the engine's stderr to a file, and on timeout copy that file aside **before** killing, so the last marker survives:

```bash
timeout -k 15 300 setsid flock -w 120 "$LOCK" env STRATA_Q36_STAGE_LOG=1 "$BIN" ... > "$LOG" 2>&1
rc=$?
[ $rc -eq 124 ] && cp "$LOG" "$LOG.timeout"      # keep the evidence
pkill -KILL -f "$BIN"; sleep 2
```

## 5. Rules that keep the diagnosis honest

- Do **not** conclude "unrelated to my change" from *"this stage uses a different code path"*. Warmup, short tail chunks, graph state and cross-arm leakage can all reach the path you changed. Only markers settle it.
- A request still running after N seconds is not automatically the same bug as an engine stuck for 10 minutes — classify them separately, and check whether N was even longer than a normal run.
- Reproduce with the **shortest** prompt that still enters the pipeline; a hang in chunk 0 needs no 24K-token prompt.
- Instrumentation is a code change: build it, and keep it behind an env var so the production path is unchanged and parity-testable.
