# route.hip integration (VegaJet Nano compact router)

## Kernels and ABI

`route.hip` is self-contained (only `<hip/hip_runtime.h>`). Compile it exactly like
`vj_m5n_compact.hip` with `-DM5N_GROUP=4 -DM5N_ROUTE_PLAN` (for `plan4`) and
`-DM5N_GROUP=8 -DM5N_ROUTE_PLAN` (for `plan8`):

```
/srv/dev/opt/therock-7.12/bin/hipcc --offload-arch=gfx906 --genco -fuse-cuid=none \
  -O3 -std=c++17 -DM5N_GROUP=8 -DM5N_ROUTE_PLAN route.hip -o vj_m5n_plan8.hsaco
/srv/dev/opt/therock-7.12/bin/hipcc --offload-arch=gfx906 --genco -fuse-cuid=none \
  -O3 -std=c++17 -DM5N_GROUP=4 -DM5N_ROUTE_PLAN route.hip -o vj_m5n_plan4.hsaco
```

It exports three kernels (all `wave64`, `amdgpu_num_vgpr(48)`, 0 spills, 0 `v_mul_lo_u32`):

| kernel | signature | block/grid | kernarg |
|---|---|---|---|
| `vj_m5n_pick` | `void(const RouterArgs)` | grid `M`, block `64` | 64 B |
| `vj_m5n_group` | `void(const PlanArgs)` | grid `1`, block `256` | 40 B |
| `vj_m5n_route` | `void(const RouteArgs)` | grid `1`, block `1024` | 64 B |

`vj_m5n_pick` / `vj_m5n_group` preserve the existing ABI as a fallback. The
recommended path is `vj_m5n_route`: **one dispatch per MoE layer** instead of two.
It supports `M = 1..64` (all raw M=1 and active M=8..30 batches; fall back to the
two old launches for `M > 64`).

`RouteArgs` is 64 bytes and occupies `RouterArgs`' existing 4-byte padding slot with
`M`, so adding it to `m5n_abi.hpp` (or using the delivered `route_abi.hpp`) is enough:

```cpp
struct RouteArgs {
    const float* logits; const float* bias;
    int32_t* ids; float* w; float scale; uint32_t M;
    Item* items; uint32_t* tokref; uint32_t* nitems;
};
```

Kernel argument map (`vj_m5n_plan4` and `vj_m5n_plan8`):
```
vj_m5n_pick=64
vj_m5n_group=40
vj_m5n_route=64
```

## ninth.cpp / engine patch

Load the combined kernel from the `plan4`/`plan8` modules (which also still export
the old pair):

```cpp
s.pick = K("vj_m5n_plan8", "vj_m5n_pick");
for (int i = 0; i < 2; ++i) {
    s.group[i] = K(i ? "vj_m5n_plan8" : "vj_m5n_plan4", "vj_m5n_group");
    s.route[i] = K(i ? "vj_m5n_plan8" : "vj_m5n_plan4", "vj_m5n_route");
    ...
}
```

In `mixer_and_routed_fast`, inside `#ifdef M5N_TEN if (lane_step)`, replace the
pick dispatch and the later group dispatch with one route dispatch. Keep the old
pair only when `M > 64`:

```cpp
#ifdef M5N_PACKED
if (moe) {
    if (M <= 64u) {
        const mk::RouteArgs ra{s1.router.logits, s1.router.bias, s1.router.ids, s1.router.w,
                               s1.router.scale, M, s1.plan.items, s1.plan.tokref, s1.plan.nitems};
        s.q.dispatch(s.route[M > 17], ra, false, 1, 1, 1, 1024);
    } else {
        s.q.dispatch(s.pick, s1.router, false, M, 1, 1, 64);
    }
}
#else
if (moe) s.q.dispatch(s.k.router, s1.router, false, M, 1, 1, 64);
#endif
if (gdp && !replay_gdp) s.q.dispatch(s.k.recur_lanes, ka, true, 4 * s1.gdp_wgs);
#ifdef M5N_PACKED
if (moe && M > 64u) {
    s.q.dispatch(s.group[M > 17], s1.plan, !(gdp && !replay_gdp), 1);
}
#else
if (moe) s.q.dispatch(s.k.plan, s1.plan, true, 1);
#endif
```

Ordering notes:

* Current `pick` already has `barrier=false`, overlapping `stage1_lanes`; route keeps
  that placement and uses the same `barrier=false`.
* When `gdp && !replay_gdp`, the following `recur_lanes` has `barrier=true`, which
  waits for route (and its writes to ids/items) before the recurrence, exactly as it
  waited for pick before.
* When there is no recurrence, the next consumer (`stage2`/`xup`/etc.) is a
  `barrier=true` dispatch and waits for the single route workgroup.
* No unconditional cross-kernel synchronization is added; the only new barrier is
  the workgroup-local `__syncthreads()` inside the single route launch. The
  all-reduce/GDP recurrence path is untouched.
* Keep `up4/up8/down4/down8` built from `vj_m5n_compact.hip` as today; only the
  `plan4`/`plan8` module kernels change. No expert-computation code is modified.

## Algorithm

* Pick: lane `l` owns the 8 contiguous experts `8*l..8*l+7`, loaded with two
  aligned `float4` loads each for logits and bias. Per-lane local max resolves
  intra-lane ties to the lower `i`; one DPP `max64` tree gives the global key; one
  64-bit ballot gives the set of lanes holding that key and `ctz` selects the
  lowest lane, which is also the lowest expert id because lane blocks are
  contiguous. Two `readlane`s fetch the winner index and sigmoid; one masked clear
  removes that expert. Ten rounds produce exact ids/weights (same sigmoid,
  normalization, scale and -3.4e38 sentinel semantics as `router_topk_quick_wg`).
* Group: the same 1024-thread workgroup first picks rows across its 16 waves
  (rows `wave + 16*k`), stores ids/tokens in shared memory, then initializes 512
  counters, counts atomically, scans `(count<<16 | ceil(count/G))` with 6 shuffles
  per wave and 8 wave sums, and fills `Item`/`tokref`/`nitems` using the exact
  packed base layout of `vj_m5n_compact.hip`.
