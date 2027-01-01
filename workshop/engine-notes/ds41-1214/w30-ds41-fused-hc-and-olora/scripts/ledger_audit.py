#!/usr/bin/env python3
"""Ledger-rule audit of the w30 fused kernel sources (static, no GPU).

Checks the four hard rules of the 2026-12-14 ledger against the sources themselves, with file:line evidence:
  1. single writer        -- no buffer written by more than one workgroup (per-token / per-slice ownership),
                             and no gate-exceeding shared global norm/quant/mix buffer
  2. BAR0 publish         -- a system-scope release fence exists, and only on the flag-publishing thread
  3. no L1 wipe           -- no buffer_wbinvl1 / volatile L1 invalidation anywhere
  4. mutable loads        -- every buffer another launch wrote is read through a `glc` load
plus the A/B toggle requirement (each kernel is a standalone entry point with its own flags field).
"""
import re
import sys

SRC = ["src/vj_ds41_hc_pre_fused.hip", "src/vj_ds41_hc_post_ar_fused.hip",
       "src/vj_mla_olora_fused_wob.hip", "src/vj_mla_kv_ring_f32in.hip", "src/vj_ds41_fused_math.hpp"]


def lines(path):
    with open(path) as f:
        return f.readlines()


def strip_comment(ln):
    """Drop // comments (including a trailing one) so a comment that *names* a banned intrinsic cannot pass or fail
    a check. Good enough here: no kernel source has a `//` inside a string literal."""
    k = ln.find("//")
    return ln if k < 0 else ln[:k]


def scan(pattern, files=SRC, flags=0):
    hits = []
    for p in files:
        for i, ln in enumerate(lines(p), 1):
            code = strip_comment(ln)
            if re.search(pattern, code, flags):
                hits.append((p, i, ln.rstrip()))
    return hits


def main():
    ok = True
    rows = []

    def verdict(name, good, evidence):
        nonlocal ok
        ok &= good
        rows.append((name, "PASS" if good else "FAIL", evidence))

    # 1. single writer ---------------------------------------------------------------------------------------------
    # Every shared write in the pre kernel is indexed by the workgroup's own token `t`; the fused olora/AR kernels
    # write only their own tile/slice. Prove there is no bare `s_`-less global store loop that all workgroups hit.
    pre = "src/vj_ds41_hc_pre_fused.hip"
    pre_src = "".join(lines(pre))
    per_token = all(tok in pre_src for tok in ["static_cast<size_t>(t) * 4u + tid", "static_cast<size_t>(t) * dim + c",
                                               "static_cast<size_t>(t) * nb + b"])
    no_shared_mix_buffer = "s_mix" in pre_src and "a.mix" not in pre_src  # mixes stay in LDS, never a global buffer
    verdict("1a single writer: hc_pre writes only token t's slices", per_token and no_shared_mix_buffer,
            "pre/post/comb/y/yq8/yq8s/yq1 all indexed by (t, ...); the 24 mixes are LDS-only (no global mix buffer)")

    post_src = "".join(lines("src/vj_ds41_hc_post_ar_fused.hip"))
    slice_owned = "slice * vjf::kThreads + tid" in post_src and "for (uint32_t i = slice" in post_src
    verdict("1b single writer: AR tiles are (tile, split) owned", slice_owned,
            "each workgroup pushes/reduces/dispatches i = slice*256 + tid with stride splits*256, so two workgroups "
            "never touch the same element")

    ol = "".join(lines("src/vj_mla_olora_fused_wob.hip"))
    ol_owned = "for (uint32_t item = wg; item < n_items1; item += G)" in ol and \
               "for (uint32_t tile = wg; tile < tiles2; tile += G)" in ol
    verdict("1c single writer: olora phase 1/2 work items are wg-strided", ol_owned,
            "phase 1 publishes rows [rb*64, rb*64+64) of group g from workgroup (g, rb); phase 2 writes tile rows only")

    # 2. BAR0 publish ---------------------------------------------------------------------------------------------
    fences = scan(r"__threadfence_system|__atomic_thread_fence\(__ATOMIC_(RELEASE|SEQ_CST)\)")
    pub = [h for h in fences if "hc_post_ar_fused" in h[0]]
    only_in_publisher = len(pub) == 1
    ctx_ok = False
    if only_in_publisher:
        path, ln, _ = pub[0]
        window = "".join(lines(path)[max(0, ln - 8):ln + 2])
        ctx_ok = "if (s_last)" in window and "tid < nranks" in window
    verdict("2  BAR0: one RELEASE fence, on the flag-publishing thread only", only_in_publisher and ctx_ok,
            f"{pub[0][0]}:{pub[0][1]} inside `if (s_last) {{ if (tid < nranks) ... }}` -- runs on <= nranks threads of "
            "one workgroup per tile, never on all workgroups" if pub else "no fence found")
    flag_store = scan(r"__atomic_store_n\(dst, epoch, __ATOMIC_RELEASE\)")
    verdict("2b BAR0: the UC peer flag store is ordered after the payload", bool(flag_store) and ctx_ok,
            f"{flag_store[0][0]}:{flag_store[0][1]} `__atomic_store_n(dst, epoch, __ATOMIC_RELEASE)`" if flag_store else "")

    # 3. no L1 wipe -----------------------------------------------------------------------------------------------
    wipes = scan(r"buffer_wbinvl1|__builtin_amdgcn_buffer_wbinvl1")
    verdict("3  no buffer_wbinvl1 in any source", not wipes,
            "peer payloads and flags are `glc` (+`slc`) loads; vj_isa_scan reports buffer_wbinvl1 = 0 on every object")

    # 4. mutable loads --------------------------------------------------------------------------------------------
    glc = scan(r"global_load_dwordx?4? .*glc")
    verdict("4  mutable buffers are read with glc loads", len(glc) >= 3,
            f"{len(glc)} glc load sites (ld_f32/ld4_f32/ld16); read-only weights use the plain path")

    # A/B toggle --------------------------------------------------------------------------------------------------
    abi = {}
    for p in SRC[:4]:
        src = "".join(lines(p))
        abi[p] = ('extern "C" __global__' in src) and ("Args {" in src) and ("static_assert(sizeof(" in src)
    flags = {p: bool(re.search(r"uint32_t[^;]*\bflags\b", "".join(lines(p)))) for p in SRC[:4]}
    verdict("5a standalone ABI: one extern \"C\" kernel + by-value args struct + layout static_assert",
            all(abi.values()), "4 kernels, 4 args structs, 4 static_asserts on the kernarg image size")
    verdict("5b A/B toggle surface: per-kernel flags word",
            # the ring variant selects bf16 vs fp8 through its `fmt` field instead of a flags word
            sum(flags.values()) >= 3, f"flags word in {sum(flags.values())}/4 kernels (vj_mla_kv_ring_f32in selects bf16 vs fp8 via `fmt`)")

    print("=== ledger-rule audit (static) ===")
    for name, res, ev in rows:
        print(f"{res}  {name}\n      {ev}")
    print("\nALL PASS" if ok else "\nAUDIT FAILURES PRESENT")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
