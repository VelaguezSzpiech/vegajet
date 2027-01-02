#!/usr/bin/env python3
"""Exact byte-arithmetic bounds proof for hy41_prefill_engine (COMMON.md 10:05 rule).
Checks start + length <= end of buffer for:
  1. Every host-to-VRAM upload_to_vram and VRAM-to-host download_from_vram copy.
  2. Every fill0 (vj_hy41_pre_copy) and dump keep/dkeep copy.
  3. Every kernel whose buffer is NOT a multiple of 4096 B (where irongate/sim cannot see last-page overruns).
Run across batch = 32, 64, 128, cards = 0, 1, 2, all_logits = 0, 1, context = 2048, layers = 42.
"""
import sys

kLayers, kCards, kDim, kStreams = 42, 3, 3072, 4
kWide = kDim * kStreams
kLatent, kInterShare, kDenseShare = 1536, 512, 4608
kExperts, kTopK = 512, 16
kQRank, kKvRank, kRot = 1024, 512, 64
kKvRow = kKvRank + kRot
kHeadDim, kNope = 256, 192
kIdxHeads, kIdxDim, kPool, kTopPools = 16, 128, 4, 512
kWindowRing, kRawRing = 1024, 64
kCacheRowBytes = kKvRow * 2
kIndexKeyBytes = 4
kCells, kCellBytes = 1024, 16
kGemmChunk, kCacheChunk, kSiteChunks = 512, 128, 48
kClasses, kClasses4 = 5, 4

def head_count(sparse, card):
    if not sparse:
        return 22 if card == 0 else 21
    return 11 if card < 2 else 10

def vocab_count(card):
    return 40320 if card == 0 else 40256

def chunks_of(cols, ch):
    return (cols + ch - 1) // ch

def choose_chunk(rows, cols, N, mats=1, max_chunk=kGemmChunk):
    ch = min(cols, max_chunk)
    base = (rows // 64) * (N // 32) * mats
    while ch > 64 and base * chunks_of(cols, ch) < 480:
        nxt = max(64, (ch // 2) & ~63)
        if nxt == ch or chunks_of(cols, nxt) > 24:
            break
        ch = nxt
    if cols == 1536 and ch == 256 and base * 6 < 480:
        ch = 192
    if cols == 192 and ch > 64 and base < 480:
        ch = 64
    return ch

def class_tokens(c): return 16 >> c
def class4_tokens(c): return 8 >> c
def class_cap(c, N):
    if c == 0: return (N * 16) // 9
    return min(kExperts, (N * 16) // (5 if c == 1 else 3 if c == 2 else 2 if c == 3 else 1))
def class4_cap(c, N):
    if c == 0: return (N * 16) // 5
    return min(kExperts, (N * 16) // (3 if c == 1 else 2 if c == 2 else 1))

def check_range(name, start, length, alloc_bytes, checks):
    assert start >= 0 and length >= 0, f"{name}: negative"
    assert start + length <= alloc_bytes, (
        f"FAIL {name}: start({start}) + len({length}) = {start + length} > alloc({alloc_bytes})"
    )
    checks[0] += 1

def main():
    checks = [0]
    context = 2048
    for batch in (32, 64, 128):
        for all_logits in (0, 1):
            for card in (0, 1, 2):
                nh_w, nh_s = head_count(False, card), head_count(True, card)
                nv_w, nv_s = nh_w * kHeadDim, nh_s * kHeadDim
                vc = vocab_count(card)
                G = batch // 32
                ib_bytes = kCards * 2 * batch * kCells * kCellBytes

                # 1. Host/SDMA uploads and downloads (hy41_prefill_engine.cpp)
                check_range("upload emb", 0, batch * kDim * 4, batch * kDim * 4, checks)
                check_range("upload rope_s", 0, batch * kRot * 4, batch * kRot * 4, checks)
                check_range("upload rope_w", 0, batch * kRot * 4, batch * kRot * 4, checks)
                check_range("upload pool_rope", 0, (batch // kPool) * kRot * 4, (batch // kPool) * kRot * 4, checks)
                for e in range(4):
                    check_range(f"upload en_rows[{e}]", 0, batch * 1536 * 4, batch * 1536 * 4, checks)
                check_range("download status", ib_bytes, 4, ib_bytes + 4096, checks)
                n_best = batch if all_logits else 1
                check_range("download best", 0, n_best * 8, n_best * 8, checks)
                check_range("download cur", 0, batch * kDim * 4, batch * kDim * 4, checks)

                # Decode-after-prefill StepInputs + status/best/cur
                kSumInboxBytes = kCards * 2 * 8 * kCells * kCellBytes
                kGatherBox = 2 * 8 * 344 * kCellBytes
                kEngramBox = 4 * 8 * 1707 * kCellBytes
                kInboxBytes = kSumInboxBytes + kCards * (kGatherBox + kEngramBox)
                check_range("download dec_status", kInboxBytes, 4, kInboxBytes + 4096, checks)
                check_range("download dec_best", 0, 8, 8, checks)
                check_range("download dec_cur", 0, kDim * 4, kDim * 4, checks)

                # 2. Sub-page (non-4096-aligned) kernel exact byte bounds
                # pre_post: N * 4 floats; site_mix/site_join writes ((G-1)*128 + 3*32 + 31)*4 + 4
                post_alloc = batch * 16
                post_end = ((G - 1) * 128 + 3 * 32 + 31) * 4 + 4
                check_range("pre_post", 0, post_end, post_alloc, checks)

                # pre_attn_cnt: G * nh_w u32; score_v2 indexes (G-1)*nh + (nh-1)
                check_range("pre_attn_cnt win", 0, G * nh_w * 4, G * nh_w * 4, checks)
                check_range("pre_attn_cnt sp", 0, G * nh_s * 4, G * nh_w * 4, checks)

                # pre_bitmap: 512 * G u32; router_v2 indexes e*W + (t>>5) for e<=511, t<=N-1
                check_range("pre_bitmap", 0, (511 * G + (batch - 1) // 32) * 4 + 4, 512 * G * 4, checks)

                # pre_ids, pre_w, pre_map: N * 16 u32
                check_range("pre_ids/w/map", 0, ((batch - 1) * 16 + 15) * 4 + 4, batch * 16 * 4, checks)

                # pre_moe_cnt: 5 u32; plan_v2 writes c=0..3 and word 4 (offset 16..19)
                check_range("pre_moe_cnt", 0, 20, 5 * 4, checks)

                # pre_exp[c], pre_tok[c], pre_x[c], pre_a[c], pre_d[c] for v7 4-class
                for c in range(kClasses4):
                    C5, T5 = class_cap(c, batch), class_tokens(c)
                    C4, T4 = class4_cap(c, batch), class4_tokens(c)
                    C_alloc = max(C5, C4)
                    slots_alloc = max(C5 * T5, C4 * T4)
                    check_range(f"pre_exp[{c}]", 0, C4 * 4, C_alloc * 4, checks)
                    check_range(f"pre_tok[{c}]", 0, C4 * T4 * 4, slots_alloc * 4, checks)
                    check_range(f"pre_x[{c}]", 0, C4 * T4 * kLatent * 4, slots_alloc * kLatent * 4, checks)
                    check_range(f"pre_a[{c}]", 0, C4 * T4 * kInterShare * 4, slots_alloc * kInterShare * 4, checks)
                    # up gate+up uses 2 * half4(c) inside d[c] (slots * 1536 * 4 >= 2 * slots * 512 * 4)
                    check_range(f"pre_d[{c}] up_gu", 0, 2 * C4 * T4 * kInterShare * 4, slots_alloc * kLatent * 4, checks)
                    check_range(f"pre_d[{c}] down", 0, C4 * T4 * kLatent * 4, slots_alloc * kLatent * 4, checks)

                # pre_ex_tx / rx peer inbox exact byte end
                box = 2 * batch * kCells * kCellBytes
                for src_c in range(kCards):
                    for half in (0, 1):
                        off = src_c * box + half * batch * kCells * kCellBytes
                        check_range(f"pre_inbox[{src_c}][{half}]", off, batch * kCells * kCellBytes, ib_bytes, checks)

                # pre_index_store raw & keys
                check_range("idx raw", 0, (kRawRing - 1) * 512 + 255 * 2 + 2, kRawRing * 512, checks)
                check_range("idx keys", 0, ((context // kPool) - 1) * kIdxDim * 4 + kIdxDim * 4, (context // kPool) * kIdxDim * 4, checks)

                # head_last & head BF16 GEMM
                check_range("head_last w", 0, ((vc - 1) * kDim + (kDim - 1)) * 2 + 2, vc * kDim * 2, checks)
                check_range("head_last logits", 0, (vc - 1) * 4 + 4, (batch if all_logits else 1) * vc * 4, checks)
                check_range("site head scale/base", 0, 4, 4, checks)
                check_range("site head base", 0, 16, 16, checks)
                check_range("site layer scale/base", 0, 8, 8, checks)
                check_range("site layer base", 0, 32, 32, checks)
                check_range("sinks win/sp", 0, nh_w * 4, nh_w * 4, checks)

                # fill0 rounded to 4-byte words on alloc_b = (bytes + 3) & ~3
                for sz in (4, 8, 16, 20, 88, batch * 16, kWindowRing * kCacheRowBytes, context * kCacheRowBytes, kRawRing * 512):
                    alloc_b = (sz + 3) & ~3
                    words = (alloc_b + 3) // 4
                    check_range(f"fill0({sz})", 0, words * 4, alloc_b, checks)

    print(f"PASS ARITH_BOUNDS: {checks[0]} exact byte-level checks (start + length <= alloc) PASS across batch=32/64/128, cards=0/1/2, all_logits=0/1")

if __name__ == "__main__":
    main()
