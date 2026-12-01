// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
// VJ-201: consume a `.vjpack` at load time (docs/plan/VJ201_PACK_UPLOAD.md, "The minimal oracle hook").
//
// Off by default and opt-in in two ways: the operator sets `VEGAJET_PACK=<file>` and/or passes `--pack <file>`
// (plumbed through OrnithGpuOptions/.pack_path). With neither set the runner never calls into this file and every
// uploaded byte is exactly what the source-repack path produced before. With one set, the runner:
//   1. opens the pack and binds it to THIS load: tp, the per-rank row splits computed from the runner's bandwidth
//      vector, and the source model identity as the pack recorded it. Any difference refuses the load with a
//      message naming both sides - a pack is never silently mis-loaded;
//   2. serves the upload calls the pack covers (dense trunk, shared experts, LM head) from the pack's verbatim
//      native planes, with the runner's own strides and VRAM layout;
//   3. leaves every call it does not cover (routed experts, ssm_out, the nextn block, FWHT/SUB4/TCC-xor/--dot8-ab
//      sidecars) on the existing source-code path, and refuses the pack for affected tensors when any of those
//      configurations is active instead of mixing a rotated/sidecar plane with a packed one.
//
// The selection, validation and fallback decisions live here (not in the frozen oracle models/ornith/ornith_gpu.cpp),
// so they are unit-tested on the CPU: tests/test_vjpack_load.cpp.
#include <cstdint>
#include <string>
#include <vector>

namespace vegajet::pack::vjload {

// VEGAJET_PACK / --pack. Returns the empty string when neither is set (the default: no pack).
std::string resolve_pack_path(const char* env_value, const std::string& flag_value);

// Load configuration that decides whether the pack may serve calls at all.
struct Mode {
    bool sub4 = false;      // VEGAJET_SUB4_DOT8 (or a -D default): the runner derives a sub-4-bit sidecar from its
                            // host qs/dm vectors, which a packed call does not keep.
    bool tcc_xor = false;   // quant::tcc_xor_enabled(): an alternate VRAM row layout.
    bool fwht_dense = false; // --prefill-dot8 --dot8-fwht: a second, FWHT-rotated copy per dense projection.
    bool dot8_ab = false;   // --dot8-ab consumes routed/derived planes the pack does not carry.
};

// What the runner looks a call up by: the rank's measured bandwidth list and the per-rank maps its sharder built.
// `voc_begin/voc_rows` and `ff_begin/ff_rows` are indexed by rank (the runner's voc_off/voc_rows and
// local_ff_off/local_ff_r); the GDN/GQA lists are the runner's own row/head maps.
struct LoadMaps {
    uint32_t tp = 0;
    std::vector<double> rank_bw;
    std::vector<uint32_t> voc_begin, voc_rows, ff_begin, ff_rows, gdn_qkv_rows, gdn_v_rows, gdn_v_heads;
    uint32_t gdn_nk = 0, gdn_nv = 0, gqa_nq = 0, gqa_nkv = 0, gqa_q_begin = 0, gqa_kv_begin = 0;
};

// Why a pack may not serve a call (logged once per tensor, then the call repacks from the source as before).
enum class Skip {
    Ok = 0,
    NotPacked,   // the pack has no group for (rank, tensor, row run, window)
    Sub4,        // SUB4/MiLo sidecar active
    TccXor,      // TCC xor layout active
    Fwht,        // the call asks for the FWHT-rotated twin
    Dot8Ab,      // --dot8-ab active
    NotIndexed,  // a row-index source list (e.g. ssm_out): the pack stores one contiguous run
};
const char* skip_name(Skip);

// The pack's group that serves one upload call, with the call's native layout.
struct Plan {
    Skip skip = Skip::NotPacked;
    uint32_t rank = 0, rows = 0, cols = 0;
    uint64_t qs_stride = 0, dm_stride = 0; // as the runner's own upload allocates them
    bool q8 = false;                       // false: VJ_Q4_A8 (dm_stride = C/32*4); true: VJ_Q8_DP4A (fp16, C/32*2)
    const struct Loaded* pack = nullptr;   // opaque owner; null when skip != Ok
};

// An opened, validated pack. `open` refuses (error set, empty object) on any identity/layout mismatch.
struct Loaded {
    std::string path;
    uint32_t tp = 0;
    std::vector<double> rank_bw;
    std::string model_hash, layout_hash;
    // Packed native groups per rank, in the runner's upload order; `tensor` is the source tensor name and
    // first/rows the source row run, exactly as the pack's manifest records them.
    struct Group {
        std::string tensor;
        uint64_t first = 0, rows = 0, cb = 0, cols = 0;
        uint64_t qs_stride = 0, dm_stride = 0;
        std::string sha256;
        uint64_t payload_offset = 0; // rank-payload relative
    };
    std::vector<std::vector<Group>> ranks; // indexed by rank
};

// True when the configuration lets a pack serve any call.
bool usable(const Mode&);

// Does the pack for `tensor` record the same row split the runner computed? `pack_begin/pack_rows` and
// `runner_begin/runner_rows` are joined into "0/512 256/256" for the log. `what` names the split ("LM-head (vocab)").
struct SplitCheck {
    bool ok = false;
    std::string detail;
};
SplitCheck split_match(const char* what, const std::vector<uint32_t>& pack_begin, const std::vector<uint32_t>& pack_rows,
                       const std::vector<uint32_t>& runner_begin, const std::vector<uint32_t>& runner_rows);

// Posture of the pack's recorded layout for this load: tp, every per-rank split the runner derives, and the
// model/layout digests. On mismatch `error` names both sides. `pack_layout_hash` is the pack's own recorded layout
// digest, `model_hash` its model identity.
bool bind(const Loaded&, const LoadMaps& runner, const std::string& source_identity, std::string& error);

// The group that serves one call, or a skip reason. Never guesses: (rank, tensor, first, rows, cb, cols) must
// match one group exactly and its strides must be the ones the call allocates.
Plan plan_call(const Loaded&, const Mode&, uint32_t rank, const std::string& tensor, uint64_t first, uint64_t rows,
               uint64_t cb, uint64_t cols, bool q8, bool fwht_twin, bool indexed_rows);

// Bytes a call's planes occupy in VRAM (qs + dm/ds), the same size the runner allocates without a pack.
uint64_t vram_bytes(const Plan&);

} // namespace vegajet::pack::vjload
