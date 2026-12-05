// SPDX-License-Identifier: AGPL-3.0-only
// Per-GPU VRAM headroom for the universal engine: the bytes one rank needs beyond its weights for a context of
// `ctx` tokens -- the per-sequence state core/vm_engine.cpp allocates (KV / latent caches, GDN state + conv ring +
// verify rollback, indexer keys / scores / selection, PLE history) plus a fixed activation / program / queue scratch.
// The executor subtracts it from the weight budget before choosing formats, so a context the cards cannot hold is
// refused up front (with the largest context that does fit) instead of failing an allocation or spilling experts.
//
// Every term comes from the blueprint's metadata dims; no model name is consulted. The sizes mirror the engine's
// state_buf() calls; a change there must change here (tests/test_vram_headroom.cpp pins both against a
// VmEngine attach).
#pragma once

#include "models/model_blueprints.hpp"

#include <cstdint>

namespace vegajet::headroom {

// Activation workspace, value arena, kernarg programs, AQL queues and AllReduce windows of one rank.
inline constexpr uint64_t kScratchBytes = 1ull << 30;
// The three-card HBM2 footprint target (3 x MI50 32 GiB, leaving each card ~2.7 GiB for the driver and firmware).
inline constexpr uint64_t kTotalHbmCapBytes = 88ull << 30;

struct Reserve {
    uint32_t ctx = 0;            // the context the state is sized for (after the dense-attention bound)
    uint64_t kv_bytes = 0;       // grows with ctx: KV / latent caches, indexer raw keys and blocks
    uint64_t fixed_state = 0;    // independent of ctx: GDN state / conv / rollback, PLE history
    uint64_t scratch = kScratchBytes;
    uint64_t total() const { return kv_bytes + fixed_state + scratch; }
};

// Bytes one of `tp` ranks needs for a context of `ctx` tokens. A gated hyper-connection plan (hc_streams > 1 with a
// low rank) replicates its mixer, so its KV heads are not divided; its dense attention bounds the context at
// indexer.top_k, exactly as core/vm_lower_qwen4exp does.
Reserve context_reserve(const blueprint::Description& d, uint32_t ctx, uint32_t tp);

// The largest context whose reserve leaves `weights` bytes of `per_gpu` free (0 when even 1 token does not fit).
uint32_t max_context(const blueprint::Description& d, uint32_t tp, uint64_t per_gpu, uint64_t weights);

}  // namespace vegajet::headroom
