// SPDX-License-Identifier: AGPL-3.0-only
// InterpBackend: the universal VM engine (core/vm_engine.hpp) with its kernels executed by core/vm_interp on the
// host, so the real token path (arenas, descriptor programs, dataflow value layout, AllReduce, generate loop) runs
// end to end without a device.
//
// MockBackend already owns per-rank host arenas and byte storage: upload()/download() land in Rank::mem, arena()
// hands out VAs from a distinct slab per rank, share() records peer mappings. This backend keeps that storage and
// only replaces what "executes":
//   * submit_token() records the token's launches and kernarg blocks per rank (it does not run the kernels);
//   * wait() on the last rank of the token executes every rank in lockstep, launch by launch: the kernarg block
//     gives the program VA and op count ({program u64, num_ops u32, cache_policy u32, status u64, pad}, 32 B), the
//     VjVmOpDesc array is read from that rank's storage, and each op runs through vegajet::vminterp against a
//     Memory view of all ranks' storage. Ops between GridBarriers are independent, so they execute in program
//     order (GridBarrier itself is a no-op for the interpreter).
//
// Three things are done here rather than in the interpreter, because they are launch-level or cross-rank:
//   * ArTile (ops/kernels/vj_vm_ar.hpp): every rank reaching the same ArTile op has its partial vector summed in
//     rank order and the sum written to each rank's own out buffer (the device's tiles are a transport detail,
//     the sum it computes is exactly this);
//   * Flag::ExpertIndexed GEMVs (VjExpertGemvDesc): one op is expanded into its k per-expert ops, exactly as the
//     kernel's expert loop does (plane base + ids[j] * stride, output slot j * rows);
//   * VjVmFlashDesc::reserved: the device maps a local query head to its local KV head as (h + reserved) / group,
//     so a rank whose KV range does not restart at the same group is executed per KV head with the cache and the
//     sink/query pointers rebased (the interpreter's kh = h / group is only the reserved == 0 case).
// Anything else the interpreter cannot run comes back from wait() as false with the opcode and the failing VA.
#pragma once

#include "core/vm_engine.hpp"
#include "core/vm_interp.hpp"

#include <cstring>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace vegajet::vmengine {

class InterpBackend : public MockBackend {
public:
    bool computes() const override { return true; }  // it executes the programs
    // reads what the interpreter computed (its map is authoritative once mapped), else MockBackend's storage
    bool download(uint32_t rank, void* dst, uint64_t va, size_t bytes, std::string* why) override {
        if (mapped_ && mem_.contains(va, bytes)) {
            std::memcpy(dst, mem_.raw(va, bytes), bytes);
            return true;
        }
        return MockBackend::download(rank, dst, va, bytes, why);
    }
    // Per-rank host sizes of the regions the engine allocates but never uploads (they hold intermediates), so the
    // interpreter map can cover them before the first token.
    struct Workspace {
        uint64_t act_bytes = 0;  // RankState::act: 2 * max(d_model, dense_ff, expert_ff) * 4
    };

    struct Stats {
        uint64_t tokens = 0, launches = 0, ops = 0, ar_ops = 0, expert_ops = 0, flash_rebased = 0;
    };

    // The model callback is never called: the kernels are the interpreter, not a host callback.
    InterpBackend(uint32_t ranks, uint64_t arena_bytes);

    // The engine's per-rank state (Replica::st), in backend-rank order; called once, after the engine is built and
    // before the first token. Registers the value arena, the activation scratch, the IO block and every named
    // per-sequence state buffer (KV caches and friends) that no upload ever created.
    void attach(const std::vector<RankState>& st, const Workspace& ws);

    bool upload(uint32_t rank, uint64_t va, const void* src, size_t bytes, std::string* why) override;
    bool submit_token(uint32_t rank, const std::vector<kfd::TokenLaunch>& launches,
                      const std::vector<uint8_t>& kernargs, std::string* why) override;
    // The interpreter executes the M=1 straight programs only; it has no implementation of the batched vj_vm_gemm
    // dispatches. supports_batch_dispatch() stays false (the engine then uses per-token prefill/verify) and a direct
    // submit is refused with an explicit reason instead of the base class's empty one.
    bool submit_batch_dispatches(uint32_t rank, const std::vector<BatchDispatch>& dispatches, std::string* why) override {
        (void)rank;
        (void)dispatches;
        if (why)
            *why = "InterpBackend has no batched (M>1) dispatch support";
        return false;
    }
    bool wait(uint32_t rank, std::string* why) override;

    const Stats& stats() const { return stats_; }
    const std::string& error() const { return err_; }
    // The last token's flattened op stream of one rank and the interpreter's VA map, for per-op diagnosis.
    const std::vector<vm::VjVmOpDesc>& program(uint32_t rank) const { return prog_[rank]; }
    const vminterp::Memory& memory() const { return mem_; }
    // Called after every executed op with its flat index (leave empty in normal runs).
    std::function<void(uint32_t rank, size_t index, const vm::VjVmOpDesc&)> trace;

private:
    struct Range {
        uint32_t rank = 0;
        uint64_t va = 0, bytes = 0;
        bool weight = false;  // inside a weight allocation: never published back
    };

    bool map_once();
    void sync_in(uint32_t rank, uint64_t va, const void* src, uint64_t bytes);
    bool execute(std::string* why);
    bool run_one(uint32_t rank, const vm::VjVmOpDesc& op, size_t index, std::string* why);
    bool run_ar(const std::vector<vm::VjVmOpDesc>& ops_at, std::string* why);
    bool write_back(std::string* why);

    std::vector<RankState> st_;
    Workspace ws_;
    std::vector<Range> regs_;  // the merged, non-overlapping byte ranges mapped into the interpreter
    std::vector<Range> pub_;   // the engine's own allocations, published back to storage after every token
    std::vector<std::vector<uint64_t>> weight_iv_;  // per rank: flat (va, bytes) pairs of the weight allocations
    vminterp::Memory mem_;
    bool mapped_ = false;
    std::vector<std::vector<kfd::TokenLaunch>> launches_;
    std::vector<std::vector<uint8_t>> kernargs_;
    std::vector<std::vector<vm::VjVmOpDesc>> prog_;
    std::vector<uint64_t> io_va_;
    std::vector<bool> live_;
    uint32_t pending_ = 0;
    uint64_t scratch_ = 0;  // scratch VA for patched side descriptors
    Stats stats_;
    std::string err_;
};

}  // namespace vegajet::vmengine
