// SPDX-License-Identifier: AGPL-3.0-only
#include "core/vm_interp_backend.hpp"

#include "ops/kernels/vj_vm_ar.hpp"

#include <algorithm>
#include <cstring>
#include <exception>
#include <map>
#include <string>

namespace vegajet::vmengine {
namespace {

namespace vm = vegajet::vm;
namespace vminterp = vegajet::vminterp;

// A VA no allocator hands out, for the patched side descriptors (never read by the engine, never written back).
constexpr uint64_t kScratchVa = 0x00007F0000000000ull;
constexpr uint64_t kScratchBytes = 512;

std::string hex(uint64_t v) {
    char b[24];
    std::snprintf(b, sizeof b, "0x%llx", static_cast<unsigned long long>(v));
    return std::string(b);
}

bool in_alloc(const std::vector<uint64_t>& flat, uint64_t va, uint64_t bytes) {
    for (size_t i = 0; i + 1 < flat.size(); i += 2) {
        if (flat[i] == 0 || !flat[i + 1]) continue;
        if (va >= flat[i] && va + bytes <= flat[i] + flat[i + 1]) return true;
    }
    return false;
}

}  // namespace

InterpBackend::InterpBackend(uint32_t ranks, uint64_t arena_bytes)
    : MockBackend(ranks, arena_bytes, std::function<int32_t(const std::vector<int32_t>&)>()) {
    launches_.resize(ranks);
    kernargs_.resize(ranks);
    prog_.resize(ranks);
    io_va_.assign(ranks, 0);
    live_.assign(ranks, false);
    weight_iv_.resize(ranks);
}

void InterpBackend::attach(const std::vector<RankState>& st, const Workspace& ws) {
    st_ = st;
    ws_ = ws;
    weight_iv_.assign(st_.size(), {});
    for (size_t r = 0; r < st_.size(); ++r)
        for (const auto& w : st_[r].weights) {
            if (!w.va || !w.bytes) continue;
            weight_iv_[r].push_back(w.va);
            weight_iv_[r].push_back(w.bytes);
            if (w.scale_va) {
                weight_iv_[r].push_back(w.scale_va);
                weight_iv_[r].push_back(w.bytes);
            }
        }
}

bool InterpBackend::map_once() {
    if (mapped_) return true;
    if (st_.size() != ranks()) {
        err_ = "attach() was not given one RankState per backend rank";
        return false;
    }
    // Candidate byte ranges of one rank: every upload that landed in MockBackend's storage, the value arena, the
    // activation scratch, the IO block and the per-sequence state. The engine hands the same bytes out under several
    // names - RankState::x_va / res_va / logits_va are offsets inside RankState::values, and a state buffer can sit
    // inside another allocation - so the candidates are merged into maximal non-overlapping intervals and each
    // interval is mapped exactly once.
    for (uint32_t r = 0; r < ranks(); ++r) {
        const RankState& s = st_[r];
        std::vector<std::pair<uint64_t, uint64_t>> own;  // the rank's own allocations, [begin, end)
        for (const auto& [va, buf] : state()[r].mem) own.emplace_back(va, va + buf.size());
        if (s.values && s.values_bytes) own.emplace_back(s.values, s.values + s.values_bytes);
        if (s.act && ws_.act_bytes) own.emplace_back(s.act, s.act + ws_.act_bytes);
        if (s.io) own.emplace_back(s.io, s.io + sizeof(IoBlock));
        for (const auto& b : s.state)
            if (b.va && b.bytes) own.emplace_back(b.va, b.va + b.bytes);
        std::vector<std::pair<uint64_t, uint64_t>> iv = own;
        std::sort(iv.begin(), iv.end());
        size_t k = 0;
        for (size_t i = 0; i < iv.size(); ++i) {
            if (k && iv[i].first <= iv[k - 1].second)  // overlaps or touches the previous interval
                iv[k - 1].second = std::max(iv[k - 1].second, iv[i].second);
            else
                iv[k++] = iv[i];
        }
        iv.resize(k);
        for (const auto& [b, e] : iv) {
            try {
                mem_.add_region(b, e - b);
            } catch (const std::exception& ex) {
                err_ = "interpreter map of " + hex(b) + ": " + ex.what();
                return false;
            }
            regs_.push_back(Range{r, b, e - b, false});
        }
        // the bytes uploaded before the first token (weights, programs, side descriptors) into the fresh map
        for (const auto& [va, buf] : state()[r].mem)
            if (!buf.empty()) std::memcpy(mem_.raw(va, buf.size()), buf.data(), buf.size());
        // Published back after every token: the candidates, not the merged intervals, so MockBackend::upload
        // updates an existing key in place instead of growing one that overlaps its neighbours.
        for (const auto& [b, e] : own) pub_.push_back(Range{r, b, e - b, in_alloc(weight_iv_[r], b, e - b)});
    }
    // scratch: weight=true so it is never published
    try {
        mem_.add_region(kScratchVa, kScratchBytes);
    } catch (const std::exception& ex) {
        err_ = std::string("interpreter scratch: ") + ex.what();
        return false;
    }
    pub_.push_back(Range{0, kScratchVa, kScratchBytes, true});
    scratch_ = kScratchVa;
    mapped_ = true;
    return true;
}

void InterpBackend::sync_in(uint32_t rank, uint64_t va, const void* src, uint64_t bytes) {
    (void)rank;
    if (!bytes) return;
    if (mem_.contains(va, bytes)) {
        std::memcpy(mem_.raw(va, bytes), src, bytes);
        return;
    }
    try {
        mem_.add_region(va, bytes);
    } catch (const std::exception& e) {
        if (err_.empty()) err_ = std::string("interpreter map after upload: ") + e.what() + " (VA " + hex(va) + ")";
        return;
    }
    std::memcpy(mem_.raw(va, bytes), src, bytes);
    regs_.push_back(Range{rank, va, bytes, false});
    pub_.push_back(Range{rank, va, bytes, false});
}

bool InterpBackend::upload(uint32_t rank, uint64_t va, const void* src, size_t bytes, std::string* why) {
    if (!MockBackend::upload(rank, va, src, bytes, why)) return false;
    if (mapped_) sync_in(rank, va, src, bytes);
    return true;
}

bool InterpBackend::submit_token(uint32_t rank, const std::vector<kfd::TokenLaunch>& launches,
                                 const std::vector<uint8_t>& kernargs, std::string* why) {
    const auto fail = [why](std::string m) {
        if (why) *why = std::move(m);
        return false;
    };
    if (rank >= ranks()) return fail("submit_token: bad rank " + std::to_string(rank));
    if (launches.empty()) return fail("submit_token: no launches");
    for (const auto& l : launches)  // vj_kda / vj_ling_* standalone dispatches have no CPU interpretation
        if (l.direct_kernarg) return fail("submit_token: the interpreter cannot run a standalone (non-bytecode) launch");
    if (kernargs.size() != launches.size() * kKernargBytes)
        return fail("submit_token: kernarg block is " + std::to_string(kernargs.size()) + " B for " +
                    std::to_string(launches.size()) + " launches");
    launches_[rank] = launches;
    kernargs_[rank] = kernargs;
    // The head launch's status pointer names this rank's IO block; the engine reads the whole block back after the
    // token, so publish all 64 bytes (token / position as the engine wrote them, no status).
    uint64_t st = 0;
    std::memcpy(&st, kernargs.data() + 16, 8);
    io_va_[rank] = st - offsetof(IoBlock, status);
    IoBlock io;
    if (read(rank, io_va_[rank], &io, 8)) {  // the per-token {token, position} upload is 8 B
        io.next = -1;
        io.status = 0;
        std::memset(io.reserved, 0, sizeof io.reserved);
        std::vector<uint8_t> bytes(sizeof io);
        std::memcpy(bytes.data(), &io, sizeof io);
        if (!MockBackend::upload(rank, io_va_[rank], bytes.data(), bytes.size(), why)) return false;
        if (mapped_) sync_in(rank, io_va_[rank], bytes.data(), bytes.size());
    } else {
        return fail("submit_token: rank " + std::to_string(rank) + " has no IO block at " + hex(io_va_[rank]));
    }
    live_[rank] = true;
    ++pending_;
    return true;
}

bool InterpBackend::wait(uint32_t rank, std::string* why) {
    if (rank >= ranks()) {
        if (why) *why = "wait: bad rank " + std::to_string(rank);
        return false;
    }
    if (!live_[rank]) return true;            // this rank has no token in flight
    if (pending_ < ranks()) return true;      // not the last rank of the token yet
    std::string e;
    const bool ok = execute(&e);
    pending_ = 0;
    std::fill(live_.begin(), live_.end(), false);
    if (!ok) {
        err_ = e;
        if (why) *why = e;
        return false;
    }
    ++stats_.tokens;
    return true;
}

bool InterpBackend::execute(std::string* why) {
    if (!map_once()) {
        if (why) *why = err_;
        return false;
    }
    const uint32_t n = ranks();
    std::vector<std::vector<vm::VjVmOpDesc>> ops(n);
    for (uint32_t r = 0; r < n; ++r) {
        prog_[r].clear();
        for (size_t i = 0; i < launches_[r].size(); ++i) {
            const uint8_t* ka = kernargs_[r].data() + i * kKernargBytes;
            uint64_t prog_va = 0;
            uint32_t n_ops = 0;
            std::memcpy(&prog_va, ka, 8);
            std::memcpy(&n_ops, ka + 8, 4);
            if (!prog_va && !n_ops) continue;
            const auto* p = mem_.ptr<vm::VjVmOpDesc>(prog_va, n_ops);
            prog_[r].insert(prog_[r].end(), p, p + n_ops);
        }
        ops[r] = prog_[r];
        if (r && ops[r].size() != ops[0].size()) {
            if (why)
                *why = "rank " + std::to_string(r) + " runs " + std::to_string(ops[r].size()) +
                       " ops, rank 0 runs " + std::to_string(ops[0].size());
            return false;
        }
    }
    const size_t n_launch = launches_[0].size();
    stats_.launches += n_launch;
    // flattened offset of each launch inside each rank's program (the op counts can differ per rank)
    std::vector<std::vector<size_t>> loff(n, std::vector<size_t>(n_launch, 0));
    for (uint32_t r = 0; r < n; ++r) {
        size_t acc = 0;
        for (size_t i = 0; i < n_launch; ++i) {
            loff[r][i] = acc;
            uint32_t c = 0;
            std::memcpy(&c, kernargs_[r].data() + i * kKernargBytes + 8, 4);
            acc += c;
        }
    }
    // lockstep: launch by launch, op by op, then every rank's copy of the next op (an AllReduce needs all ranks)
    for (size_t i = 0; i < n_launch; ++i) {
        uint32_t count = 0;
        std::memcpy(&count, kernargs_[0].data() + i * kKernargBytes + 8, 4);
        for (size_t j = 0; j < count; ++j) {
            std::vector<vm::VjVmOpDesc> at_j(n);
            bool all_ar = true;
            for (uint32_t r = 0; r < n; ++r) {
                at_j[r] = ops[r][loff[r][i] + j];
                all_ar = all_ar && at_j[r].opcode == vm::ArTile;
            }
            const size_t index = loff[0][i] + j;
            if (all_ar) {
                if (!run_ar(at_j, why)) return false;
                ++stats_.ar_ops;
                for (uint32_t r = 0; r < n; ++r)
                    if (trace) trace(r, index, at_j[r]);
                continue;
            }
            for (uint32_t r = 0; r < n; ++r) {
                if (!run_one(r, at_j[r], index, why)) return false;
                if (trace) trace(r, index, at_j[r]);
            }
        }
    }
    if (!write_back(why)) return false;
    return true;
}

bool InterpBackend::run_one(uint32_t rank, const vm::VjVmOpDesc& op, size_t index, std::string* why) {
    const auto fail = [&](const std::string& m) {
        if (why)
            *why = "rank " + std::to_string(rank) + " op " + std::to_string(index) + " (" +
                   vminterp::opcode_name(op.opcode) + ", VA " + hex(op.ptr0) + ", rows " + std::to_string(op.rows) +
                   " cols " + std::to_string(op.cols) + "): " + m;
        return false;
    };
    if (op.opcode == vm::GridBarrier) return true;  // sequential execution already orders everything
    try {
        // expert-indexed GEMVs and TP-offset flash heads (VjVmFlashDesc::reserved) are executed by core/vm_interp
        // itself, exactly as the kernel does; the backend only orders ops and performs the cross-rank ArTile
        std::string step;
        static_assert(offsetof(IoBlock, reserved) + 11 * sizeof(uint32_t) == offsetof(IoBlock, next) + 52);
        const bool ok = op.opcode == vm::ReduceArgmax
                            ? vminterp::run_token_argmax(mem_, op, io_va_.at(rank) + offsetof(IoBlock, next), &step)
                            : vminterp::run_op(mem_, op, &step);
        if (ok) {
            ++stats_.ops;
            return true;
        }
        return fail(step);
    } catch (const std::exception& e) {
        return fail(std::string("interpreter threw: ") + e.what());
    }
}

bool InterpBackend::run_ar(const std::vector<vm::VjVmOpDesc>& ops_at, std::string* why) {
    const uint32_t n = ranks();
    std::vector<vmar::ArTileDesc> d(n);
    for (uint32_t r = 0; r < n; ++r) {
        try {
            d[r] = *mem_.ptr<vmar::ArTileDesc>(ops_at[r].ptr0);
        } catch (const std::exception& e) {
            if (why)
                *why = "ArTile descriptor of rank " + std::to_string(r) + " at " + hex(ops_at[r].ptr0) +
                       ": " + e.what();
            return false;
        }
    }
    const uint32_t rows = d[0].rows;
    for (uint32_t r = 0; r < n; ++r)
        if (d[r].rows != rows || d[r].n != n) {
            if (why)
                *why = "ArTile rank " + std::to_string(r) + " has rows " + std::to_string(d[r].rows) + " / n " +
                       std::to_string(d[r].n) + ", rank 0 has " + std::to_string(rows) + " / " + std::to_string(n);
            return false;
        }
    try {
        std::vector<float> sum(rows);
        for (uint32_t i = 0; i < rows; ++i) {
            float s = 0.0f;
            for (uint32_t r = 0; r < n; ++r) s += mem_.ptr<float>(d[r].partial, rows)[i];
            sum[i] = s;
        }
        for (uint32_t r = 0; r < n; ++r) {
            float* out = mem_.ptr<float>(d[r].out, rows);
            for (uint32_t i = 0; i < rows; ++i) out[i] = sum[i];
        }
    } catch (const std::exception& e) {
        if (why) *why = std::string("ArTile: ") + e.what();
        return false;
    }
    return true;
}

bool InterpBackend::write_back(std::string* why) {
    for (const Range& reg : pub_) {
        if (reg.weight || !reg.bytes) continue;
        const uint8_t* p = nullptr;
        try {
            p = mem_.raw(reg.va, reg.bytes);
        } catch (const std::exception&) {
            continue;
        }
        if (!MockBackend::upload(reg.rank, reg.va, p, reg.bytes, why)) return false;
    }
    return true;
}

}  // namespace vegajet::vmengine
