// SPDX-License-Identifier: AGPL-3.0-only
// Offline only. Run in separate processes with VJ_DS41_GPU_KAPATCH=0 and =1.
#include "core/kfd_aql.hpp"
#include "core/ds41_async_cpu_spec.hpp"
#ifdef NDEBUG
#error "test_ds41_kapatch_contract must be built with assertions enabled"
#endif
#include <array>
#include <cassert>
#include <cstdio>

// Execute the actual lane-zero HIP control flow with ordinary host pointers.
// This models stores, not CP publication, device math, or memory ordering.
#define VJ_KAPATCH_CPU_TEST
#define __device__
#define __forceinline__ inline
#define __global__
#define __launch_bounds__(...)
static struct { unsigned x, y; } blockIdx{}, threadIdx{};
static float __uint_as_float(uint32_t bits) {
    float f;
    std::memcpy(&f, &bits, sizeof f);
    return f;
}
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wattributes"
#include "ops/kernels/vj_ds41_kapatch.hip"
#pragma GCC diagnostic pop
#undef __device__
#undef __forceinline__
#undef __global__
#undef __launch_bounds__
#undef VJ_KAPATCH_CPU_TEST

using namespace vegajet::kapatch;
using namespace vegajet::kfd;
using Outcome = KapatchOutcome;

static void stores() {
    alignas(64) std::array<uint32_t, 128> mem{};
    mem.fill(0xababababu);
    mem[0] = 7; mem[1] = 9;
    const auto pristine = mem;
    const uint64_t base = reinterpret_cast<uintptr_t>(mem.data());
    KapatchArgs a{};
    a.readback_va = base;
    a.verify_pkt_va = base + 64;
    a.verify_kernarg_va = base + 128;
    a.verify_kernarg_bytes = 16;
    a.tok_buf_va = base + 144;
    a.status_va = base + 168;
    a.noop_kernel_object = base + 256;
    a.expected_anchor = 7; a.epoch = 22;
    a.slots = 5; a.vocab_size = 100;
    a.k_min = a.k_max = 1; a.baked_verify_m = 2;
    a.wg_x = 64; a.patched_grid_x = 128;
    a.ka_tok_ptr_off = 8; a.valid_header = 0x0b02;
    a.flags = 0xff;
    alignas(64) uint8_t pkt[64]{}, ka[16]{};
    uint32_t tok[6]{};
    auto reference = [&](const KapatchArgs& x) {
        return patch_verify_packet_cpu_ref(x, mem.data(), pkt, ka, tok, sizeof ka);
    };
    auto reject = [&](KapatchArgs x) {
        assert(!is_valid_kapatch_params(x));
        const auto st = reference(x);
        assert(st.status == kStatusBadParam && !st.patched_mask);
        vj_ds41_kapatch(x);
        assert(mem == pristine); // including aliased error status and mismatch KD
        for (auto v : pkt) assert(!v);
        for (auto v : ka) assert(!v);
        for (auto v : tok) assert(!v);
    };
    KapatchArgs audit{};
    audit.flags = kFlagPatchKernargM | kFlagPatchPktHeader;
    audit.slots = 5; audit.k_min = audit.k_max = 1; audit.baked_verify_m = 2;
    audit.readback_va = 0x1000; audit.status_va = audit.verify_pkt_va = 0x2000;
    audit.verify_kernarg_va = 0x4000; audit.verify_kernarg_bytes = 16; audit.valid_header = 0x0b02;
    reject(audit);
    auto x = a; x.status_va = x.verify_pkt_va; reject(x);
    x = a; x.status_va = base + 40; reject(x);
    x = a; x.status_va = base + 136; reject(x);
    x = a; x.status_va = base + 160; reject(x);
    x = a; x.status_va = base + 256; reject(x);
    x = a; x.verify_kernarg_va = base + 120; reject(x);
    x = a; x.tok_buf_va = base + 124; reject(x);
    x = a; x.tok_buf_va = base + 140; reject(x);
    x = a; x.verify_pkt_va = base; reject(x);
    x = a; x.verify_kernarg_va = base + 40; reject(x);
    x = a; x.tok_buf_va = base + 40; reject(x);
    x = a; x.status_va = UINT64_MAX - 7; reject(x);
    x = a; x.ka_m_off = UINT32_MAX - 3; reject(x);
    x = a; x.verify_kernarg_bytes = 0; reject(x);
    x = a; x.valid_header = 0; reject(x);
    x = a; x.flags = kFlagCheckAnchor | kFlagWriteTokBuf; x.baked_verify_m = 0; reject(x);
    x = a; x.status_va = base + 64; x.expected_anchor = 6; reject(x);
    assert(patch_verify_packet_cpu_ref(a, mem.data(), pkt, pkt + 8, tok, 16).status == kStatusBadParam);
    assert(patch_verify_packet_cpu_ref(a, mem.data(), pkt, ka, tok, 12).status == kStatusBadParam);
    for (unsigned mode = 0; mode < 4; ++mode) {
        mem = pristine;
        std::memset(pkt, 0xab, sizeof pkt); std::memset(ka, 0xab, sizeof ka); std::memset(tok, 0xab, sizeof tok);
        x = a;
        if (mode == 1) x.expected_anchor++;
        if (mode == 2) x.baked_verify_m++;
        if (mode == 3) mem[1] = x.vocab_size;
        auto st = reference(x);
        assert(st.status == (mode == 0 ? kStatusPatched : mode == 1 ? kStatusAnchorMismatch :
                            mode == 2 ? kStatusWidthMismatch : kStatusInvalidToken));
        assert(st.patched_mask == (mode ? kPatchedMismatchNoop : 0x3fu));
        vj_ds41_kapatch(x);
        assert(!std::memcmp(mem.data()+42, &st, sizeof st));
        assert(!std::memcmp(mem.data()+16, pkt, sizeof pkt));
        assert(!std::memcmp(mem.data()+32, ka, sizeof ka));
        assert(!std::memcmp(mem.data()+36, tok, sizeof tok));
    }
}

struct Rank {
    uint64_t dspark_readback_va{}, dspark_did0_va{}, ds41_kapatch_ko = 0x1000;
    uint64_t ds41_kapatch_status_va{}, ds41_kapatch_tok_va{};
    uint32_t ds41_kapatch_epoch{}, ds41_kapatch_rank = 2;
    std::vector<uint64_t> dspark_ids, dspark_confidence;
};
struct DeviceMock {
    LoadedKernel kernel{};
    enum Fault { None, Decline, Submit, Wait, Status, Tokens, Epoch, Mask, Width, Hit, Corrupt, Skip } fault = None;
    unsigned submits{}, waits{}, reads{};
    bool poisoned{};
    KapatchArgs last{};
    const LoadedKernel* get_kernel(uint32_t rank, const char* name) {
        assert(rank == 2 && !std::strcmp(name,"vj_ds41_kapatch"));
        return &kernel;
    }
    void quarantine_uncertain_submission() { poisoned = true; }
    PrebakedStatus submit_proposal_prebaked(uint32_t rank, const std::vector<AqlPrebakedDispatch>& ds,
                                           std::string*, bool publish, bool*, uint64_t key) {
        assert(rank == 2 && ds.size() == 1 && key && publish);
        const auto& d = ds.front();
        assert(d.kernel == &kernel && d.barrier && d.rank_local && d.grid_x == 64 && d.block_x == 64);
        assert(d.kernarg_bytes == sizeof last);
        std::memcpy(&last, d.kernargs, sizeof last);
        assert(last.flags == 0x81 && !last.baked_verify_m && !last.verify_pkt_va && !last.verify_kernarg_va);
        assert(last.k_min == last.k_max && last.slots == 5 && last.epoch);
        ++submits;
        if (fault == Decline) return PrebakedStatus::Fallback;
        if (fault == Submit) return PrebakedStatus::Error;
        if (fault != Skip) vj_ds41_kapatch(last);
        return PrebakedStatus::Submitted;
    }
    bool wait_idle(uint32_t rank) { assert(rank == 2); ++waits; return fault != Wait; }
    bool download_from_vram(uint32_t rank, void* dst, uint64_t src, size_t n) {
        assert(rank == 2 && waits);
        ++reads;
        std::memcpy(dst, reinterpret_cast<const void*>(src), n);
        if (src == last.status_va) {
            assert(n == sizeof(KapatchStatus));
            auto& st = *static_cast<KapatchStatus*>(dst);
            if (fault == Epoch) --st.epoch;
            if (fault == Mask) st.patched_mask |= kPatchedPktHeader;
            if (fault == Width) ++st.verify_m;
            if (fault == Hit) st.status = kStatusPatched;
            return fault != Status;
        }
        assert(src == last.tok_buf_va && n == (last.k_max+1)*4);
        if (fault == Corrupt) static_cast<uint32_t*>(dst)[last.k_max] ^= 1;
        return fault != Tokens;
    }
};

static void diagnostic(bool enabled) {
    Rank st;
    DeviceMock d;
    alignas(64) uint32_t packed[11]{7,1,2,3,4,5}, status[8]{}, tokens[6]{};
    st.dspark_did0_va = st.dspark_readback_va = reinterpret_cast<uintptr_t>(packed);
    st.ds41_kapatch_status_va = reinterpret_cast<uintptr_t>(status);
    st.ds41_kapatch_tok_va = reinterpret_cast<uintptr_t>(tokens);
    for (unsigned j = 1; j <= 5; ++j) {
        st.dspark_ids.push_back(st.dspark_readback_va + 4*j);
        st.dspark_confidence.push_back(st.dspark_readback_va + 4*(5+j));
    }
    d.kernel.kd_gpu_va = st.ds41_kapatch_ko; d.kernel.kernarg_size = sizeof(KapatchArgs);
    std::string why;
    auto run = [&](uint32_t k = 5, size_t words = 6, bool tree = false, bool round = false) {
        return diagnostic_kapatch_prebaked(&d, 2, st, 7, k, 100, packed, words, tree, round, &why);
    };
    if (!enabled) { assert(run() == Outcome::Ineligible && !d.submits); return; }
    const auto good = st;
    assert(diagnostic_scratch(st.dspark_readback_va, st.ds41_kapatch_status_va, st.ds41_kapatch_tok_va,
                              st.ds41_kapatch_ko));
    st.ds41_kapatch_status_va = st.ds41_kapatch_ko; assert(run() == Outcome::Ineligible); st = good;
    d.kernel.kernarg_size--; assert(run() == Outcome::Ineligible); d.kernel.kernarg_size++;
    st.ds41_kapatch_rank = 1; assert(run() == Outcome::Ineligible); st = good;
    st.dspark_ids[4] += 4; assert(run() == Outcome::Ineligible); st = good;
    st.dspark_confidence.pop_back(); assert(run() == Outcome::Ineligible); st = good;
    st.ds41_kapatch_epoch = UINT32_MAX; assert(run() == Outcome::Ineligible); st = good;
    st.ds41_kapatch_status_va = st.ds41_kapatch_tok_va + 16; assert(run() == Outcome::Ineligible); st = good;
    st.ds41_kapatch_tok_va = st.dspark_readback_va + 40; assert(run() == Outcome::Ineligible); st = good;
    st.ds41_kapatch_ko++; assert(run() == Outcome::Ineligible); st = good;
    assert(run(0) == Outcome::Ineligible && run(6) == Outcome::Ineligible && run(5,5) == Outcome::Ineligible);
    assert(run(5,6,true) == Outcome::Ineligible && run(5,6,false,true) == Outcome::Ineligible);
    packed[0]++; assert(run() == Outcome::Ineligible); packed[0]--;
    packed[5] = 100; assert(run() == Outcome::Ineligible); packed[5] = 5;
    assert(!d.submits);
    for (unsigned k = 1; k <= 5; ++k) {
        assert(run(k) == Outcome::TokensValidated && st.ds41_kapatch_epoch == k);
        for (unsigned j = 0; j <= k; ++j) assert(tokens[j] == packed[j]);
    }
    assert(d.submits == 5 && d.waits == 5 && d.reads == 10);
    for (auto f : {d.Skip,d.Epoch,d.Mask,d.Width,d.Hit,d.Corrupt}) {
        d.fault = f; assert(run() == Outcome::Miss && !d.poisoned);
    }
    const auto waits = d.waits;
    d.fault = d.Decline; assert(run() == Outcome::Ineligible && d.waits == waits && !d.poisoned);
    for (auto f : {d.Submit,d.Wait,d.Status,d.Tokens}) {
        d.fault = f; d.poisoned = false; why.clear();
        assert(run() == Outcome::TransportError && d.poisoned && !why.empty());
    }
}

// Model the group transaction, including ring wrap and the actual deferred-header
// publisher. The draft writes the packed IDs only AFTER every doorbell rings.
struct RingDevice {
    struct Lane {
        alignas(64) uint32_t packed[11]{}, tokens[6]{}, x[24]{}, hc[48]{}, res[24]{}, pm[24]{};
        KapatchStatus status{};
        AqlDispatchPacket ring[8]{};
        alignas(64) unsigned char slots[4][1024]{};
        KfdAqlQueue q{};
        uint64_t wp = 6, bell = 5;
        Lane() {
            q.ring_buf.va = uintptr_t(ring); q.ring_buf.host_ptr = ring;
            q.kernarg_va = uintptr_t(slots); q.ring_packets = 8; q.deferred_hdr.resize(8);
            q.deferred_begin = q.next_write_idx = wp;
            q.write_ptr = &wp; q.doorbell = &bell;
        }
    } lane[3];
    LoadedKernel gate{}, retire{}, verify{}, noop{};
    uint16_t table[64]{};
    unsigned staged{}, bells{}, hits{}, misses{};
    bool missing{};
    RingDevice() {
        gate.kd_gpu_va = 0x1000; retire.kd_gpu_va = 0x1040; verify.kd_gpu_va = 0x1080; noop.kd_gpu_va = 0x10c0;
        gate.kernarg_size = retire.kernarg_size = sizeof(KapatchArgs);
        verify.kernarg_size = noop.kernarg_size = sizeof(VerifySeed);
        for (unsigned i = 0; i < 64; ++i) table[i] = uint16_t(0x3f00 + i);
    }
    const LoadedKernel* get_kernel(uint32_t rank, const char* name) {
        if (missing && rank == 2) return nullptr;
        if (!std::strcmp(name, "vj_ds41_kapatch")) return &gate;
        if (!std::strcmp(name, "vj_ds41_kapatch_retire")) return &retire;
        if (!std::strcmp(name, "vj_ds41_kapatch_noop")) return &noop;
        assert(!std::strcmp(name, "vj_ds41_kapatch_verify")); return &verify;
    }
    uint64_t next_ring_packet_va(unsigned r, unsigned off) {
        return aql_ring_slot_gpu_va(lane[r].q, lane[r].q.next_write_idx + off);
    }
    uint64_t kernarg_slot_va(unsigned r, unsigned slot) { return uintptr_t(lane[r].slots[slot]); }
    bool stage_kapatch_chain(unsigned r, const std::vector<AqlPrebakedDispatch>& specs) {
        assert(specs.size() == 4 && !bells && specs[1].kernel == &gate && specs[2].kernel == &retire);
        auto& l = lane[r]; auto& q = l.q;
        AqlPrebakedState image;
        for (unsigned i = 0; i < specs.size(); ++i) {
            const auto& d = specs[i];
            const auto slot = q.next_write_idx++ % 8;
            auto& p = l.ring[slot]; p.header = kPacketTypeInvalid;
            p.kernarg_address = kernarg_slot_va(r, i); image.slot_va.push_back(p.kernarg_address);
            p.kernel_object = d.kernel->kd_gpu_va; p.grid_size_y = d.grid_y;
            if (i) std::memcpy(l.slots[i], d.kernargs, d.kernarg_bytes);
            q.deferred_hdr[slot] = build_verify_patch_header();
        }
        q.deferred_hdr[q.next_write_idx++ % 8] = prebaked_completion_header();
        ++staged;
        return park_kapatch_target(q, 9, image, specs.size());
    }
    template<class Stage>
    bool submit_group(const uint32_t* ids, size_t n, size_t count, Stage stage, bool prebaked) {
        assert(n == 3 && count == 4 && prebaked);
        for (unsigned t = 0; t < n; ++t) assert(stage(t));
        for (unsigned t = 0; t < n; ++t) {
            auto& l = lane[ids[t]];
            assert(staged == 3 && aql_publish_packets(l.q)); ++bells;
            assert(l.wp == 11 && l.bell == 10 && l.ring[1].header == kPacketTypeInvalid);
            assert(l.ring[6].header == build_verify_patch_header() && l.ring[7].header == 0x1502 &&
                   l.ring[0].header == 0x1502 && l.ring[2].header == prebaked_completion_header());
        }
        return true;
    }
    void execute(unsigned r, bool reject) {
        auto& l = lane[r];
        assert(bells == 3 && !l.packed[0]);
        for (unsigned j = 0; j < 6; ++j) l.packed[j] = 7 + j;
        // p=.5: .5, .25, .125. At .2 survival keep two, not five.
        if (reject) l.packed[6] = 0xc1200000u;
        KapatchArgs a{}; std::memcpy(&a, l.slots[1], sizeof a);
        auto& p = l.ring[1];
        assert(a.flags == kChainFlags && a.verify_pkt_va == uintptr_t(&p) && a.verify_kernarg_va == p.kernarg_address);
        assert(a.k_min == 1 && a.k_max == 5 && a.surv_min == .2f && a.baked_verify_m == 3 && p.grid_size_y == 3);
        vj_ds41_kapatch(a);
        VerifySeed v{}; std::memcpy(&v, l.slots[3], sizeof v);
        if (reject) {
            assert(p.header == kPacketTypeInvalid && p.kernel_object == noop.kd_gpu_va && !v.M && !v.tokens);
            assert(l.status.status == kStatusWidthMismatch && l.status.patched_mask == kPatchedMismatchNoop);
        } else {
            assert(p.header == a.valid_header && p.kernel_object == verify.kd_gpu_va);
            assert(v.M == 3 && v.tokens == uintptr_t(l.tokens) && l.status.status == kStatusPatched);
        }
        std::memcpy(&a, l.slots[2], sizeof a); vj_ds41_kapatch_retire(a);
        assert(p.header == a.valid_header);
        if (reject) { vj_ds41_kapatch_noop(v); ++misses; return; }
        for (blockIdx.y = 0; blockIdx.y < 3; ++blockIdx.y) for (threadIdx.x = 0; threadIdx.x < 256; ++threadIdx.x)
            vj_ds41_kapatch_verify(v);
        blockIdx.y = threadIdx.x = 0;
        assert(l.status.status == kStatusConsumed && l.status.epoch == v.epoch);
        for (unsigned m = 0; m < 3; ++m) for (unsigned c = 0; c < 4; ++c) {
            const uint32_t ref = uint32_t(table[(7 + m) * 4 + c]) << 16;
            assert(l.x[m*4+c] == ref && l.hc[m*8+c] == ref && l.hc[m*8+4+c] == ref);
            assert(!l.res[m*4+c] && l.pm[m*4+c] == (c ? 0u : 0x3f800000u));
        }
        ++hits;
    }
};

// VEGAJET_DSPARK_P_MIN=0.125000001 rounds down to .125 in float.
// A baked M=4 must miss above the boundary and publish at equality.
static void confidence_boundary(double threshold, uint32_t expected_k, float logit = 0.0f) {
    RingDevice dev;
    auto& l = dev.lane[0];
    for (unsigned j = 0; j < 6; ++j) l.packed[j] = 7 + j;
    for (unsigned j = 6; j < 11; ++j) std::memcpy(&l.packed[j], &logit, sizeof logit);
    auto& p = l.ring[1];
    p.header = kPacketTypeInvalid;
    p.kernel_object = dev.verify.kd_gpu_va;
    VerifySeed seed{};
    KapatchArgs a{};
    a.flags = kChainFlags; a.epoch = 1; a.slots = 5; a.vocab_size = 16;
    a.expected_anchor = 7; a.k_min = 2; a.k_max = 5; a.baked_verify_m = 4;
    a.surv_min = threshold;
    a.readback_va = uintptr_t(l.packed); a.status_va = uintptr_t(&l.status);
    a.tok_buf_va = uintptr_t(l.tokens); a.verify_pkt_va = uintptr_t(&p);
    a.verify_kernarg_va = uintptr_t(&seed); a.verify_kernarg_bytes = sizeof seed;
    a.ka_m_off = verify_m_offset; a.ka_tok_ptr_off = verify_tok_ptr_offset;
    a.valid_header = 0x1502; a.noop_kernel_object = dev.noop.kd_gpu_va;
    vj_ds41_kapatch(a);
    assert(l.status.kept == expected_k && l.status.verify_m == expected_k + 1);
    if (expected_k == 2) {
        assert(p.header == kPacketTypeInvalid && p.kernel_object == dev.noop.kd_gpu_va);
        assert(l.status.status == kStatusWidthMismatch && !seed.M && !seed.tokens && !l.tokens[0]);
    } else {
        assert(expected_k == 3 && p.header == a.valid_header && p.kernel_object == dev.verify.kd_gpu_va);
        assert(l.status.status == kStatusPatched && seed.M == 4 && seed.tokens == uintptr_t(l.tokens));
    }
}

static void handoff(bool enabled, unsigned reject_mask) {
    RingDevice dev;
    KapatchChain chain;
    std::vector<Rank> st(3);
    const std::vector<uint32_t> ids{0,1,2};
    for (unsigned r : ids) {
        auto& l = dev.lane[r]; auto& s = st[r];
        s.ds41_kapatch_rank = r; s.dspark_did0_va = s.dspark_readback_va = uintptr_t(l.packed);
        s.ds41_kapatch_status_va = uintptr_t(&l.status); s.ds41_kapatch_tok_va = uintptr_t(l.tokens);
        for (unsigned j = 1; j <= 5; ++j) {
            s.dspark_ids.push_back(uintptr_t(l.packed+j)); s.dspark_confidence.push_back(uintptr_t(l.packed+5+j));
        }
        KapatchChain::Rank b{}; b.grid_x = 256;
        b.seed = {0, uintptr_t(dev.table), 0, uintptr_t(l.x), uintptr_t(l.res), uintptr_t(l.hc), uintptr_t(l.pm),
                  0,0,4,2,0,3};
        b.gate.expected_anchor = 7; b.gate.vocab_size = 16; b.gate.k_min = 1; b.gate.k_max = 5; b.gate.surv_min = .2f;
        chain.ranks.push_back(b);
    }
    auto submit = [&]() {
        std::vector<std::vector<AqlPrebakedDispatch>> specs(3);
        for (auto& rank : specs) { rank.resize(1); rank.front().kernel = &dev.gate; }
        return dispatch_kapatch_prebaked(&dev, ids, st, chain, specs);
    };
    dev.missing = true; assert(!submit() && !dev.staged); dev.missing = false;
    if (!enabled) { assert(!submit() && !dev.bells); return; }
    auto& seed = chain.ranks.back().seed;
    const auto saved = seed;
    seed.x = seed.table; assert(!submit() && !dev.staged); seed = saved;
    seed.res = seed.table + sizeof dev.table - 4; assert(!submit() && !dev.staged); seed = saved;
    seed.table = st.back().ds41_kapatch_tok_va; assert(!submit() && !dev.staged); seed = saved;
    seed.table = UINT64_MAX - 63; assert(!submit() && !dev.staged); seed = saved;
    // Table exceeds 4 GiB; an overlap above the low 32 bits must still fail.
    chain.ranks.back().gate.vocab_size = (1u << 29) + 16;
    seed.table = 0x100000000ull; seed.x = 0x200000040ull;
    assert(!submit() && !dev.staged); seed = saved;
    chain.ranks.back().gate.vocab_size = 16;
    seed.x = st.back().ds41_kapatch_status_va; assert(!submit() && !dev.bells); seed = saved;
    seed.baked_m++; assert(!submit() && !dev.bells); seed = saved;
    st.back().ds41_kapatch_epoch = UINT32_MAX; assert(!submit() && !dev.bells); st.back().ds41_kapatch_epoch = 0;
    assert(submit() && !chain.consumed);
    for (unsigned r : ids) dev.execute(r, (reject_mask >> r) & 1);
    auto collect = [&]() {
        for (auto& b : chain.ranks) {
            std::memcpy(&b.completion, reinterpret_cast<const void*>(b.gate.status_va), sizeof b.completion);
            std::memcpy(b.result, reinterpret_cast<const void*>(b.gate.tok_buf_va), sizeof b.result);
        }
        collect_kapatch(chain);
        return chain.submitted;
    };
    assert(collect() && chain.consumed == !reject_mask && dev.hits + dev.misses == 3);
    int32_t ids_out[] = {7, 8, 9};
    assert(chain.matches(ids_out, 3, 3) == !reject_mask);
    if (reject_mask) return;
    assert(!chain.matches(ids_out, 2, 3) && !chain.matches(ids_out, 3, 2));
    ++ids_out[2]; assert(!chain.matches(ids_out, 3, 3));
    auto& l = dev.lane[2];
    --l.status.epoch; assert(collect() && !chain.consumed); ++l.status.epoch;
    l.status.patched_mask ^= kPatchedPktHeader; assert(collect() && !chain.consumed); l.status.patched_mask ^= kPatchedPktHeader;
    l.tokens[1]++; assert(collect() && !chain.consumed); l.tokens[1]--;
    l.status.status = kStatusPatched; assert(collect() && !chain.consumed);
}

int main() {
    struct Host {
        bool open = true, t0 = false;
        unsigned cap = 2;
        bool is_open() const { return open; }
        bool batch_path_active() const { return t0; }
        unsigned max_batch() const { return cap; }
        bool can_warm_plan() const { return false; } // occupied during verify
    } h;
    using vegajet::async_spec::has_plan_consumer;
    assert(!has_plan_consumer(&h)); h.t0 = true; assert(has_plan_consumer(&h));
    h.cap = 1; assert(!has_plan_consumer(&h)); h.cap = 2; h.open = false; assert(!has_plan_consumer(&h));
    const char* flag = std::getenv(vegajet::kapatch::kEnvVar);
    bool on = flag && !std::strcmp(flag, "1");
    assert(!cascade_width_stable(true, true, 5, 5, 0, 2)); // independent splice
    assert(!cascade_width_stable(true, false, 5, 5, .2, 2)); // shortened prefix
    assert(!cascade_width_stable(true, false, 3, 5, 0, 2)); // spare neural room
    assert(cascade_width_stable(true, false, 5, 5, 0, 2));
    assert(cascade_width_stable(false, false, 5, 5, .2, 2));
    confidence_boundary(.125000001, 2);
    confidence_boundary(.125, 3);
    // sigmoid(1) cubed: .39071183529 in double, .39071181417 in float.
    confidence_boundary(.390711825, 3, 1.0f);
    stores(); diagnostic(on);
    for (unsigned mask : {0u, 4u, 7u}) handoff(on, mask);
    std::printf("PASS: T0 capability, CPU/HIP-body parity, TP3 ring chain=%d\n", on);
    return 0;
}
