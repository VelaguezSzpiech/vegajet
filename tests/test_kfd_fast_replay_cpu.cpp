// SPDX-License-Identifier: AGPL-3.0-only
#include "core/ds41_bringup.hpp"
#include "core/kfd_aql.hpp"
#include "core/vm_dataflow.hpp"
#include "core/vm_ds41_dispatch.hpp"
#include "tools/vj_kfd_gap_workload.hpp"
#include <cassert>
#include <memory>
#include <set>

namespace {
using namespace vj_kfd_gap;
using namespace vegajet::kfd;

template <class A> A unpack(const Launch& l) {
    assert(l.bytes <= sizeof(A));
    A a{};
    std::memcpy(&a, l.args.data(), l.bytes);
    return a;
}

void workload() {
    const uint64_t in = 16ull << 30, out = 32ull << 30, stamp_va = 40ull << 30;
    const auto compact = make_batch(in, compact_stride, out);
    const auto spaced = make_batch(in, spread_stride, out);
    const auto tagged = make_batch(in, compact_stride, out, stamp_va);
    assert(compact.size() == real_launches && spaced.size() == real_launches);
    assert(tagged.size() == 401 && spread_stride > compact_stride);
    auto scrubbed = spaced;
    const uint64_t scrub_va = 48ull << 30;
    prepend_scrub_and_bracket(scrubbed, scrub_va, stamp_va);
    assert(scrubbed.size() == real_launches + 3 && scrubbed[0].op == Scrub);
    const auto scrub = unpack<ScrubArgs>(scrubbed[0]);
    assert(scrub.src == scrub_va && scrub.dst - scrub.src == scrub_bytes && scrub.words == scrub_bytes / 4);
    assert(scrubbed[0].groups * kernels[Scrub].wg == scrub.words);
    assert(scrubbed[1].op == Stamp && unpack<StampArgs>(scrubbed[1]).idx == 0);
    assert(scrubbed.back().op == Stamp && unpack<StampArgs>(scrubbed.back()).idx == 1);
    for (size_t i = 0; i < spaced.size(); ++i) assert(scrubbed[i + 2].args == spaced[i].args);
    for (size_t i = 0; i < tagged.size(); ++i) {
        if (i % 2 == 0) {
            assert(tagged[i].op == Stamp && tagged[i].groups == 1 && tagged[i].bytes == stamp_bytes);
            const auto stamp = unpack<StampArgs>(tagged[i]);
            assert(stamp.va == stamp_va && stamp.idx == i / 2);
        } else {
            const auto& a = compact[i / 2];
            assert(tagged[i].op == a.op && tagged[i].groups == a.groups && tagged[i].bytes == a.bytes);
            assert(tagged[i].args == a.args);
        }
    }
    for (unsigned l = 0; l < layers; ++l) {
        const auto* c = compact.data() + l * 5;
        const auto* s = spaced.data() + l * 5;
        for (unsigned j = 0; j < 5; ++j) {
            assert(unsigned(c[j].op) == j && c[j].groups > 0);
            assert(s[j].op == c[j].op && s[j].groups == c[j].groups && s[j].bytes == c[j].bytes);
            const auto wg = kernels[j].wg;
            assert(vegajet::preflight_guards::check_workitem_grid(c[j].groups * wg, 1, 1, wg, 1, 1).ok);
        }
        using namespace vjds41spec;
        const auto ra = unpack<RouterLogitsArgs>(c[0]);
        const auto rb = unpack<Top6Args>(c[1]);
        assert(ra.w == in + l * compact_stride + offsetof(Inputs, rw) && ra.y == rb.logits);
        assert(unpack<RouterLogitsArgs>(s[0]).w - ra.w == l * (spread_stride - compact_stride));
        assert(rb.experts == experts && rb.top_k == top && rb.tokens == 1 && c[1].bytes == top6_bytes);
        const auto dual = unpack<vjds41trunk_b::TrunkGemvDualArgs>(c[2]);
        const auto rms = unpack<RmsQuantPairArgs>(c[3]);
        assert(dual.grid_a + dual.grid_b == c[2].groups && c[3].groups == 2);
        assert(dual.y_a == rms.q.x && dual.y_b == rms.kv.x && rms.q.cols == q && rms.kv.cols == kv);
        const auto csa = unpack<MlaLatentArgs>(c[4]);
        assert(csa.heads == c[4].groups && csa.pos + 1 == ctx && csa.flags == kMlaFlagBf16Out);
        assert(csa.oq == out + l * sizeof(Outputs) + offsetof(Outputs, csa));
    }
}

void fences() {
    assert(setenv("VJ_AQL_ACQ_NONE_BAR0", "0", 1) == 0);
    for (unsigned mode = 0; mode < 4; ++mode) {
        const bool acq_none = mode & 1, rel_none = mode & 2;
        assert(setenv("VJ_AQL_ACQ_NONE", acq_none ? "1" : "0", 1) == 0);
        assert(setenv("VJ_AQL_RELEASE_NONE", rel_none ? "1" : "0", 1) == 0);
        const size_t n = real_launches + stamp_count;
        std::vector<AqlPrebakedDispatch> batch(n);
        for (auto& d : batch) d.barrier = d.rank_local = true;
        AqlFenceScopeCounts counts;
        const auto headers = prebaked_dispatch_headers(batch.data(), n, false, false, &counts);
        assert(counts.packets == n && counts.system_acquire == 1 && counts.system_release == 1);
        const auto acq = acq_none ? kFenceScopeNone : kFenceScopeAgent;
        const auto rel = rel_none ? kFenceScopeNone : kFenceScopeAgent;
        assert(headers.front() == make_aql_header(kPacketTypeKernelDispatch, true, kFenceScopeSystem, rel));
        for (size_t i = 1; i + 1 < n; ++i)
            assert(headers[i] == make_aql_header(kPacketTypeKernelDispatch, true, acq, rel));
        assert(headers.back() == make_aql_header(kPacketTypeKernelDispatch, true, acq, kFenceScopeSystem));
        assert(prebaked_completion_header() == make_aql_header(kPacketTypeBarrierAnd, true, kFenceScopeSystem, kFenceScopeSystem));
    }
}

void parity_guard() {
    auto a = std::make_unique<OutputImage>(), b = std::make_unique<OutputImage>();
    poison_output(*a, 0x55);
    poison_output(*b, 0xaa);
    assert(!exact(*a, *b) && !output_status_ok(*a));
    for (auto& l : *a) l.k_eff = top;
    assert(output_status_ok(*a));
    std::memcpy(b.get(), a.get(), sizeof(OutputImage));
    assert(exact(*a, *b));
    b->back().qq[0] ^= 1;
    assert(!exact(*a, *b) && output_status_ok(*b));
    b->back().csa_status = 1;
    assert(!output_status_ok(*b));
}
// Optional read-only inventory of a real lowered pack. Logical independence
// is not a proof of disjoint bound buffers or absence of hidden state effects.
int audit_plan(const char* pack) {
    namespace vj = vegajet;
    vj::bringup::Options opt;
    opt.probe_payload = false;
    vj::bringup::Result r;
    std::string why;
    if (!vj::bringup::open_and_plan(pack, opt, &r, &why) || !r.ok()) {
        std::fprintf(stderr, "offline pack plan refused: %s\n", why.c_str());
        return 1;
    }
    struct Access { std::set<std::string> reads, writes; };
    const auto& launches = r.plan.launches;
    const auto flow = vj::vmflow::analyze(r.plan, r.plan.host_writes);
    std::vector<Access> access(launches.size());
    for (const auto& op : flow.ops) {
        access[op.launch].reads.insert(op.reads.begin(), op.reads.end());
        access[op.launch].writes.insert(op.writes.begin(), op.writes.end());
    }
    const auto intersects = [](const auto& a, const auto& b) {
        for (const auto& v : a) if (b.count(v)) return true;
        return false;
    };
    unsigned candidates = 0, fp4_pairs = 0, blocked = 0, logical_hazards = 0;
    for (size_t i = 1; i < launches.size(); ++i) {
        const auto& a = launches[i - 1];
        const auto& b = launches[i];
        if (a.layer != b.layer || !vj::vmds41::rank_local_dispatch(a) || !vj::vmds41::rank_local_dispatch(b)) {
            ++blocked;
            continue;
        }
        const auto& p = access[i - 1];
        const auto& n = access[i];
        if (intersects(p.writes, n.reads) || intersects(p.writes, n.writes) || intersects(p.reads, n.writes)) {
            ++logical_hazards;
            continue;
        }
        ++candidates;
        fp4_pairs += a.tag == vj::vmds41::kTagCsaFp4 && b.tag == vj::vmds41::kTagCsaFp4;
        const auto describe = [](const vj::vmplan::Launch& l) {
            std::string desc = l.tag;
            for (const auto& role : l.roles) if (!role.empty()) desc += ":" + role;
            for (const auto& io : l.io) if (!io.empty()) desc += " " + io;
            return desc;
        };
        std::printf("%zu,%zu L%d %s -> %s (logical only)\n", i - 1, i, b.layer, describe(a).c_str(), describe(b).c_str());
    }
    std::printf("launches=%zu cross-layer/nonlocal=%u logical-hazards=%u logical-candidates=%u adjacent-FP4=%u "
                "unannotated-ops=%zu flow-errors=%zu\n", launches.size(), blocked, logical_hazards, candidates,
                fp4_pairs, flow.unannotated.size(), flow.errors.size());
    return 0;
}
} // namespace

int main(int argc, char** argv) {
    if (argc == 3 && !std::strcmp(argv[1], "--audit-plan")) return audit_plan(argv[2]);
    if (argc != 1) return 2;
    workload();
    fences();
    parity_guard();
}
