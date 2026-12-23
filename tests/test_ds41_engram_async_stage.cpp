#include "core/ds41_engram_async_stage.hpp"
#include <cassert>
#include <cstring>

#include "core/vm_engine.hpp"

namespace {
using namespace vegajet;
using namespace vegajet::vmengine;
struct BoundTP3 : MockBackend {
    BoundTP3() : MockBackend(3, 4096, [](const auto&) { return 0; }) {}
    size_t groups = 0, waits = 0, fail_group = 0;
    unsigned live = 0;
    bool fail_wait = false;
    bool submit_engram_group(const TokenSubmission* s, size_t n, size_t stride, std::string* why) override {
        assert(n == 3 && !live && stride == kKernargBytes);
        const size_t edges[] = {0, 2, 5, 9};
        const size_t lo = edges[groups], hi = edges[++groups];
        for (size_t t = 0; t < n; ++t) {
            assert(s[t].rank == t && s[t].count == hi-lo);
            for (size_t j = lo; j < hi; ++j) {
                const auto& l = s[t].launches->at(j-lo);
                assert(l.kernel_object == 100*t+j+1);
                assert(l.system_collective == (j == lo || j == hi-1));
                assert(l.bar0_collective == (j == hi-1));
                assert(l.bar0_epoch == j+1);
            }
            if (t == 2 && groups == fail_group) return false; // two real mock doorbells already rung
            assert(MockBackend::submit_token(t, *s[t].launches, *s[t].kernargs, why));
            live |= 1u << t;
        }
        return true;
    }
    bool wait(uint32_t rank, std::string* why) override {
        assert(rank == waits++ % 3);
        live &= ~(1u << rank);
        return MockBackend::wait(rank, why) && !(fail_wait && rank == 0);
    }
};

void fallback_destinations() {
    struct Source { int32_t layer; };
    struct State { std::vector<std::pair<int32_t, uint64_t>> ds41_en_va; };
    const std::vector<Source> sources{{2}, {7}};
    std::vector<State> states(3);
    for (auto& st : states) st.ds41_en_va = {{2, 128}, {7, 256}};
    std::string why;
    auto fallback = [&](bool enabled) {
        return vmds41::engram_destinations(enabled, sources, states, 3, nullptr, &why);
    };
    assert(fallback(true));
    for (size_t t = 0; t < states.size(); ++t) {
        auto& bindings = states[t].ds41_en_va;
        bindings.back().second = 0;
        assert(!fallback(true) && why.find("rank " + std::to_string(t)) != std::string::npos);
        assert(fallback(false));
        bindings.pop_back();
        assert(!fallback(true));
        assert(fallback(false));
        bindings.emplace_back(7, 256);
    }
}

void bound_tp3() {
    BoundTP3 be;
    Backend::TokenSubmission bound[3];
    std::vector<kfd::TokenLaunch> launches[3];
    std::vector<uint8_t> args[3];
    std::vector<std::vector<uint64_t>> va(2, std::vector<uint64_t>(3));
    std::string why;
    for (uint32_t t = 0; t < 3; ++t) {
        const uint64_t base = be.arena(t).slab.va;
        IoBlock io{};
        assert(be.upload(t, base, &io, sizeof io, &why));
        const uint64_t status = base + offsetof(IoBlock, status);
        args[t].resize(9*kKernargBytes);
        launches[t].resize(9);
        for (size_t j = 0; j < 9; ++j) {
            auto& l = launches[t][j];
            l.kernel_object = 100*t+j+1;
            l.kernarg = base+128+j*kKernargBytes;
            l.grid_x = 256;
            l.bar0_collective = j == 1 || j == 4 || j == 8;
            l.system_collective = l.bar0_collective || j == 0 || j == 2 || j == 5;
            l.bar0_epoch = j+1;
            std::memcpy(args[t].data()+j*kKernargBytes+16, &status, 8);
        }
        assert(be.upload(t, base+128, args[t].data(), args[t].size(), &why));
        bound[t] = {t, &launches[t], &args[t], 9};
        va[0][t] = base+512;
        va[1][t] = base+768;
    }
    vmds41::EngramStage stage;
    size_t copies = 0;
    std::vector<size_t> cuts{2, 5};
    auto run = [&] {
        be.groups = be.waits = copies = 0;
        auto read = [&](size_t i, float* rows) { assert(be.live == 7); rows[0] = float(i+1); return true; };
        auto publish = [&](size_t i, const float* rows, size_t bytes) {
            assert(!be.live && bytes == sizeof(float));
            for (uint32_t t = 0; t < 3; ++t) {
                assert(va[i][t] && be.upload(t, va[i][t], rows, bytes, &why));
                ++copies;
            }
            return true;
        };
        return stage.run_bound(be, bound, 3, kKernargBytes, cuts, va, 1, read, publish, &why);
    };
    assert(run() && be.groups == 3 && be.waits == 9 && copies == 6 && !be.live);
    for (size_t i = 0; i < va.size(); ++i)
        for (uint32_t t = 0; t < 3; ++t) {
            float value = 0;
            assert(be.download(t, &value, va[i][t], sizeof value, &why) && value == float(i+1));
        }
    for (size_t fail = 1; fail <= 3; ++fail) {
        be.fail_group = fail;
        assert(!run() && !be.live && be.waits == 3*fail && copies == 3*(fail-1));
    }
    be.fail_group = 0;
    be.fail_wait = true;
    assert(!run() && !be.live && be.waits == 3 && !copies);
    be.fail_wait = false;
    for (size_t t = 0; t < 3; ++t) {
        const auto saved = va[1][t];
        va[1][t] = 0;
        assert(!run() && !be.groups && !copies);
        va[1][t] = saved;
        --bound[t].count;
        assert(!run() && !be.groups);
        ++bound[t].count;
        auto& l = launches[t][8];
        l.system_collective = 0;
        assert(!run() && !be.groups);
        l.system_collective = 1;
        l.bar0_collective = 0;
        assert(!run() && !be.groups);
        l.bar0_collective = 1;
        ++l.bar0_epoch;
        assert(!run() && !be.groups);
        --l.bar0_epoch;
    }
    for (const size_t invalid : {2u, 9u, 1539u}) {
        cuts[1] = invalid;
        assert(!run() && !be.groups && !copies);
    }
    cuts[1] = 5;
    va[0].assign(3, 0);
    assert(!run() && !be.groups && !copies);
    va[0].clear();
    assert(!run() && !be.groups && !copies);
}
} // namespace

int main() {
    fallback_destinations();
    bound_tp3();
    vegajet::vmds41::EngramStage stage;
    // Include negative zero and NaN payloads: staging must not round or canonicalize.
    const uint32_t src[2][4] = {{0x80000000, 0x7fc10000, 0x3f800000, 0},
                                {0x40400000, 0xbf800000, 0x00800000, 0x7f800000}};
    uint32_t dst[2][4]{};
    bool running = false;
    size_t submitted = 0, joined = 0;
    for (uint64_t epoch = 1; epoch <= 4; ++epoch) {
        const bool fail = epoch == 3;
        auto submit = [&](size_t i) {
            assert(!running && stage.epoch() == epoch);
            assert(!stage.ready(i, epoch) && !stage.ready(i, epoch - 1));
            if (i) assert(stage.ready(0, epoch) && !stage.ready(1, epoch));
            running = true;
            ++submitted;
            return true;
        };
        auto read = [&](size_t i, float* rows) {
            assert(running);
            std::memcpy(rows, src[i], sizeof(src[i]));
            return !fail || !i;
        };
        auto wait = [&] {
            assert(running);
            running = false;
            ++joined;
            return true;
        };
        auto publish = [&](size_t i, const float* rows, size_t bytes) {
            assert(!running && bytes == sizeof(dst[i]) && !stage.ready(i, epoch));
            std::memcpy(dst[i], rows, bytes);
            return true;
        };
        std::memset(dst, 0, sizeof(dst));
        assert(stage.run(2, 4, submit, read, wait, publish) == !fail);
        assert(!running && submitted == joined && joined == 2 * epoch);
        assert(stage.ready(0, epoch) && stage.ready(1, epoch) == !fail);
        assert(!std::memcmp(src, dst, fail ? sizeof(src[0]) : sizeof(src)));
        if (fail) assert(!dst[1][0]);
    }
}
