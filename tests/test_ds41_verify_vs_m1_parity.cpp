// SPDX-License-Identifier: AGPL-3.0-only
// Real step / prefill_chunk / step_batch dispatch, a synthetic position-sensitive
// backbone, and the standalone W4 head's CPU arithmetic. No model or device.
#include "core/vm_engine.hpp"
#include "core/dfly2_drafter.hpp"
#include "core/ds41_dump_hidden.hpp"
#include "core/vm_ds41_dispatch.hpp"
#include "core/quant_repacker.hpp"
#define VJ_DS41_HEAD_CPU_EMU 1
#include "ops/kernels/vj_ds41_head.hip"
#include "ops/kernels/vj_ds41_engram_math.hpp"
#include <algorithm>
#include <array>
#include <cstdlib>
#include <cstring>
#include <unistd.h>

namespace vegajet::vmengine {
namespace {
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "%d: %s: %s\n", __LINE__, #x, why.c_str()); return 1; } } while (0)
// Use the supported scalar HC-pre transport layout: x, premix, output, two u32s.
// This CPU oracle deliberately interprets the last scalar as position; it is not an HC math test.
// Position is a normal patch and the fixture's ring belongs to the submitting rank, not a row VA.
struct Body { uint64_t x, pre, y; uint32_t n, pos; };
static_assert(sizeof(Body) == 32 && offsetof(Body, pos) == 28);
struct Cache {
    uint32_t kv[3]{}, history[256]{};
};
struct RankBuffers {
    IoBlock io{};
    float values[132]{}, batch[132 * 6]{}, compact[64]{};
    Cache cache;
    uint32_t undo[6]{}, seed = 99, did = 99;
    uint8_t tokens[64 * 6]{};
};
struct Cpu : MockBackend {
    std::array<RankBuffers, 3> buffers{};
    int fail_rank = -1;
    unsigned undo_submitted = 0, undo_waited = 0;
    Cpu() : MockBackend(3, 1ull << 30, [](const auto&) { return -1; }) {}
    bool computes() const override { return true; }
    bool supports_batch_dispatch() const override { return true; }
    bool upload(uint32_t, uint64_t dst, const void* src, size_t n, std::string*) override {
        if (!dst) return false;
        std::memmove(reinterpret_cast<void*>(dst), src, n); return true;
    }
    bool download(uint32_t, void* dst, uint64_t src, size_t n, std::string*) override {
        if (!src) return false;
        std::memcpy(dst, reinterpret_cast<void*>(src), n); return true;
    }
    bool wait(uint32_t rank, std::string*) override {
        if (undo_submitted) {
            if (undo_submitted != 3u) return false;  // publish all ranks before the first wait
            if (++undo_waited == 3u) undo_submitted = undo_waited = 0;
        }
        if (int(rank) == fail_rank) buffers[rank].io.status = rank == 1 ? 2 : 1;
        return true;
    }
    unsigned steps = 0, batches = 0, proposals = 0;
    bool corrupt = false, reject_undo = false, corrupt_batch_only = false;
    // Models the live VJ_DS41_VERIFY_SHADOW finding: the plan's scalar TargetSeed program and the batched verify
    // kernels can produce different argmaxes from identical state (different reduction schedules).
    bool corrupt_scalar_only = false;
    bool execute(uint32_t rank, uint64_t ko, const uint8_t* bytes) {
        if (ko == 1) {
            Body a; std::memcpy(&a, bytes, sizeof a);
            auto* x = reinterpret_cast<const float*>(a.x);
            auto* y = reinterpret_cast<float*>(a.y);
            auto* p = reinterpret_cast<const float*>(a.pre);
            if (p[0] != 1 || p[1] || p[2] || p[3]) return false;
            for (unsigned j = 0; j < 32; ++j) y[(j + a.pos) % 32] = x[j];
            // Synthetic Engram bigram table: a gated one-hot residual whose
            // winner depends on the preceding token, not just row position.
            auto& cache = buffers.at(rank).cache;
            unsigned tok = 0;
            while (tok < 32 && !x[tok]) ++tok;
            if (tok == 32 || !a.pos || a.pos >= 256) return false;
            cache.history[a.pos] = tok;
            const unsigned col = (tok + 3 * cache.history[a.pos - 1] + a.pos) % 32;
            y[col] = vj_ds41::engram_delta(y[col], vj_ds41::engram_gate(0.f), 4.f);
            cache.kv[a.pos % 3] = a.pos;
        } else if (ko == 2) {
            vjds41spec::HeadArgs a; std::memcpy(&a, bytes, sizeof a);
            float score; uint32_t id;
            vjds41head::head_cpu_local_pair(a, &score, &id);
            if (corrupt) id ^= 1;
            std::memcpy(reinterpret_cast<void*>(a.out_next), &id, 4);
            std::memcpy(reinterpret_cast<void*>(a.out_next + 52), &score, 4);
        } else if (ko == 3) {
            uint64_t copy[3]; std::memcpy(copy, bytes, sizeof copy);
            std::memcpy(reinterpret_cast<void*>(copy[0]), reinterpret_cast<void*>(copy[1]), copy[2] * 4);
        } else if (ko == 4) {
            ++proposals;
        } else return false; // includes any redundant generic argmax
        return true;
    }
    bool submit_token(uint32_t rank, const std::vector<kfd::TokenLaunch>& ls, const std::vector<uint8_t>&, std::string*) override {
        ++steps;
        const bool saved = corrupt;
        corrupt |= corrupt_scalar_only;
        for (const auto& l : ls) if (!execute(rank, l.kernel_object, l.direct_kernarg)) { corrupt = saved; return false; }
        corrupt = saved;
        return true;
    }
    bool submit_batch_dispatches(uint32_t rank, const std::vector<BatchDispatch>& ds, std::string*) override {
        if (!ds.empty() && std::all_of(ds.begin(), ds.end(), [](const auto& d) { return d.kernel_object == 3; })) {
            if (reject_undo) return false;
            ++undo_submitted;
        }
        for (const auto& d : ds) {
            if (d.kernel_object == 2) ++batches;
            const bool saved = corrupt;
            corrupt |= corrupt_batch_only;
            if (!execute(rank, d.kernel_object, d.kernarg)) return false;
            corrupt = saved;
        }
        return true;
    }
};
} // namespace
struct Ds41PrefillSafetyTest {
    static int run() {
        std::string why;
        VmEngine e;
        auto cpu = std::make_shared<Cpu>(); e.be_ = cpu;
        e.opt_.ctx = 256;
        char file[] = "ds41-parity-XXXXXX";
        e.emb_fd_ = mkstemp(file); CHECK(e.emb_fd_ >= 0); unlink(file);
        e.emb_type_ = uint32_t(quant::DiskQuantType::F32);
        e.emb_cols_ = e.emb_rows_ = 32; e.emb_rb_ = 128;
        uint32_t weights[32 * 4]{}; uint16_t scales[32];
        for (unsigned j = 0; j < 32; ++j) {
            float emb[32]{}; emb[j] = 1;
            CHECK(write(e.emb_fd_, emb, sizeof emb) == sizeof emb);
            weights[4 * j + j / 8] = 1u << (4 * (j % 8)); scales[j] = 0x3c00;
        }
        Replica r; r.ranks = {0, 1, 2}; r.st.resize(3);
        auto setup = [&](unsigned rank) {
            auto& s = r.st[rank];
            auto& mem = cpu->buffers[rank];
            auto& values = mem.values;
            values[32] = 1;
            s.io = uintptr_t(&mem.io);
            s.values = s.x_va = uintptr_t(values);
            s.values_bytes = sizeof values;
            s.premix0_va = uintptr_t(values + 32);
            s.batch_values = uintptr_t(mem.batch);
            s.batch_M = 6;
            s.batch_toks_va = uintptr_t(mem.tokens);
            s.ds41_verify = s.hy4_hybrid = s.hy4_verify = s.batch_eligible = s.has_device_argmax = true;
            // All three ranks participate through the tropical head. Replicate
            // the synthetic weights so each CPU mirror computes the same winner.
            s.head_sharded = s.has_device_tropical_argmax = true;
            s.logits_va = s.x_va;
            s.logits_n = 32;
            s.batch_k.memcpy_u32 = 3;
            s.ds41_undo[0] = {uintptr_t(mem.cache.kv), uintptr_t(mem.undo), 3, 4};
            // Interior pointer like the second main-hidden tap, also an unrelated
            // lifetime's exact base. It must use the containing row's 384-byte stride.
            Body b{s.x_va, s.premix0_va, uintptr_t(values + 68), 1, 0};
            // An unrelated lifetime begins at the interior pointer's scalar address.
            // Only the launch's own span may select the 384-byte row stride.
            s.ds41_verify_layout.bytes_per_token = sizeof values;
            s.ds41_verify_layout.external = {{b.x, 128, 0}, {b.pre, 16, 128}};
            vjds41spec::HeadArgs h{};
            h.x = b.y;
            h.w = uintptr_t(weights);
            h.ws = uintptr_t(scales);
            h.out_next = uintptr_t(&mem.io.next);
            h.dim = h.rows = 32;
            h.eps = 1.e-6f;
            s.standalone_args = std::make_shared<std::vector<std::vector<uint8_t>>>();
            auto add = [&](auto& a, vmplan::Kernel kernel, const char* tag, int layer) {
                const uint32_t i = uint32_t(s.standalone.size());
                vmplan::Launch l{};
                l.kernel = kernel;
                l.layer = layer;
                l.tag = tag;
                l.ops.push_back(vm::HcReduce);
                if (!rank) e.plan_.launches.push_back(l);
                s.op_launch.push_back(i);
                s.prog_host.emplace_back();
                s.ds41_verify_layout.launches.push_back({{b.x, 128, 0}, {b.pre, 16, 128}, {uintptr_t(values + 36), 384, 144}});
                auto& args = s.standalone_args->emplace_back(sizeof a);
                std::memcpy(args.data(), &a, sizeof a);
                auto& sd = s.standalone.emplace_back();
                sd.launch = i;
                sd.layer = layer;
                sd.kernel_object = i + 1;
                sd.grid_x = sd.wg_x = 256;
                sd.kernarg_bytes = sizeof a;
                sd.kernarg_va = uintptr_t(args.data());
                auto& tl = s.launches.emplace_back();
                tl.kernel_object = i + 1;
                tl.grid_x = 256;
                tl.direct_kernarg = args.data();
                tl.direct_bytes = sizeof a;
            };
            add(b, vmplan::Kernel::Ds41Aux, vmds41::kTagHcPre, 0);
            add(h, vmplan::Kernel::Ds41Head, vmds41::kTagHead, -1);
            s.pos_patches.push_back({0, offsetof(Body, pos), 0, 1});
            s.kernarg_host.resize(2 * kKernargBytes);
        };
        for (unsigned rank : r.ranks) setup(rank);
        for (uint32_t pos : {1u, 36u, 126u, 129u}) {
            for (auto& mem : cpu->buffers) mem.cache.history[pos - 1] = 0;
            std::array<int32_t, 4> toks{3, 8, 15, 21}, serial{}, preds{};
            for (unsigned m = 0; m < 4; ++m) {
                CHECK(e.step(r, toks[m], pos + m, &serial[m], &why));
                CHECK(serial[m] == int32_t((toks[m] + 3 * (m ? toks[m-1] : 0) + pos + m) % 32));
            }
            for (auto& mem : cpu->buffers) std::fill_n(mem.cache.history + pos, 4, 99u);
            CHECK(e.prefill_chunk(r, toks.data(), pos, 4, &why, preds.data(), true));
            CHECK(preds == serial);
            for (auto& mem : cpu->buffers) for (unsigned m = 0; m < 4; ++m) {
                CHECK(mem.batch[36 * 6 + m * 96 + 32 + serial[m]] > 2.f);
                CHECK(mem.cache.history[pos + m] == uint32_t(toks[m]));
            }
            cpu->corrupt = true;
            CHECK(e.prefill_chunk(r, toks.data(), pos, 4, &why, preds.data(), true));
            CHECK(preds != serial); cpu->corrupt = false;
            if (pos < 3) continue;
            for (unsigned acc = 0; acc <= 3; ++acc) {
                for (auto& mem : cpu->buffers)
                    for (uint32_t p = pos - 3; p < pos; ++p) mem.cache.kv[p % 3] = p;
                std::vector<int32_t> draft, accepted;
                int32_t bonus = toks[0], prev = 0;
                std::array<int32_t, 4> expected{};
                for (unsigned j = 0; j < 4; ++j) {
                    expected[j] = (bonus + 3 * prev + pos + j) % 32;
                    prev = bonus;
                    bonus = expected[j] ^ (j == acc);
                    if (j < 3) draft.push_back(bonus);
                }
                const unsigned before = cpu->steps;
                CHECK(e.step_batch(r, toks[0], draft, pos, &accepted, &bonus, &why));
                CHECK(cpu->steps == before && r.last_verify_batched && accepted.size() == acc);
                CHECK(bonus == expected[acc]);
                for (auto& mem : cpu->buffers) {
                    for (uint32_t p = pos + acc - 2; p <= pos + acc; ++p) CHECK(mem.cache.kv[p % 3] == p);
                    for (unsigned j = 0; j <= acc; ++j)
                        CHECK(mem.cache.history[pos + j] == uint32_t(j ? draft[j-1] : toks[0]));
                }
            }
        }
        CHECK(cpu->batches == 3 * 80);
        // Split submission must never run the noise block on prompt rows or
        // re-run the body/head on a continuation. Its compact embedding is
        // the next prediction paired with the body row that predicted it.
        auto& pl = e.plan_.launches.emplace_back(); pl.layer = 1; pl.attrs["draft_only"] = 1;
        for (unsigned rank : r.ranks) {
            auto& s = r.st[rank]; auto& mem = cpu->buffers[rank];
            s.dspark_ids = {uintptr_t(&mem.did)}; s.dspark_rows_va = uintptr_t(mem.compact);
            s.dspark_did0_va = uintptr_t(&mem.did); s.dspark_seed_va = uintptr_t(&mem.seed);
            auto& tl = s.launches.emplace_back(); tl.kernel_object = 4; tl.grid_x = 256;
            tl.system_collective = tl.bar0_collective = 1; tl.bar0_epoch = 42;
            s.kernarg_host.resize(3 * kKernargBytes);
        }
        CHECK(e.prepare_dspark_proposal(r, &why));
        int32_t next = 0;
        r.dspark_window.end = 41;  // the synthetic fixture starts in the middle of a sequence
        CHECK(e.step(r, 8, 41, &next, &why, false, false));
        for (auto& mem : cpu->buffers) CHECK(cpu->proposals == 0 && mem.cache.kv[41 % 3] == 41 && mem.did == 99);
        for (unsigned j = 0; j < 3; ++j) {
            CHECK(e.step(r, 9 + j, 42 + j, &next, &why));
            CHECK(next != int32_t(9 + j));
            CHECK(!e.run_token_program(r, 9 + j, 42 + j, nullptr, &why, false, false, true));
            for (auto& mem : cpu->buffers) mem.cache.kv[(42 + j) % 3] = 123;
            CHECK(e.run_token_program(r, next, 42 + j, nullptr, &why, false, false, true));
            CHECK(cpu->proposals == 3 * (j + 1));
            for (auto& mem : cpu->buffers) {
                CHECK(mem.did == uint32_t(next) && mem.seed == 0 && mem.compact[mem.did] == 1);
                CHECK(mem.cache.kv[(42 + j) % 3] == 123);
            }
        }
        auto propose = [&] { return e.run_token_program(r, next, 44, nullptr, &why, false, false, true); };
        for (int peer : {1, 2, 0}) {
            cpu->fail_rank = peer; why.clear();
            CHECK(!propose());
            CHECK(why.find("rank " + std::to_string(peer) + " kernel status") != std::string::npos);
            cpu->buffers[peer].io.status = 0;
        }
        auto& peer = r.st[2].dspark_replay.launches;
        const auto good = peer.back();
        const unsigned before = cpu->steps;
        for (int fault = 0; fault < 5; ++fault) {
            if (fault == 0) peer.back().system_collective = 0;
            if (fault == 1) peer.back().bar0_collective = 0;
            if (fault == 2) ++peer.back().bar0_epoch;
            if (fault == 3) peer.back().kernel_object = 0;
            if (fault == 4) peer.pop_back();
            why.clear();
            CHECK(!propose() && cpu->steps == before && why.find("filtered") != std::string::npos);
            if (fault == 4) peer.push_back(good); else peer.back() = good;
        }
        // A patched direct kernarg can disagree even when metadata matches.
        uint32_t live_epoch = 43;
        peer.back().direct_kernarg = reinterpret_cast<const uint8_t*>(&live_epoch);
        peer.back().direct_bytes = 4;
        peer.back().bar0_epoch_off = 0;
        CHECK(!propose() && cpu->steps == before);
        peer.back() = good;
        cpu->fail_rank = 2;
        CHECK(!e.step(r, 8, 45, &next, &why, false, false));
        CHECK(!r.dspark_window.ready(45));
        cpu->buffers[2].io.status = 0;
        cpu->fail_rank = -1;
        // Drive the real batch commit and reverse-order ring undo, then pair its
        // retained tap row with the bonus on every acceptance outcome at wrap.
        for (unsigned acc : {0u, 1u, 3u}) {
            constexpr uint32_t pos = 129;
            const int32_t root = 3;
            r.dspark_window = {pos, -1, root};
            for (auto& mem : cpu->buffers)
                for (uint32_t p = pos - 3; p < pos; ++p) mem.cache.kv[p % 3] = p;
            std::vector<int32_t> draft, accepted;
            int32_t token = root, prev = 0, expected_bonus = -1;
            for (unsigned j = 0; j < 4; ++j) {
                const int32_t pred = (token + 3 * prev + pos + j) % 32;
                if (j == acc) expected_bonus = pred;
                prev = token;
                token = pred ^ (j == acc);
                if (j < 3) draft.push_back(token);
            }
            CHECK(e.step_batch(r, root, draft, pos, &accepted, &next, &why));
            CHECK(r.last_verify_batched && accepted.size() == acc && next == expected_bonus);
            CHECK(r.dspark_window.ready(pos + 1 + acc));
            const int32_t consumed = acc ? accepted.back() : root;
            CHECK(consumed != next);
            CHECK(!e.run_token_program(r, consumed, pos + acc, nullptr, &why, false, false, true));
            CHECK(e.run_token_program(r, next, pos + acc, nullptr, &why, false, false, true));
            for (auto& mem : cpu->buffers) {
                CHECK(mem.did == uint32_t(next));
                for (uint32_t p = pos + acc - 2; p <= pos + acc; ++p) CHECK(mem.cache.kv[p % 3] == p);
            }
        }
        // Six rows can wrap the synthetic three-slot ring twice. Compare every
        // reachable token, including the bonus, not just the first prediction.
        setenv("VJ_DS41_VERIFY_SHADOW", "1", 1);
        for (unsigned acc = 0; acc <= 5; ++acc) {
            constexpr uint32_t pos = 129;
            r.dspark_window = {pos, -1, 3};
            for (auto& mem : cpu->buffers) {
                mem.cache.history[pos-1] = 0;
                for (uint32_t p = pos-3; p < pos; ++p) mem.cache.kv[p%3] = p;
            }
            std::vector<int32_t> draft, accepted;
            int32_t tok = 3, prev = 0, expected = -1;
            for (unsigned j = 0; j < 6; ++j) {
                const int32_t pred = (tok + 3*prev + pos + j) % 32;
                if (j == acc) expected = pred;
                prev = tok;
                tok = pred ^ (j == acc);
                if (j < 5) draft.push_back(tok);
            }
            CHECK(e.step_batch(r, 3, draft, pos, &accepted, &next, &why));
            CHECK(!r.last_verify_batched && accepted.size() == acc && next == expected);
            CHECK(std::equal(accepted.begin(), accepted.end(), draft.begin()));
            CHECK(r.dspark_window.ready(pos + 1 + acc) && r.dspark_window.predicted == expected);
            for (auto& mem : cpu->buffers)
                for (uint32_t p = pos + acc - 2; p <= pos + acc; ++p) CHECK(mem.cache.kv[p%3] == p);
        }
        cpu->corrupt_batch_only = true;
        r.dspark_window = {129, -1, 3};
        std::vector<int32_t> invalid;
        CHECK(!e.step_batch(r, 3, {4, 5, 6}, 129, &invalid, &next, &why));
        CHECK(why.find("shadow mismatch pos=129 row=0") != std::string::npos && invalid.empty());
        CHECK(!r.dspark_window.ready(130));
        cpu->corrupt_batch_only = false;
        unsetenv("VJ_DS41_VERIFY_SHADOW");
        cpu->reject_undo = true;
        r.dspark_window = {129, -1, 3};
        std::vector<int32_t> accepted;
        CHECK(!e.step_batch(r, 3, {31, 31, 31}, 129, &accepted, &next, &why));
        CHECK(!r.dspark_window.ready(129) && !r.dspark_window.ready(130));
        CHECK(!e.run_token_program(r, 4, 129, nullptr, &why, false, false, true));
        cpu->reject_undo = false;
        // VJ_DS41_DEPTH_GOV=1 k=0 cycles. Drive generate()'s commit rule (pos += 1 + acc, next = bonus) over one
        // schedule of verify ('v<K><err>') and k=0 ('z<guess ok>') cycles, from the same state, in four modes:
        //   0 DEPTH_GOV=0 (verify only), 1 k=0 via depth_gov_zero_step (M=2 verify row), 2 legacy k=0 via the
        //   scalar step(), 3 Raw M=1 (scalar step chain).
        // With identical scalar/batch numerics all four commit the same 14 tokens. With scalar != batch numerics
        // (corrupt_scalar_only) the legacy k=0 and the scalar chain diverge, while the fixed k=0 stays bit-exact
        // with DEPTH_GOV=0 and never submits a scalar program.
        {
            unsetenv("VJ_DS41_VERIFY_M1_K0");
            constexpr uint32_t p0 = 140;
            constexpr unsigned N = 14;
            std::vector<int32_t> ref;
            for (int32_t tok = 3, prev = 0; ref.size() < N + 8;) {
                const int32_t y = int32_t((tok + 3 * prev + p0 + uint32_t(ref.size())) % 32);
                ref.push_back(y); prev = tok; tok = y;
            }
            struct Cycle { char kind; unsigned k; int err; };  // err: draft index to corrupt (-1 none)
            const std::vector<Cycle> schedule{{'v', 3, 1}, {'z', 0, 0}, {'z', 0, -1}, {'z', 0, -1}, {'v', 2, -1},
                                              {'z', 0, 0}, {'v', 5, 0}, {'z', 0, 0}, {'v', 4, 2}, {'z', 0, -1}};
            const auto drive = [&](int mode, std::vector<int32_t>* out, unsigned* scalar_subs, unsigned* rows) -> bool {
                for (auto& mem : cpu->buffers) {
                    mem.cache.history[p0 - 1] = 0;
                    for (uint32_t p = p0 - 3; p < p0; ++p) mem.cache.kv[p % 3] = p;
                }
                r.dspark_window = {p0, -1, 3};
                out->clear();
                *rows = 0;
                const unsigned steps0 = cpu->steps;
                int32_t next = 3;
                uint32_t pos = p0;
                for (size_t c = 0; out->size() < N; ++c) {
                    const Cycle cy = schedule[c % schedule.size()];
                    const size_t idx = out->size();
                    const bool scalar = mode == 3 || (mode == 2 && cy.kind == 'z');
                    if (scalar) {
                        int32_t nx = -1;
                        if (!e.step(r, next, pos, &nx, &why)) return false;
                        out->push_back(nx); next = nx; ++pos;
                        continue;
                    }
                    std::vector<int32_t> accepted;
                    int32_t bonus = -1;
                    if (cy.kind == 'z' && mode == 1) {
                        if (!e.depth_gov_verify_row_ok(r, pos)) { why = "k=0 verify row not eligible"; return false; }
                        const int32_t guess = cy.err == 0 ? (ref[idx] ^ 1) : ref[idx];
                        if (!e.depth_gov_zero_step(r, next, guess, pos, &accepted, &bonus, &why)) return false;
                        ++*rows;
                    } else {
                        const unsigned k = cy.kind == 'z' ? 3u : cy.k;  // DEPTH_GOV=0 proposes instead of k=0
                        std::vector<int32_t> draft(ref.begin() + idx, ref.begin() + idx + k);
                        if (cy.err >= 0 && unsigned(cy.err) < k) draft[cy.err] ^= 1;
                        if (!e.step_batch(r, next, draft, pos, &accepted, &bonus, &why)) return false;
                    }
                    if (!r.last_verify_batched) { why = "verify fell back to the scalar path"; return false; }
                    out->insert(out->end(), accepted.begin(), accepted.end());
                    out->push_back(bonus);
                    pos += uint32_t(1 + accepted.size());
                    next = bonus;
                }
                *scalar_subs = cpu->steps - steps0;
                // Committed ring rows, Engram history and DSpark window are generate()'s state for the next cycle.
                for (auto& mem : cpu->buffers) {
                    for (uint32_t p = pos - 3; p < pos; ++p) if (mem.cache.kv[p % 3] != p) { why = "kv ring"; return false; }
                    for (uint32_t p = p0 + 1; p < pos; ++p)
                        if (mem.cache.history[p] != uint32_t((*out)[p - p0 - 1])) { why = "history"; return false; }
                }
                if (mode != 3 && (!r.dspark_window.ready(pos) || r.dspark_window.predicted != next)) {
                    why = "DSpark window not committed";
                    return false;
                }
                out->resize(N);
                return true;
            };
            const std::vector<int32_t> want(ref.begin(), ref.begin() + N);
            std::array<std::vector<int32_t>, 4> got;
            std::array<unsigned, 4> scalar_subs{}, rows{};
            for (int mode = 0; mode < 4; ++mode) {
                CHECK(drive(mode, &got[mode], &scalar_subs[mode], &rows[mode]));
                CHECK(got[mode] == want);
            }
            CHECK(scalar_subs[0] == 0 && scalar_subs[1] == 0 && rows[1] >= 5 && scalar_subs[2] > 0);
            cpu->corrupt_scalar_only = true;
            for (int mode = 0; mode < 4; ++mode) CHECK(drive(mode, &got[mode], &scalar_subs[mode], &rows[mode]) || mode >= 2);
            cpu->corrupt_scalar_only = false;
            CHECK(got[0] == want && got[1] == want && scalar_subs[1] == 0);
            CHECK(got[2] != want && got[3] != want);
            setenv("VJ_DS41_DEPTH_GOV_RAW_STEP", "1", 1);
            CHECK(!e.depth_gov_verify_row_ok(r, p0));
            // Commit a partial verify, eight scalar roots (multiple ring wraps),
            // then submit a real filtered proposal against the new boundary.
            for (auto& mem : cpu->buffers) {
                mem.cache.history[p0 - 1] = 0;
                for (uint32_t p = p0 - 3; p < p0; ++p) mem.cache.kv[p % 3] = p;
            }
            r.dspark_window = {p0, 0, 3};
            CHECK(e.step_batch(r, 3, {ref[0], ref[1] ^ 1}, p0, &accepted, &next, &why));
            CHECK(accepted.size() == 1 && next == ref[1]);
            const unsigned proposals_before = cpu->proposals, batches_before = cpu->batches;
            for (unsigned j = 2; j < 10; ++j) {
                CHECK(e.step(r, next, p0 + j, &next, &why));
                CHECK(next == ref[j] && r.dspark_window.ready(p0 + j + 1));
                CHECK(r.dspark_window.consumed == ref[j - 1] && r.dspark_window.predicted == next);
                CHECK(e.prefix_cache_anchor_flags(r, p0 + j + 1) == prefix12g::kAnchorDsparkSeeded);
            }
            CHECK(cpu->batches == batches_before && cpu->proposals == proposals_before);
            CHECK(e.run_token_program(r, next, p0 + 9, nullptr, &why, false, false, true));
            CHECK(cpu->proposals == proposals_before + 3);
            CHECK(e.step_batch(r, next, {ref[10], ref[11]}, p0 + 10, &accepted, &next, &why));
            CHECK(accepted.size() == 2 && next == ref[12] && r.dspark_window.ready(p0 + 13));
            for (const auto& mem : cpu->buffers) {
                for (unsigned j = 1; j < 13; ++j) CHECK(mem.cache.history[p0 + j] == uint32_t(ref[j - 1]));
                for (unsigned j = 10; j < 13; ++j) CHECK(mem.cache.kv[(p0 + j) % 3] == p0 + j);
            }
            std::puts("TP3 mock: partial verify -> scalar x8 -> DSpark -> verify matches greedy IDs and ring");
            unsetenv("VJ_DS41_DEPTH_GOV_RAW_STEP");
            CHECK(e.depth_gov_verify_row_ok(r, p0) && !e.depth_gov_verify_row_ok(r, e.context_capacity() - 1u));
            setenv("VJ_DS41_VERIFY_M1_K0", "1", 1);
            CHECK(e.depth_gov_verify_row_ok(r, e.context_capacity() - 1u));
            cpu->corrupt_scalar_only = true;
            const unsigned proposals0 = cpu->proposals;
            CHECK(drive(1, &got[1], &scalar_subs[1], &rows[1]));
            CHECK(got[1] == want && !scalar_subs[1] && rows[1] >= 5);
            // Same root and KV/Engram prefix; reject the first speculative token at both widths.
            // Compare all 32 FP32 body outputs per rank, not just the head winner.
            for (unsigned j = 0; j < 32; ++j) {
                std::array<std::array<float, 32>, 3> baseline{};
                const uint32_t pos = p0 + j;
                const int32_t expected = (j + 3 * 7 + pos) % 32;
                for (unsigned m : {6u, 2u, 1u}) {
                    for (auto& mem : cpu->buffers) {
                        mem.cache = {};
                        mem.cache.history[pos - 1] = 7;
                        for (unsigned p = pos - 3; p < pos; ++p) mem.cache.kv[p % 3] = p;
                        std::fill_n(mem.batch, 132 * 6, -99.f);
                    }
                    r.dspark_window = {pos, 7, int32_t(j)};
                    std::vector<int32_t> accepted;
                    int32_t y = -1;
                    const unsigned heads = cpu->batches, steps = cpu->steps;
                    if (m == 1) {
                        // A correct guess would be accepted by the M=2 fallback.
                        CHECK(e.depth_gov_zero_step(r, j, expected, pos, &accepted, &y, &why));
                    } else {
                        CHECK(e.step_batch(r, j, std::vector<int32_t>(m - 1, expected ^ 1), pos, &accepted, &y, &why));
                    }
                    CHECK(r.last_verify_batched && accepted.empty() && y == expected);
                    CHECK(cpu->batches == heads + 3 * m && cpu->steps == steps && cpu->proposals == proposals0);
                    CHECK(r.dspark_window.ready(pos + 1) && r.dspark_window.predicted == y);
                    for (unsigned t : r.ranks) {
                        const auto& mem = cpu->buffers[t];
                        const float* row = mem.batch + 36 * 6 + 32;
                        if (m == 6) std::copy_n(row, 32, baseline[t].data());
                        CHECK(!std::memcmp(row, baseline[t].data(), 32 * sizeof(float)));
                        CHECK(mem.cache.kv[pos % 3] == pos);
                        if (m == 1) CHECK(mem.batch[36 * 6 + 96 + 32] == -99.f);
                    }
                }
            }
            cpu->corrupt_scalar_only = false;
            unsetenv("VJ_DS41_VERIFY_M1_K0");
            std::puts("M=1 vs M=2,6 row zero: 32/32 IDs, TP3 FP32 body bytes equal, no scalar/proposal/dummy");
            std::printf("DEPTH_GOV k=0: %u M=1 verify rows, 0 scalar submissions, %u/%u tokens == DEPTH_GOV=0 == Raw M=1; "
                        "scalar!=batch numerics: legacy k=0 diverges, verify-row k=0 bit-exact\n", rows[1], N, N);
        }
        for (auto& st : r.st) st.ds41_verify = false;
        const unsigned proposals = cpu->proposals;
        CHECK(e.step(r, 8, 49, &next, &why, false, false));
        CHECK(cpu->proposals == proposals);
        std::puts("DS41 TP3 synthetic Engram/KV: 16/16 IDs, 12/12 prefixes, peer status and malformed AQL rejected");
        return 0;
    }
};
} // namespace vegajet::vmengine
int main() { return vegajet::vmengine::Ds41PrefillSafetyTest::run(); }
