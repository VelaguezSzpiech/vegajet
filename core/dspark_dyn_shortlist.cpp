// SPDX-License-Identifier: AGPL-3.0-only
#include "core/dspark_dyn_shortlist.hpp"

#include "ops/kernels/vj_dspark_straight_abi.hpp"
#include "ops/kernels/vj_dspark_ultra_v2.hpp"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <unordered_map>
#include <unordered_set>

namespace vegajet::dspark {
namespace {

constexpr uint32_t kAbsent = 0xFFFFFFFFu;

bool fail(std::string* err, const std::string& m) {
    if (err) *err = m;
    return false;
}

bool env_explicit_on(const char* (*gv)(const char*), const char* name) {
    const char* v = gv ? gv(name) : std::getenv(name);
    if (!v || !*v) return false;
    const std::string s(v);
    return s == "1" || s == "on" || s == "true" || s == "yes";
}

}  // namespace

DynConfig dyn_config_from_env(const char* (*getenv_fn)(const char*)) {
    DynConfig c;
    c.enabled = env_explicit_on(getenv_fn, kDynEnvVar);
    const char* mv = getenv_fn ? getenv_fn(kDynMaxInjectEnvVar) : std::getenv(kDynMaxInjectEnvVar);
    if (mv && *mv) {
        char* end = nullptr;
        errno = 0;
        const long parsed = std::strtol(mv, &end, 10);
        if (end != mv && *end == '\0' && errno == 0 && parsed >= 0) {
            c.max_inject = static_cast<uint32_t>(std::min<long>(parsed, static_cast<long>(kShortlistRows)));
        }
    }
    return c;
}

std::vector<uint32_t> eviction_slots(const Shortlist& base) {
    std::vector<uint32_t> out;
    if (!base.n || base.ids.size() != base.n || base.inverse.size() != base.vocab) return out;
    out.reserve(base.n);
    if (base.freq_order.size() == base.n) {
        // Text frequency table: freq_order is most-frequent first, so walk it backwards.
        for (size_t k = base.freq_order.size(); k-- > 0;) {
            const uint32_t id = base.freq_order[k];
            if (id >= base.vocab || protected_id(id)) continue;
            const uint32_t row = base.inverse[id];
            if (row != kAbsent && row < base.n && base.ids[row] == id) out.push_back(row);
        }
        if (!out.empty()) return out;
    }
    // Binary DSPK image (no frequency metadata): deterministic fallback, highest token ids first.
    for (uint32_t row = base.n; row-- > 0;) {
        const uint32_t id = base.ids[row];
        if (!protected_id(id)) out.push_back(row);
    }
    return out;
}

static bool select_rows(const Shortlist& base, const std::vector<int32_t>& context, const DynConfig& cfg,
                        const std::vector<uint32_t>& slots, DynPlan* out, std::string* err,
                        const std::vector<bool>* base_hits = nullptr, const std::vector<RowSwap>* resident = nullptr) {
    if (!out) return fail(err, "null output");
    *out = DynPlan{};
    if (!base.n || !base.vocab || !base.n_ranks || base.ids.size() != base.n ||
        base.inverse.size() != base.vocab || base.rank_offset.size() != base.n_ranks ||
        base.rank_count.size() != base.n_ranks || base.rank_rows.size() != base.n_ranks)
        return fail(err, "malformed base shortlist");
    for (uint32_t r = 0; r < base.n_ranks; ++r)
        if (base.rank_rows[r].size() != base.rank_count[r]) return fail(err, "base rank_rows count mismatch");
    if (!balanced(base)) return fail(err, "base shortlist stripes are not balanced");

    // Count unique prompt/context ids and remember their first-seen order.
    std::unordered_map<uint32_t, std::pair<uint32_t, uint32_t>> seen;  // id -> {count, last index}
    seen.reserve(context.size() * 2u + 8u);
    for (size_t i = 0; i < context.size(); ++i) {
        const int32_t t = context[i];
        if (t < 0 || static_cast<uint32_t>(t) >= base.vocab) continue;
        auto it = seen.find(static_cast<uint32_t>(t));
        if (it == seen.end())
            seen.emplace(static_cast<uint32_t>(t), std::make_pair(1u, static_cast<uint32_t>(i)));
        else {
            ++it->second.first;
            it->second.second = static_cast<uint32_t>(i);
        }
    }
    // Reserve both the row and its budget credit before ranking new candidates.
    // Even a later hit on the displaced base id cannot reclaim a protected row.
    DynPlan p;
    std::unordered_set<uint32_t> locked_ids, locked_rows;
    uint32_t blocked_hits = 0;
    if (resident) {
        for (const auto& sw : *resident) {
            if (!protected_id(sw.new_id)) continue;
            locked_ids.insert(sw.new_id);
            locked_rows.insert(sw.row);
            p.swaps.push_back(sw);
            p.injected.push_back(sw.new_id);
            seen.try_emplace(sw.new_id, 1u, 0u);
            if (seen.count(sw.old_id)) ++blocked_hits;
        }
    }
    if (p.swaps.size() > cfg.max_inject) return fail(err, "budget below protected resident count");
    std::vector<uint32_t> missing = p.injected;
    missing.reserve(seen.size());
    for (const auto& kv : seen)
        if (base.inverse[kv.first] == kAbsent && !locked_ids.count(kv.first)) missing.push_back(kv.first);
    // Priority: repeated prompt terms first, then the most recently seen, then lower id.
    std::sort(missing.begin() + p.injected.size(), missing.end(), [&](uint32_t a, uint32_t b) {
        // A frequency table need not contain every protected id. Once injected, retain it too.
        if (protected_id(a) != protected_id(b)) return protected_id(a);
        const auto& ca = seen.at(a);
        const auto& cb = seen.at(b);
        if (ca.first != cb.first) return ca.first > cb.first;
        if (ca.second != cb.second) return ca.second > cb.second;
        return a < b;
    });

    const size_t take = cfg.enabled ? std::min<size_t>(cfg.max_inject, missing.size()) : 0u;

    p.vocab = base.vocab;
    p.n = base.n;
    p.n_ranks = base.n_ranks;
    p.requested = missing;
    p.prompt_tokens = static_cast<uint32_t>(context.size());
    p.prompt_unique = static_cast<uint32_t>(seen.size());
    p.prompt_missing = static_cast<uint32_t>(missing.size());

    p.injected.reserve(take);
    p.swaps.reserve(take);
    for (uint32_t row : slots) {
        if (p.swaps.size() == take) break;
        if (row >= base.n) return fail(err, "invalid eviction slot");
        const uint32_t old_id = base.ids[row];
        // Missing was computed against the base. Evicting a prompt hit here
        // silently loses it: it cannot be in the injection queue.
        if (locked_rows.count(row) || seen.count(old_id) || (base_hits && (*base_hits)[row])) continue;
        const uint32_t new_id = missing[p.swaps.size()];
        if (protected_id(old_id)) return fail(err, "eviction slot holds a protected id " + std::to_string(old_id));
        // Find owning rank stripe.
        uint32_t rank = 0;
        while (rank + 1u < p.n_ranks && row >= base.rank_offset[rank + 1u]) ++rank;
        p.swaps.push_back({row, rank, row - base.rank_offset[rank], old_id, new_id});
        p.injected.push_back(new_id);
    }
    if (cfg.enabled) p.dropped.assign(missing.begin() + p.swaps.size(), missing.end());
    p.evicted_non_protected = static_cast<uint32_t>(p.swaps.size());
    p.prompt_newly_covered = p.prompt_unique - p.prompt_missing - blocked_hits + uint32_t(p.swaps.size());
    std::sort(p.swaps.begin(), p.swaps.end(), [](const RowSwap& a, const RowSwap& b) { return a.row < b.row; });
    *out = std::move(p);
    return true;
}

static void diff_resident(const std::vector<RowSwap>& resident, const std::vector<RowSwap>& want,
                          std::vector<RowSwap>* delta) {
    delta->clear();
    size_t i = 0, j = 0;
    while (i < resident.size() || j < want.size()) {
        if (j == want.size() || (i < resident.size() && resident[i].row < want[j].row)) {
            RowSwap restore = resident[i++];
            std::swap(restore.old_id, restore.new_id);
            delta->push_back(restore);
        } else {
            RowSwap next = want[j++];
            if (i < resident.size() && resident[i].row == next.row) next.old_id = resident[i++].new_id;
            if (next.old_id != next.new_id) delta->push_back(next);
        }
    }
}

bool plan_delta(const Shortlist& base, const std::vector<uint32_t>& slots,
                const std::vector<RowSwap>& resident, const std::vector<int32_t>& context,
                const DynConfig& cfg, DynPlan* plan, std::vector<RowSwap>* delta, std::string* err) {
    if (!delta || !select_rows(base, context, cfg, slots, plan, err)) return false;
    diff_resident(resident, plan->swaps, delta);
    return true;
}

uint32_t DynHistory::resume_position(uint32_t restored, const std::vector<int32_t>& prompt) const {
    // Misses and requests describe the entire sequence, not a shorter cache anchor.
    if (!restored || restored != sequence.size() || restored > prompt.size()) return 0;
    return std::equal(sequence.begin(), sequence.end(), prompt.begin()) ? restored : 0;
}

void DynHistory::observe(int32_t token, const std::vector<uint8_t>& present, const DynConfig& cfg) {
    const uint32_t id = static_cast<uint32_t>(token);
    if (!cfg.enabled || id >= present.size()) return;
    sequence.push_back(token);
    if (!cfg.max_inject || present[id]) return;
    if (misses.empty()) misses.resize(present.size());
    if (misses[id] == 0) misses[id] = 1;
    else if (misses[id] == 1 && pending.size() < cfg.max_inject) {
        misses[id] = 2;
        pending.push_back(token);
    }
}

bool DynHistory::plan(const Shortlist& base, const std::vector<uint32_t>& slots,
                      const std::vector<RowSwap>& resident, uint32_t pos, const std::vector<int32_t>& prompt,
                      const DynConfig& cfg, DynPlan* out, std::vector<RowSwap>* delta, std::string* err) {
    if (!pos || !cfg.enabled) *this = {};
    if (!cfg.enabled) return plan_delta(base, slots, resident, {}, cfg, out, delta, err);
    if (!delta || base.inverse.size() != base.vocab) return fail(err, "invalid history plan inputs");
    // A direct suffix rewrite also needs a clean policy. Empty decode flushes
    // can lag the last emitted token and must preserve its observation.
    if (!prompt.empty() && pos < sequence.size()) {
        std::vector<int32_t> full(sequence.begin(), sequence.begin() + pos);
        full.insert(full.end(), prompt.begin(), prompt.end());
        return plan(base, slots, resident, 0, full, cfg, out, delta, err);
    }
    base_hits.resize(base.n);
    // Older requests count once, with ties going to newer turns. Keep the current
    // prompt's actual multiplicities. A recurring evicted base id pins its original row.
    std::vector<int32_t> context(retained.rbegin(), retained.rend());
    context.insert(context.end(), pending.begin(), pending.end());
    context.insert(context.end(), prompt.begin(), prompt.end());
    for (uint32_t id : context) {
        if (id >= base.vocab) continue;
        const uint32_t row = base.inverse[id];
        if (row < base.n) base_hits[row] = true;
    }
    if (!select_rows(base, context, cfg, slots, out, err, &base_hits, pos ? &resident : nullptr)) return false;

    // Priority chooses membership, not placement. Preserve resident ids on still-eligible
    // tail rows so adding one token doesn't rotate the entire compact head.
    auto& want = out->swaps;
    if (pos && !resident.empty()) {
        std::unordered_map<uint32_t, size_t> index;
        for (size_t i = 0; i < want.size(); ++i) index.emplace(want[i].new_id, i);
        size_t i = 0;
        for (const auto& old : resident) {
            while (i < want.size() && want[i].row < old.row) ++i;
            if (i == want.size()) break;
            if (want[i].row != old.row) continue;
            auto it = index.find(old.new_id);
            if (it == index.end()) continue;
            const size_t j = it->second;
            std::swap(want[i].new_id, want[j].new_id);
            index.at(want[j].new_id) = j;
            it->second = i;
        }
    }
    diff_resident(resident, want, delta);
    sequence.insert(sequence.end(), prompt.begin(), prompt.end());
    retained = out->injected;
    for (int32_t id : pending) misses[id] = 0;
    for (const auto& sw : *delta) if (!misses.empty()) misses[sw.new_id] = 0;
    pending.clear();
    return true;
}

bool build_plan(const Shortlist& base, const std::vector<int32_t>& context, const DynConfig& cfg,
                DynPlan* out, std::string* err) {
    if (!out) return fail(err, "null output");
    DynPlan p;
    if (!select_rows(base, context, cfg, eviction_slots(base), &p, err)) return false;
    p.rank_offset = base.rank_offset;
    p.rank_count = base.rank_count;
    p.ids = base.ids;
    p.inverse = base.inverse;
    for (const auto& sw : p.swaps) {
        p.ids[sw.row] = sw.new_id;
        p.inverse[sw.old_id] = kAbsent;
        p.inverse[sw.new_id] = sw.row;
    }

    p.rank_rows.assign(p.n_ranks, {});
    for (uint32_t r = 0; r < p.n_ranks; ++r) {
        p.rank_rows[r].reserve(p.rank_count[r]);
        const uint32_t off = p.rank_offset[r];
        for (uint32_t i = 0; i < p.rank_count[r]; ++i) p.rank_rows[r].push_back(p.ids[off + i]);
    }

    if (!validate_plan(base, p, err)) return false;
    *out = std::move(p);
    return true;
}

bool validate_plan(const Shortlist& base, const DynPlan& plan, std::string* err) {
    if (plan.vocab != base.vocab || plan.n != base.n || plan.n_ranks != base.n_ranks)
        return fail(err, "plan geometry differs from base");
    if (plan.ids.size() != plan.n || plan.inverse.size() != plan.vocab)
        return fail(err, "plan ids/inverse size mismatch");
    if (plan.rank_offset != base.rank_offset || plan.rank_count != base.rank_count)
        return fail(err, "plan rank offsets/counts differ from base");
    if (!balanced(base)) return fail(err, "base stripes are not balanced");
    // Per-rank slices and balanced divide.
    if (plan.rank_rows.size() != plan.n_ranks) return fail(err, "plan rank_rows size mismatch");
    uint64_t covered = 0;
    for (uint32_t r = 0; r < plan.n_ranks; ++r) {
        if (plan.rank_rows[r].size() != plan.rank_count[r]) return fail(err, "plan rank_rows count mismatch");
        if (!plan.rank_count[r]) return fail(err, "plan rank has zero rows");
        for (uint32_t i = 0; i < plan.rank_count[r]; ++i)
            if (plan.rank_rows[r][i] != plan.ids[plan.rank_offset[r] + i])
                return fail(err, "plan rank_rows disagrees with ids slice");
        covered += plan.rank_count[r];
    }
    if (covered != plan.n) return fail(err, "plan rank counts do not sum to n");
    // Bijection: ids unique, in range, inverse[ids[row]] == row, present count == n.
    std::vector<uint8_t> seen(plan.vocab, 0);
    for (uint32_t row = 0; row < plan.n; ++row) {
        const uint32_t id = plan.ids[row];
        if (id >= plan.vocab) return fail(err, "plan id out of vocabulary at row " + std::to_string(row));
        if (seen[id]) return fail(err, "plan has duplicate id " + std::to_string(id));
        seen[id] = 1;
        if (plan.inverse[id] != row) return fail(err, "plan inverse map disagrees at id " + std::to_string(id));
    }
    // Fast equivalent of counting present entries: any inverse entry not covered by the row map is an error.
    // (The row loop above checked every row's inverse; this scan catches extra stale non-absent entries.)
    uint64_t present = 0;
    for (uint32_t t = 0; t < plan.vocab; ++t) {
        if (plan.inverse[t] == kAbsent) continue;
        ++present;
        if (plan.inverse[t] >= plan.n || plan.ids[plan.inverse[t]] != t)
            return fail(err, "plan inverse round-trip failed at id " + std::to_string(t));
    }
    if (present != plan.n) return fail(err, "plan inverse holds wrong number of ids");
    // Protected ids from the base must survive unchanged (only the two protected ranges, not the whole vocab).
    const auto keep_protected = [&](uint32_t lo, uint32_t hi) -> bool {
        const uint32_t end = std::min<uint32_t>(hi, base.vocab - 1u);
        for (uint32_t id = lo; id <= end; ++id) {
            if (base.inverse[id] == kAbsent) continue;
            if (plan.inverse[id] == kAbsent)
                return fail(err, "plan evicted protected id " + std::to_string(id));
        }
        return true;
    };
    if (!keep_protected(0u, kProtectByteMax)) return false;
    if (base.vocab > kProtectCtrlMin && !keep_protected(kProtectCtrlMin, kProtectCtrlMax)) return false;
    // Every injected id (and every requested id when not budget-dropped) must be present.
    for (uint32_t id : plan.injected)
        if (id >= plan.vocab || plan.inverse[id] == kAbsent)
            return fail(err, "plan injected id missing from shortlist: " + std::to_string(id));
    for (uint32_t id : plan.dropped)
        if (id >= plan.vocab) return fail(err, "plan dropped id out of vocabulary");
    return true;
}

bool diff_swaps(const Shortlist& base, const std::vector<uint32_t>& desired_ids,
                const std::vector<uint32_t>& current_ids, std::vector<RowSwap>* out, std::string* err) {
    if (!out) return fail(err, "null output");
    out->clear();
    if (desired_ids.size() != base.n || current_ids.size() != base.n)
        return fail(err, "diff layout size differs from shortlist n");
    out->reserve(std::min(desired_ids.size(), current_ids.size()));
    for (uint32_t row = 0; row < base.n; ++row) {
        const uint32_t cur = current_ids[row];
        const uint32_t want = desired_ids[row];
        if (cur == want) continue;
        uint32_t rank = 0;
        while (rank + 1u < base.n_ranks && row >= base.rank_offset[rank + 1u]) ++rank;
        out->push_back({row, rank, row - base.rank_offset[rank], cur, want});
    }
    return true;
}

bool gather_swapped_rows(const std::vector<RowPlane>& code_planes,
                         const std::vector<RowPlane>& scale_planes, uint64_t code_rb, uint64_t scale_rb,
                         const std::vector<RowSwap>& swaps, std::vector<RowUpdate>* out, std::string* err) {
    if (!out) return fail(err, "null output");
    out->clear();
    if (!code_rb || !scale_rb) return fail(err, "zero row bytes");
    out->reserve(swaps.size());
    std::vector<uint32_t> one(1u);
    for (const RowSwap& sw : swaps) {
        RowUpdate u;
        u.row = sw.row;
        u.rank = sw.rank;
        u.local_row = sw.local_row;
        u.old_id = sw.old_id;
        u.new_id = sw.new_id;
        u.code.assign(static_cast<size_t>(code_rb), 0u);
        u.scale.assign(static_cast<size_t>(scale_rb), 0u);
        one[0] = sw.new_id;
        if (!gather_plane(code_planes, one, code_rb, u.code.data(), u.code.size()))
            return fail(err, "cannot gather lm_head code row for id " + std::to_string(sw.new_id));
        if (!gather_plane(scale_planes, one, scale_rb, u.scale.data(), u.scale.size()))
            return fail(err, "cannot gather lm_head scale row for id " + std::to_string(sw.new_id));
        out->push_back(std::move(u));
    }
    return true;
}

bool pack_bias_row(const uint8_t* src_f32, uint32_t cols, uint32_t local_row, uint32_t rank_rows,
                   unsigned format, BiasRowUpdate* out, std::string* err) {
    if (!src_f32 || !cols || !rank_rows || local_row >= rank_rows || !out)
        return fail(err, "invalid Markov bias row geometry");
    if (format == 0u) format = vjdsparkstraight::Wave64;
    *out = BiasRowUpdate{};
    out->format = format;
    const uint64_t n = static_cast<uint64_t>(rank_rows) * cols;
    if (format == vjdsparkstraight::BF16) {
        std::vector<uint8_t> code(static_cast<size_t>(cols) * 2u);
        for (uint32_t j = 0; j < cols; ++j) {
            uint32_t u;
            std::memcpy(&u, src_f32 + static_cast<size_t>(j) * 4u, 4u);
            if (u & 0xFFFFu) return fail(err, "Markov bias BF16 row is not exactly BF16-representable");
            const uint16_t hi = static_cast<uint16_t>(u >> 16);
            std::memcpy(code.data() + static_cast<size_t>(j) * 2u, &hi, 2u);
        }
        out->code_off = static_cast<uint64_t>(local_row) * cols * 2u;
        out->code = std::move(code);
        return true;
    }
    if (format == vjdsparkv2::kQ8Exact) {
        if (cols % 32u) return fail(err, "Markov bias Q8Exact row needs cols % 32 == 0");
        const uint32_t blocks = cols / 32u;
        std::vector<uint8_t> code(cols, 0u);
        std::vector<uint8_t> scale(static_cast<size_t>(blocks) * 4u, 0u);
        for (uint32_t b = 0; b < blocks; ++b) {
            float x[32];
            std::memcpy(x, src_f32 + static_cast<size_t>(b) * 32u * 4u, sizeof x);
            float mx = 0.0f;
            for (float v : x) {
                if (!std::isfinite(v)) return fail(err, "Markov bias Q8Exact row has non-finite value");
                mx = std::max(mx, std::abs(v));
            }
            bool exact = false;
            for (unsigned peak = 8u; peak && !exact; --peak) {
                const float s = mx ? mx / static_cast<float>(peak) : 1.0f;
                if (!std::isnormal(s)) continue;
                exact = true;
                for (unsigned j = 0; j < 32u; ++j) {
                    const int q = x[j] == 0.0f && std::signbit(x[j]) ? -128 : static_cast<int>(std::round(x[j] / s));
                    const float y = q == -128 ? -0.0f : static_cast<float>(q) * s;
                    if (std::memcmp(&x[j], &y, 4u) != 0) { exact = false; break; }
                    code[static_cast<size_t>(b) * 32u + j] = static_cast<uint8_t>(q);
                }
                if (exact) std::memcpy(scale.data() + static_cast<size_t>(b) * 4u, &s, 4u);
            }
            if (!exact) return fail(err, "Markov bias Q8Exact row is not exact in this encoding");
        }
        out->code_off = static_cast<uint64_t>(local_row) * cols;
        out->scale_off = n + static_cast<uint64_t>(local_row) * blocks * 4u;
        out->code = std::move(code);
        out->scale = std::move(scale);
        return true;
    }
    // Wave64 / plain F32 compact image.
    out->code_off = static_cast<uint64_t>(local_row) * cols * 4u;
    out->code.assign(src_f32, src_f32 + static_cast<size_t>(cols) * 4u);
    return true;
}

bool stage_rows(const CachedHead& head, const std::vector<CompactTarget>& targets,
                const std::vector<RowSwap>& delta, std::vector<RowWrite>* writes, std::string* err) {
    if (!writes || !head.code_rb || !head.scale_rb || head.scale_rb % 4)
        return fail(err, "invalid or non-dword head stride");
    writes->clear();
    writes->reserve(delta.size() * 5);
    for (const auto& sw : delta) {
        if (sw.rank >= targets.size()) return fail(err, "invalid destination rank");
        const auto& dst = targets[sw.rank];
        const uint64_t row = sw.local_row, id = sw.new_id;
        if (row >= dst.rows || id >= head.codes.size() / head.code_rb || id >= head.scales.size() / head.scale_rb)
            return fail(err, "head row outside image");
        const auto copy = [&](uint64_t va, const uint8_t* src, size_t bytes) {
            writes->push_back({sw.rank, va, {src, src + bytes}});
        };
        copy(dst.code_va + row * head.code_rb, head.codes.data() + id * head.code_rb, head.code_rb);
        copy(dst.scale_va + row * head.scale_rb, head.scales.data() + id * head.scale_rb, head.scale_rb);
        for (const auto& b : dst.biases) {
            const uint64_t rb = uint64_t(b.cols) * 4;
            if (!b.source || !rb || id >= b.source->size() / rb) return fail(err, "bias row outside image");
            BiasRowUpdate bu;
            if (!pack_bias_row(b.source->data() + id * rb, b.cols, sw.local_row, dst.rows, b.format, &bu, err))
                return false;
            writes->push_back({sw.rank, b.va + bu.code_off, std::move(bu.code)});
            if (!bu.scale.empty()) writes->push_back({sw.rank, b.va + bu.scale_off, std::move(bu.scale)});
        }
        copy(dst.map_va + row * 4, reinterpret_cast<const uint8_t*>(&sw.new_id), 4);
    }
    return true;
}

}  // namespace vegajet::dspark
