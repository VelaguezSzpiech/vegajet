// SPDX-License-Identifier: AGPL-3.0-only
#include "core/vm_dataflow.hpp"
#include "core/ds41_verify_rows.hpp"

#include <algorithm>
#include <set>

namespace vegajet::vmflow {

namespace {

std::vector<std::string> split_list(const std::string& s) {
    std::vector<std::string> out;
    size_t at = 0;
    while (at < s.size()) {
        size_t c = s.find(',', at);
        if (c == std::string::npos) c = s.size();
        if (c > at) out.push_back(s.substr(at, c - at));
        at = c + 1;
    }
    return out;
}

std::string qualify(const std::string& n, int32_t layer) {
    if (n.empty() || n[0] == '$' || n[0] == '!') return n;
    return (layer < 0 ? std::string("H.") : "L" + std::to_string(layer) + ".") + n;
}

std::string base_of(const std::string& q) {
    if (!q.empty() && (q[0] == '$' || q[0] == '!')) return q.substr(1);
    const size_t dot = q.find('.');
    return dot == std::string::npos ? q : q.substr(dot + 1);
}

}  // namespace

const Value* Flow::find(const OpFlow& op, const std::string& base) const {
    for (const auto* list : {&op.writes, &op.reads})
        for (const auto& n : *list)
            if (base_of(n) == base) {
                const auto it = values.find(n);
                return it == values.end() ? nullptr : &it->second;
            }
    return nullptr;
}

Flow analyze(const vmplan::TokenPlan& plan, const std::vector<std::string>& host_writes) {
    Flow f;
    uint32_t phase = 0;
    for (const auto& h : host_writes) {
        Value v;
        v.name = h;
        v.base = base_of(h);
        f.values[h] = v;  // def = last = phase 0 (host, before the first launch)
    }
    // pending[name] = the op index that wrote the current version and whether it has been read since
    struct Pending { size_t writer = 0; bool read = true; bool host = false; };
    std::map<std::string, Pending> pending;
    for (const auto& h : host_writes) pending[h] = {0, false, true};
    for (size_t li = 0; li < plan.launches.size(); ++li) {
        const auto& l = plan.launches[li];
        ++phase;  // a launch boundary orders everything
        // per-phase hazard tracking
        std::map<std::string, size_t> written_in_phase, touched_in_phase;
        const auto new_phase = [&] { written_in_phase.clear(); touched_in_phase.clear(); };
        for (size_t i = 0; i < l.ops.size(); ++i) {
            const vm::Opcode op = l.ops[i];
            if (op == vm::GridBarrier) {
                ++phase;
                new_phase();
                continue;
            }
            const std::string where = std::string(vmplan::kernel_name(l.kernel)) + " layer " + std::to_string(l.layer) +
                                      " op " + std::to_string(op) + " (#" + std::to_string(i) + ")";
            if (i >= l.io.size() || l.io[i].empty()) {
                f.unannotated.push_back(where);
                continue;
            }
            const std::string& spec = l.io[i];
            const size_t lt = spec.find('<');
            OpFlow o;
            o.launch = li;
            o.index = i;
            o.phase = phase;
            o.op = op;
            for (const auto& n : split_list(spec.substr(0, lt))) o.writes.push_back(qualify(n, l.layer));
            if (lt != std::string::npos)
                for (const auto& n : split_list(spec.substr(lt + 1))) o.reads.push_back(qualify(n, l.layer));
            const size_t me = f.ops.size();
            for (const auto& r : o.reads) {
                auto it = f.values.find(r);
                if (it == f.values.end()) {
                    f.errors.push_back(where + " reads " + r + " before anything writes it");
                    continue;
                }
                it->second.last = std::max(it->second.last, phase);
                pending[r].read = true;
                if (written_in_phase.count(r) && written_in_phase[r] != me)
                    f.errors.push_back(where + " reads " + r + " in the same phase another op writes it");
                touched_in_phase[r] = me;
            }
            for (const auto& w : o.writes) {
                const bool in_place = std::find(o.reads.begin(), o.reads.end(), w) != o.reads.end();
                auto pit = pending.find(w);
                if (pit != pending.end() && !pit->second.read && !in_place && w[0] != '!')
                    f.errors.push_back(where + " overwrites " + w + " before anything read the previous value (" +
                                       (pit->second.host ? std::string("host write") : "op #" + std::to_string(pit->second.writer)) + ")");
                if ((touched_in_phase.count(w) && touched_in_phase[w] != me) || (written_in_phase.count(w) && written_in_phase[w] != me))
                    f.errors.push_back(where + " writes " + w + " in the same phase another op touches it");
                written_in_phase[w] = me;
                touched_in_phase[w] = me;
                auto vit = f.values.find(w);
                if (vit == f.values.end()) {
                    Value v;
                    v.name = w;
                    v.base = base_of(w);
                    v.layer = w[0] == '$' || w[0] == '!' ? -1 : l.layer;
                    v.launch = (w[0] == '$' || w[0] == '!') ? SIZE_MAX : li;
                    v.def = phase;
                    v.last = phase;
                    f.values[w] = v;
                } else {
                    vit->second.last = std::max(vit->second.last, phase);
                }
                pending[w] = {me, false, false};
            }
            f.ops.push_back(o);
        }
    }
    for (const auto& [n, p] : pending)  // invariant 2 at the end of the token
        if (!p.read && n[0] != '!' && n[0] != '$')
            f.errors.push_back(n + " is written (" + (p.host ? std::string("host") : "op #" + std::to_string(p.writer)) +
                               ") but never read");
    // token-global values live across the whole token
    for (auto& [n, v] : f.values)
        if (n[0] == '$') {
            v.def = 0;
            v.last = phase;
        }
    return f;
}

bool allocate(Flow& f, const std::function<uint64_t(const std::string&, int32_t)>& bytes, uint64_t align,
              std::string* why) {
    std::vector<Value*> order;
    for (auto& [n, v] : f.values) {
        v.bytes = bytes(v.base, v.layer);
        if (v.bytes == 0) {
            if (why) *why = "no size for value " + n;
            return false;
        }
        order.push_back(&v);
    }
    std::sort(order.begin(), order.end(), [](const Value* a, const Value* b) {
        return a->def != b->def ? a->def < b->def : a->name < b->name;  // deterministic
    });
    std::vector<const Value*> placed;
    uint64_t top = 0;
    for (Value* v : order) {
        std::vector<std::pair<uint64_t, uint64_t>> busy;  // byte ranges of placed values v may not reuse
        for (const Value* p : placed) {
            // Two values of ONE launch never share bytes, even when their phases do not overlap. A launch the
            // engine collapses into a straight super-kernel runs its phases in a single dispatch, where only the
            // barriers the kernel author kept apart still separate access -- and a fusion drops the plan's
            // GridBarriers between the ops it merges. Measured on Qwen4-35B-A3B: the allocator put L0.eq at
            // L0.fo + 4096 (eq dies in the down-GEMV phase, the combine writes fo two phases later), the fused MoE
            // then wrote fo rows 1024..2047 over the activation the other workgroups were still reading, and the
            // token changed on all 4 of 4 runs. The same rule is what makes tensor parallel deterministic: at TP=3
            // the layer-3 attention launch (L3.acq/L3.acs, the normalized-and-quantized mixer input) shared bytes
            // with L3.aq (the Q8 activation the Q/K/V GEMV reads) and L3.oq, so the first full-attention layer
            // produced a different qg_out on every run and the token diverged in 3 of 3 cold processes; TP=2 was
            // clean only because a different shard size happened to lay the arena out without the overlap, and
            // 1/4 became 4/4 at TP=3 once this rule was in place. Reuse ACROSS launches stays legal: those are
            // separate dispatches and the AQL queue orders them (core/vm_aql.hpp:5).
            const bool same_launch = v->launch != SIZE_MAX && v->launch == p->launch;
            if (same_launch || !(p->last < v->def || v->last < p->def))
                busy.push_back({p->offset, p->offset + p->bytes});
        }
        std::sort(busy.begin(), busy.end());
        uint64_t off = 0;
        for (const auto& [b, e] : busy) {
            if (off + v->bytes <= b) break;
            off = std::max(off, (e + align - 1) / align * align);
        }
        v->offset = off;
        top = std::max(top, off + v->bytes);
        placed.push_back(v);
    }
    f.arena_bytes = (top + align - 1) / align * align;
    return true;
}

bool check_layout(const Flow& f, std::string* why) {
    std::vector<const Value*> v;
    for (const auto& [n, x] : f.values) v.push_back(&x);
    for (size_t i = 0; i < v.size(); ++i)
        for (size_t j = i + 1; j < v.size(); ++j) {
            const Value& a = *v[i];
            const Value& b = *v[j];
            const bool live = !(a.last < b.def || b.last < a.def);
            // one launch is one dispatch: its phases are only as separate as the kernel keeps them, so its values
            // may not share bytes even when their live ranges do not overlap (see allocate()).
            const bool one_launch = a.launch != SIZE_MAX && a.launch == b.launch;
            const bool bytes = a.offset < b.offset + b.bytes && b.offset < a.offset + a.bytes;
            if (!bytes) continue;
            if (live) {
                if (why) *why = a.name + " and " + b.name + " are live together and share bytes";
                return false;
            }
            if (one_launch) {
                if (why) *why = a.name + " and " + b.name + " belong to one launch and share bytes";
                return false;
            }
        }
    return true;
}

}  // namespace vegajet::vmflow

namespace vegajet::vmengine::ds41rows {

Layout make_layout(const vmflow::Flow& flow, uint64_t scalar, size_t launches, uint64_t align,
                   std::string_view hidden_export, const vmplan::TokenPlan* compact_plan) {
    Layout layout;
    layout.launches.resize(launches);
    // Match the straight DSpark verify probe and replay. Proposal-only temporaries
    // use the scalar arena; keep all shared seed operands and external bindings.
    const auto proposal = [&](size_t li) {
        if (!compact_plan) return false;
        const auto& attrs = compact_plan->launches.at(li).attrs;
        return attrs.count("dspark_straight") && attrs.count("draft_only");
    };
    std::set<std::string> live;
    uint64_t score_capacity = 0;
    bool ordered_scores = true;
    if (compact_plan) for (const auto& op : flow.ops) {
        if (proposal(op.launch)) continue;
        const auto& launch = compact_plan->launches.at(op.launch);
        for (const auto* names : {&op.reads, &op.writes}) for (const auto& name : *names) {
            live.insert(name);
            const auto& v = flow.values.at(name);
            if (v.base == "isc") {
                // Score and select finish ALL rows before the next layer's
                // standalone run. Reserve max(ctx/ratio) rows once; retain each
                // launch's actual row stride, including ratio-two sources.
                ordered_scores &= launch.layer == v.layer && vmplan::is_standalone(launch.kernel);
                score_capacity = std::max(score_capacity, v.bytes);
            }
        }
    }
    // Other scratch uses equal row strides to keep different tokens disjoint
    // even in token-inner segments. Never coalesce
    // different roles, state, host inputs, exports or overlapping lifetimes.
    static const std::set<std::string> scratch = {
        "isc", "an", "fn", "ob", "qh", "ac", "fc", "fo", "fr", "mo", "oa", "iq", "iqf",
        // Layer-local Q/KV projections, Engram projection/gather and K7 intermediates.
        // Equal *physical* widths only (including macro-router padding). Do not
        // pool the exported router IDs/weights or any persistent cache rows.
        "arq", "ars", "qr", "qn", "qq", "qs", "kv", "kvn", "ekv_local", "ekv",
        "lg", "keq", "kes", "kesum",
        // HC post/mix temporaries only; cross-layer carries ($fpost etc.)
        // are token globals, excluded by the layer check below.
        "amx", "apre", "apost", "acomb", "fmx", "fpost", "fcomb"};
    struct Slot { uint64_t offset; std::vector<const vmflow::Value*> users; };
    std::map<std::pair<std::string, uint64_t>, Slot> slots;
    std::map<std::string, Span> bindings;
    for (const auto& [name, value] : flow.values) {
        Span span{scalar + value.offset, value.bytes, layout.bytes_per_token};
        uint64_t capacity = value.bytes;
        if (compact_plan && value.layer >= 0 && name != hidden_export) {
            if (!live.count(name)) continue;
            if (scratch.count(value.base)) {
                if (ordered_scores && value.base == "isc") capacity = score_capacity;
                auto& slot = slots[{value.base, capacity}];
                if (slot.users.empty()) slot.offset = span.offset;
                if (std::all_of(slot.users.begin(), slot.users.end(), [&](const auto* other) {
                        return other->layer != value.layer &&
                               (other->last < value.def || value.last < other->def);
                    })) {
                    span.offset = slot.offset;
                    slot.users.push_back(&value);
                }
            }
        }
        if (span.offset == layout.bytes_per_token)
            layout.bytes_per_token += (capacity + align - 1) / align * align;
        bindings.emplace(name, span);
        if (name[0] == '$' || name == "!logits" || name == "!hnx" || name == hidden_export)
            layout.external.push_back(span);
    }
    for (const auto& op : flow.ops) {
        if (proposal(op.launch)) continue;
        auto& dst = layout.launches[op.launch];
        for (const auto* names : {&op.reads, &op.writes}) {
            for (const auto& name : *names) {
                const auto& span = bindings.at(name);
                if (std::none_of(dst.begin(), dst.end(), [&](const Span& s) { return s.offset == span.offset; }))
                    dst.push_back(span);
            }
        }
    }
    return layout;
}

}  // namespace vegajet::vmengine::ds41rows
