// SPDX-License-Identifier: AGPL-3.0-only
// RMSNorm gamma absorption: shared-image coverage resolved to a fixed point (rmsnorm_absorb::plan_rmsnorm_absorption)
// and the independent post-condition (rmsnorm_absorb::absorption_consistent).
//
// Norm ops with one resolved gamma can share folded images: A -> X,Y; B -> Y,Z; C -> Z,T. A per-consumer veto on T
// rejects C; Z then has a user (C's GEMV) whose activation keeps its gamma, so B must go; Y then loses B's user, so A
// must go as well. A single pass over provisional candidates kept A folding Y while B still applied its own gamma to
// the activation Y multiplies (gamma twice). Every case is run under two label sets: the decisions may not depend on
// names, only on the dataflow, the resolved gamma identity and the per-consumer veto.
#include "core/rmsnorm_absorb.hpp"

#include <cstdio>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace vegajet;

int g_fail = 0;

void check(bool ok, const std::string& what, const std::string& detail = std::string()) {
    std::printf("%s %s%s%s\n", ok ? "ok  " : "FAIL", what.c_str(), detail.empty() ? "" : " -- ", detail.c_str());
    if (!ok) ++g_fail;
}

struct Op {
    vm::Opcode op;
    std::string role;  // "" for barriers / unnamed ops; otherwise prefixed with the label set
    std::string io;
};

struct Graph {
    vmplan::TokenPlan plan;
    vmflow::Flow flow;
    std::vector<size_t> norm_index;  // op index of each norm, in insertion order
};

// One launch: each norm in its own phase, its consumers in the next. Sinks keep every GEMV output alive.
Graph build(const std::string& prefix, const std::vector<std::pair<Op, std::vector<Op>>>& norms) {
    Graph g;
    g.plan.n_layers = 1;
    g.plan.host_writes = {"$x", "$res"};
    vmplan::Launch l;
    l.layer = -1;
    auto add = [&](const Op& o) {
        l.ops.push_back(o.op);
        l.roles.push_back(o.role.empty() ? o.role : prefix + o.role);
        l.io.push_back(o.io);
    };
    auto barrier = [&] { add({vm::GridBarrier, "", ""}); };
    for (const auto& n : norms) {
        g.norm_index.push_back(l.ops.size());
        add(n.first);
        barrier();
        for (const auto& c : n.second) add(c);
        barrier();
    }
    g.plan.launches.push_back(l);
    g.flow = vmflow::analyze(g.plan, g.plan.host_writes);
    return g;
}

// role "W@a:b" -> tensor "W" (a row range of one weight), like the engine's resolver
std::string resolve(int32_t, const std::string& role) {
    const size_t at = role.find('@');
    return at == std::string::npos ? role : role.substr(0, at);
}

struct Result {
    std::vector<bool> absorbed;  // per norm
    std::set<std::string> images;
    bool consistent = false;
    std::string why;
};

Result plan(const Graph& g, const std::string& prefix, const std::set<std::string>& vetoed) {
    const auto ap = rmsnorm_absorb::plan_rmsnorm_absorption(
        g.plan, g.flow, resolve, [&](const std::string& w, const std::string&) { return !vetoed.count(w.substr(prefix.size())); });
    Result r;
    for (size_t i : g.norm_index) r.absorbed.push_back(ap.is_absorbed(0, i));
    for (const auto& kv : ap.weight_to_norm) r.images.insert(kv.first.substr(prefix.size()));
    r.consistent = rmsnorm_absorb::absorption_consistent(g.plan, g.flow, resolve, ap, &r.why);
    return r;
}

std::string str(const Result& r) {
    std::string s = "norms";
    for (bool b : r.absorbed) s += b ? " 1" : " 0";
    s += " images";
    for (const auto& i : r.images) s += " " + i;
    return s;
}

Op norm(vm::Opcode op, const std::string& gamma, const std::string& tag) {
    if (op == vm::ArResRmsQ8) return {op, gamma, tag + "q," + tag + "s,$res<$x,$res"};
    return {op, gamma, tag + "q," + tag + "s<$x"};
}
Op gemv(const std::string& weight, const std::string& tag, int n) {
    return {vm::GemvQ8Dp4a, weight, "!o" + tag + std::to_string(n) + "<" + tag + "q," + tag + "s"};
}

void expect(const std::string& prefix, const char* name, const std::vector<std::pair<Op, std::vector<Op>>>& norms,
            const std::set<std::string>& vetoed, const std::vector<bool>& want_norms, const std::set<std::string>& want_images,
            Result* out = nullptr) {
    const Graph g = build(prefix, norms);
    check(g.flow.ok() && g.flow.unannotated.empty(), prefix + name + ": valid flow", g.flow.errors.empty() ? "" : g.flow.errors[0]);
    const Result r = plan(g, prefix, vetoed);
    check(r.absorbed == want_norms && r.images == want_images, prefix + name, str(r));
    check(r.consistent, prefix + name + ": every folded image has a surviving producer with its gamma", r.why);
    if (out) *out = r;
}

void cases(const std::string& p, std::vector<std::string>* log) {
    const auto A = [&](vm::Opcode op, const char* tag, std::vector<std::string> ws, const char* gamma = "gamma") {
        std::vector<Op> c;
        int n = 0;
        for (const auto& w : ws) c.push_back(gemv(w, tag, n++));
        return std::make_pair(norm(op, gamma, tag), c);
    };
    Result r;
    // 1. the reviewer's counterexample: one gamma, A -> X,Y; B -> Y,Z; C (residual) -> Z,T
    const std::vector<std::pair<Op, std::vector<Op>>> chain = {
        A(vm::RmsF32, "a", {"X", "Y"}), A(vm::RmsF32, "b", {"Y", "Z"}), A(vm::ArResRmsQ8, "c", {"Z", "T"})};
    expect(p, "chain, no veto: the whole component folds", chain, {}, {true, true, true}, {"T", "X", "Y", "Z"}, &r);
    log->push_back(str(r));
    expect(p, "chain, veto on T: C, then B, then A fall back (two links)", chain, {"T"}, {false, false, false}, {}, &r);
    log->push_back(str(r));
    // 2. three links, and a veto at the far end of the other direction
    const std::vector<std::pair<Op, std::vector<Op>>> chain4 = {A(vm::RmsF32, "a", {"X", "Y"}), A(vm::RmsF32, "b", {"Y", "Z"}),
                                                                A(vm::ArResRmsQ8, "c", {"Z", "U"}), A(vm::RmsF32, "d", {"U", "T"})};
    expect(p, "four norms, veto on T: three links propagate", chain4, {"T"}, {false, false, false, false}, {}, &r);
    log->push_back(str(r));
    expect(p, "four norms, veto on X: propagates forward too", chain4, {"X"}, {false, false, false, false}, {}, &r);
    log->push_back(str(r));
    // 3. a legal sibling with its own gamma and images is unaffected by the component's fallback
    auto sib = chain;
    sib.push_back(A(vm::RmsF32, "e", {"P", "Q"}, "gamma2"));
    expect(p, "independent sibling keeps its fold while the component falls back", sib, {"T"}, {false, false, false, true},
           {"P", "Q"}, &r);
    log->push_back(str(r));
    // 4. role slices of one weight and mixed norm opcodes: H -> S@0:32, S@32:64 (one image), I -> S@0:32, V
    const std::vector<std::pair<Op, std::vector<Op>>> sliced = {A(vm::ArResRmsQ8, "h", {"S@0:32", "S@32:64"}),
                                                                A(vm::RmsF32, "i", {"S@0:32", "V"})};
    expect(p, "role slices share one image: positive control", sliced, {}, {true, true}, {"S", "V"}, &r);
    log->push_back(str(r));
    expect(p, "role slices: veto on V strands S, H falls back", sliced, {"V"}, {false, false}, {}, &r);
    log->push_back(str(r));
    // 5. a second gamma on a shared image is a conflict (no fold either side), even without a veto
    const std::vector<std::pair<Op, std::vector<Op>>> clash = {A(vm::RmsF32, "j", {"K1", "K2"}, "gamma"),
                                                               A(vm::RmsF32, "k", {"K2", "K3"}, "gamma3")};
    expect(p, "two gammas on one image: neither folds", clash, {}, {false, false}, {}, &r);
    log->push_back(str(r));
}

void consistency_detects_planted_defects() {
    const std::string p = "t_";
    const Graph g = build(p, {{norm(vm::RmsF32, "gamma", "a"), {gemv("X", "a", 0), gemv("Y", "a", 1)}},
                              {norm(vm::RmsF32, "gamma", "b"), {gemv("Y", "b", 0), gemv("Z", "b", 1)}}});
    const auto full = rmsnorm_absorb::plan_rmsnorm_absorption(g.plan, g.flow, resolve,
                                                               [](const std::string&, const std::string&) { return true; });
    std::string why;
    check(full.absorbed_ops.size() == 2 && rmsnorm_absorb::absorption_consistent(g.plan, g.flow, resolve, full, &why),
          "planted-defect baseline is consistent", why);
    // the one-pass failure mode: B kept its gamma but Y stays folded with it
    auto partial = full;
    partial.absorbed_ops.erase({0, g.norm_index[1]});
    partial.norm_to_ops[p + "gamma"] = {{0, g.norm_index[0]}};
    partial.weight_to_norm.erase(p + "Z");
    check(!rmsnorm_absorb::absorption_consistent(g.plan, g.flow, resolve, partial, &why),
          "a folded image read through an unabsorbed producer is detected", why);
    auto stray = full;
    stray.weight_to_norm[p + "W"] = p + "other";
    check(!rmsnorm_absorb::absorption_consistent(g.plan, g.flow, resolve, stray, &why),
          "a folded image without any producer of its gamma is detected", why);
    auto dropped = full;
    dropped.drop_norm(p + "gamma");
    check(dropped.absorbed_ops.empty() && dropped.weight_to_norm.empty() &&
              rmsnorm_absorb::absorption_consistent(g.plan, g.flow, resolve, dropped, &why),
          "drop_norm rolls back the whole gamma consistently", why);
}

}  // namespace

int main() {
    std::vector<std::string> named, anonymous;
    cases("tensor_", &named);
    cases("anon7_", &anonymous);
    check(named == anonymous, "changed-name invariance: identical decisions under both label sets");
    consistency_detects_planted_defects();
    if (g_fail) {
        std::printf("test_rmsnorm_absorb_component: %d check(s) FAILED\n", g_fail);
        return 1;
    }
    std::printf("test_rmsnorm_absorb_component: all checks passed\n");
    return 0;
}
