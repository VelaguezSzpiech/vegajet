#pragma once
// Verdict for a prefill against token-by-token decoding (rule of the coordinator, 2026-12-26, written down before the runs it judges). Host code, no device.
// Every goal (eight one-bit nudges, the prefill) is compared with a decoding that is made to take the same experts: the first differing choices are forced,
// round after round, until none differs. PASS needs, per text:
//  A  (new wording of 2026-12-26 07:36, RAW-RACE.md; written after one text had 3 of 130 other best tokens, before the counts of the nudges were known)
//     A1 best token of the last position (the token after the prompt) equal without forcing
//     A2 best tokens changed without forcing: not more than the largest count among the eight nudges, each against plain decoding
//     A3 after forcing ALL best tokens equal
//     A4 three cards bit-equal
//     The old A (all best tokens equal without forcing) is still printed, it no longer decides.
//  B  after forcing: no choice differs; largest logit difference, worst cache relL2, worst key relL2 each <= 3 x median of the same values of the nudges
//  C  every forced choice is a tie: distance between the best expert given up and the worst one taken instead, in the decoding with the earlier ones forced,
//     <= 3 x median over the nudges of the largest score difference at that place (each nudge against its own settled decoding)
//  D  forced choices <= max(3, 3 x median of the nudges)
// Nudges: number nudge_column(k) of the input of EVERY token gets its lowest bit flipped (a prefill rounds differently in every row, one bit in token 0 is a
// poor stand-in for that). The eight columns come from the seed below, fixed before the first run they judge.
// SECOND SET (rule of 2026-12-26, fixed before the first run of engine_v13): a text that fails ONLY by A2 or by ONE of the three limits of B (exactly one of these four), by at most a factor 1.5, while A1, A3, A4, C and D
//    hold (and the layer check, which the caller looks at), gets ONE second set of eight nudges with another seed and is judged once more over all sixteen. That is final.
// A median that is 0 is taken again over the nudges that change anything; the log says so. Unfinished counts as FAIL.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <map>
#include <random>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace vegajet::hy41::judge {

using Site = std::pair<uint32_t, uint32_t>;                      // (position, layer)
using Forced = std::map<Site, std::vector<float>>;               // bias that gives the wanted experts there
using Key = std::map<Site, std::set<uint32_t>>;                  // which experts are forced where
struct Shape { uint32_t n, layers, first_layer, experts, topk; };
struct Run { std::vector<uint32_t> w; };                         // [position][layer][experts scores before the sigmoid as float bits, topk ids]
struct Diff { double logit = 0; uint32_t pos = 0; double cache = 0; int cache_layer = -1; double keys = 0; int key_layer = -1; };
struct Goal { std::string name; const Run* run; std::function<Diff(size_t traj)> against; std::vector<uint32_t> best; };      // best: best token of every position      // difference of this goal to decoding number traj
struct Force { Site at; double gap = 0, limit = 0; std::set<uint32_t> out, in; };
struct Back { uint32_t pos = 0; int round = -1; std::vector<Force> by; };       // since which round decoding has the best token of the goal, and what was newly forced in it at or before that position
struct Settled { std::vector<Back> back; bool done = false; size_t traj = 0; std::vector<Force> forced; Diff raw, left; std::string why; };

// k = 1..8 -> eight different columns of an input of `dim` numbers, k = 9..16 -> the second set: eight more from its own seed, none of the first set again
inline uint32_t nudge_column(uint32_t k, uint32_t dim) {
    std::vector<uint32_t> c; for (uint32_t set = 0; set < 2u; ++set) for (std::mt19937 g(20261226u + set); c.size() < std::min(k, 8u * (set + 1u));) { const uint32_t x = uint32_t(g()) % dim; if (std::find(c.begin(), c.end(), x) == c.end()) c.push_back(x); }
    return c[k - 1u];
}

// Yardstick over several texts (decision of 2026-12-26, new series only). x[text] = {prefill, nudge 1, ..., nudge 8}: a count per run. If the prefill is only one more run with rounding of the
// same size, any of the nine could be the prefill in each text, text by text on its own. Share of all these choices (9^4 = 6561) whose sum is at least the sum seen. FAIL under kShare.
constexpr double kShare = 0.005;
inline double share_of_choices(const std::vector<std::vector<uint32_t>>& x) {
    std::map<uint64_t, double> sums{{0, 1.0}}; uint64_t seen = 0;
    for (const auto& t : x) { std::map<uint64_t, double> n; for (const auto& [v, w] : sums) for (uint32_t c : t) n[v + c] += w / double(t.size()); sums = std::move(n); seen += t.at(0); }
    double p = 0; for (const auto& [v, w] : sums) if (v >= seen) p += w;
    return p;
}
class Judge {
public:
    Shape s; const std::vector<std::vector<float>>& bias;
    std::function<size_t(const Forced&, const Key&)> decode;     // decodes the text with these choices forced, returns its number; Key{} is plain decoding
    std::function<const Run&(size_t)> run_of;
    std::function<std::vector<uint32_t>(size_t)> best_of;        // best token of every position in decoding number traj
    std::function<void(const Forced&, const Key&, size_t traj)> confirm;    // called for the last decoding of the judged prefill (may compute it in one piece and compare)
    // Yardstick (new series, decisions of 2026-12-26, all before any verdict of an engine with changed sums). It is more lenient at one text than the rule that 128 rows failed, and was fixed after that failure.
    // The counts of A2 and of the forced ties are not judged per text but over four texts (share_of_choices, FAIL under kShare). A1 is a remark, the last token counts like any other. A3 does not decide on its own, B carries it:
    // with every logit within L of the decoding with the same choices, a best token can only give way to one that lies at most 2 L behind it THERE. A larger lead while B holds means a mistake in this program: program_error.
    bool yard = false, program_error = false;
    std::function<double(size_t traj, uint32_t pos, uint32_t token)> lead;      // how far the best token of decoding number traj lies above `token` at pos
    uint32_t max_rounds = 40;
    std::map<Key, size_t> known;
    Judge(Shape shape, const std::vector<std::vector<float>>& b) : s(shape), bias(b) {}

    const uint32_t* at(const Run& r, Site x) const { return r.w.data() + (uint64_t(x.first) * s.layers + x.second) * (s.experts + s.topk); }
    double score(const Run& r, Site x, uint32_t e, const std::vector<float>& b) const { return 1.0 / (1.0 + std::exp(-double(reinterpret_cast<const float*>(at(r, x))[e]))) + double(b[e]); }
    std::set<uint32_t> chosen(const Run& r, Site x) const { const uint32_t* i = at(r, x) + s.experts; return {i, i + s.topk}; }
    double noise(const Run& a, const Run& c, Site x) const { double m = 0; for (uint32_t e = 0; e < s.experts; ++e) m = std::max(m, std::fabs(score(a, x, e, bias[x.second]) - score(c, x, e, bias[x.second]))); return m; }
    std::vector<Site> differ(const Run& a, const Run& c) const { std::vector<Site> v; for (uint32_t p = 0; p < s.n; ++p) for (uint32_t l = s.first_layer; l < s.layers; ++l) if (chosen(a, {p, l}) != chosen(c, {p, l})) v.push_back({p, l}); return v; }
    static std::vector<Site> first_ones(const std::vector<Site>& v) { std::vector<Site> r; for (const Site& x : v) { bool first = true; for (const Site& o : v) first &= !(o.first <= x.first && o.second < x.second); if (first) r.push_back(x); } return r; }

    size_t trajectory(const Forced& f, const Key& k) { const auto i = known.find(k); if (i != known.end()) return i->second; const size_t t = decode(f, k); known[k] = t; return t; }

    // watch: positions whose best token differs without forcing
    Settled settle(const Goal& g, const std::vector<uint32_t>& watch = {}, bool last = false) {
        Settled r; Forced f; Key k; size_t shown = 0; for (uint32_t p : watch) { Back b; b.pos = p; r.back.push_back(b); }
        for (uint32_t round = 0; round < max_rounds; ++round) {
            r.traj = trajectory(f, k); const Run& c = run_of(r.traj); r.left = g.against(r.traj); if (!round) r.raw = r.left;
            if (!watch.empty()) {
                const auto now = best_of(r.traj); std::printf("JUDGE   %s round %u, %zu forced:", g.name.c_str(), round, k.size());
                for (Back& b : r.back) {
                    const bool same = now[b.pos] == g.best[b.pos]; std::printf(" pos %u %s", b.pos, same ? "same" : "other"); if (!same) { b.round = -1, b.by.clear(); continue; } if (b.round >= 0) continue;
                    b.round = int(round); for (size_t i = shown; i < r.forced.size(); ++i) if (r.forced[i].at.first <= b.pos) b.by.push_back(r.forced[i]);
                }
                std::printf("\n"); shown = r.forced.size();
            }
            const auto d = differ(*g.run, c); if (d.empty()) { if (last && confirm) confirm(f, k, r.traj); r.done = true; return r; }
            for (const Site& x : first_ones(d)) {
                if (k.count(x)) { r.why = "a forced choice did not hold"; return r; }
                const auto want = chosen(*g.run, x), have = chosen(c, x); std::vector<float> b = bias[x.second]; Force one; one.at = x; double hi = -INFINITY, lo = INFINITY, rest = -INFINITY;
                for (uint32_t e : have) if (!want.count(e)) one.out.insert(e), hi = std::max(hi, score(c, x, e, b));
                for (uint32_t e : want) if (!have.count(e)) one.in.insert(e), lo = std::min(lo, score(c, x, e, b));
                one.gap = hi - lo;                                // not only the 16th to the 17th: a far expert taken by mistake must show here
                for (uint32_t e = 0; e < s.experts; ++e) if (!want.count(e)) rest = std::max(rest, score(c, x, e, b));
                for (uint32_t e : want) { const double v = score(c, x, e, b); if (v < rest + 1e-4) b[e] += float(rest + 1e-4 - v); }
                f[x] = b, k[x] = want; r.forced.push_back(one);
            }
        }
        r.why = "too many rounds"; return r;
    }

    // nudges must be the eight nudges; base is trajectory(Key{})
    std::vector<Settled> nudged; std::vector<const Run*> nudge_runs; std::vector<bool> silent; std::vector<size_t> nudge_changed; bool a[4] = {}, b_ok = false, c_ok = false, d_ok = false, scatter = false;       // a: A1 to A4 of the last verdict; scatter: it failed in the one way that allows a second set
    std::vector<uint32_t> changed(const std::vector<uint32_t>& x, size_t traj) const { const auto y = best_of(traj); std::vector<uint32_t> v; for (uint32_t p = 0; p < s.n; ++p) if (x.size() != s.n || y.size() != s.n || x[p] != y[p]) v.push_back(p); return v; }
    static std::string list(const std::vector<uint32_t>& v) { std::string t; for (size_t i = 0; i < v.size() && i < 40u; ++i) t += (i ? "," : " at ") + std::to_string(v[i]); return v.size() > 40u ? t + ",..." : t; }
    bool nudges(const std::vector<Goal>& g) {
        bool ok = g.size() == 8u || g.size() == 16u; nudged.clear(), nudge_runs.clear(), silent.clear(), nudge_changed.clear();
        for (const Goal& x : g) {
            nudged.push_back(settle(x)); nudge_runs.push_back(x.run); const Settled& r = nudged.back(); silent.push_back(r.raw.logit == 0 && r.raw.cache == 0 && r.raw.keys == 0);
            std::printf("JUDGE   %s: %zu forced, largest logit difference %.4g -> %.4g, caches %.3g -> %.3g, keys %.3g -> %.3g%s%s\n", x.name.c_str(), r.forced.size(), r.raw.logit, r.left.logit, r.raw.cache, r.left.cache, r.raw.keys, r.left.keys, silent.back() ? ", changes nothing" : "", r.done ? "" : (", NOT SETTLED: " + r.why).c_str());
            const auto other = changed(x.best, trajectory({}, {})), rest = changed(x.best, r.traj); nudge_changed.push_back(other.size());
            std::printf("JUDGE   %s: best tokens changed %zu%s, after forcing %zu%s\n", x.name.c_str(), other.size(), list(other).c_str(), rest.size(), list(rest).c_str());
            ok &= r.done;
        }
        return ok;
    }
    double median(const std::vector<double>& v, const char* what) const {
        const auto mid = [](std::vector<double> x) { if (x.empty()) return 0.0; std::sort(x.begin(), x.end()); const size_t m = x.size() / 2; return x.size() & 1u ? x[m] : 0.5 * (x[m - 1] + x[m]); };
        const double m = mid(v); if (m > 0) return m;
        std::vector<double> live; for (size_t i = 0; i < v.size(); ++i) if (!silent[i]) live.push_back(v[i]);
        if (live.size() == v.size()) return m;
        const double q = mid(live); std::printf("JUDGE   median of %s is 0 over all nudges: taken over the %zu nudges that change anything: %.3g\n", what, live.size(), q); return q;
    }

    bool verdict(const Goal& g, bool nudges_ok, bool cards_equal) {
        const auto other = changed(g.best, trajectory({}, {})); const char* t = g.name.c_str(); const size_t allowed = nudge_changed.empty() ? 0u : *std::max_element(nudge_changed.begin(), nudge_changed.end());
        // The count stands in the log before anything that may run out of time (v14-b128-tool-n ended between the nudges and the A2 line). No verdict: that is the line without the three spaces.
        std::printf("JUDGE   %s count for A2: best tokens changed without forcing %zu%s, largest count of the %zu nudges %zu\n", t, other.size(), list(other).c_str(), nudged.size(), allowed); std::fflush(stdout);
        Settled r = settle(g, other, true); std::vector<double> logit, cache, keys, count;
        for (const Settled& x : nudged) logit.push_back(x.left.logit), cache.push_back(x.left.cache), keys.push_back(x.left.keys), count.push_back(double(x.forced.size()));
        const double ll = 3 * median(logit, "logits"), lc = 3 * median(cache, "caches"), lk = 3 * median(keys, "keys"), most = std::max(3.0, 3 * median(count, "forced choices"));
        std::stable_sort(r.forced.begin(), r.forced.end(), [](const Force& x, const Force& y) { return x.at < y.at; });
        const auto rest = changed(g.best, r.traj);
        a[0] = other.empty() || other.back() != s.n - 1u, a[1] = other.size() <= allowed, a[2] = r.done && rest.empty(), a[3] = cards_equal;
        const bool A = yard ? a[3] : a[0] && a[1] && a[2] && a[3], B = r.done && r.left.logit <= ll && r.left.cache <= lc && r.left.keys <= lk; bool C = true;
        for (Force& f : r.forced) {
            std::vector<double> v; for (size_t i = 0; i < nudged.size(); ++i) v.push_back(noise(*nudge_runs[i], run_of(nudged[i].traj), f.at));
            f.limit = 3 * median(v, "score differences"); const bool ok = f.gap <= f.limit; C &= ok;
            std::printf("JUDGE   %s forced: pos %u layer %u, left out", t, f.at.first, f.at.second); for (uint32_t e : f.out) std::printf(" %u", e); std::printf(", taken"); for (uint32_t e : f.in) std::printf(" %u", e);
            std::printf("; distance %.3g, limit %.3g%s\n", f.gap, f.limit, ok ? "" : "  NOT A TIE");
        }
        for (const Back& b : r.back) {
            const auto plain = best_of(trajectory({}, {})), end = best_of(r.traj); std::printf("JUDGE   %s pos %u: prefill %u, decoding %u, decoding with the choices of the prefill %u: ", t, b.pos, g.best[b.pos], plain[b.pos], end[b.pos]);
            if (b.round < 0) { std::printf("STILL OTHER\n"); continue; }
            std::printf("same since round %d;", b.round); for (const Force& f : b.by) std::printf(" pos %u layer %u distance %.3g", f.at.first, f.at.second, f.gap); std::printf("%s\n", b.by.size() == 1u ? " (this one choice)" : b.by.empty() ? " nothing new forced before it" : " (forced together)");
        }
        const bool D = double(r.forced.size()) <= most; program_error = false;
        if (yard) {
            for (uint32_t p : rest) {
                const double way = lead ? lead(r.traj, p, g.best[p]) : INFINITY, before = lead ? lead(trajectory({}, {}), p, g.best[p]) : INFINITY; const bool fits = way <= 2 * ll * (1 + 1e-6);
                std::printf("JUDGE   %s A3 cross-check: pos %u best token differs after forcing, lead %.4g, 2 L %.4g: %s (lead in decoding without forcing %.4g, information only)\n", t, p, way, 2 * ll, fits ? "within" : "BEYOND", before);
                program_error |= B && !fits;
            }
            if (program_error) std::printf("JUDGE %s PROGRAM ERROR: a token is further behind than B allows although B holds\n", t);
            std::printf("JUDGE %s A1 remark: token after the prompt (pos %u) %s without forcing%s\n", t, s.n - 1u, a[0] ? "equal" : "CHANGED", a[0] ? "" : ". To be named in every report");
            std::printf("YARD %s | tokens %zu", t, other.size()); for (size_t v : nudge_changed) std::printf(" %zu", v); std::printf(" | ties %zu", r.forced.size()); for (const Settled& x : nudged) std::printf(" %zu", x.forced.size()); std::printf("\n");
        } else {
        std::printf("JUDGE %s A1 %s: token after the prompt (pos %u) %s without forcing\n", t, a[0] ? "ok" : "FAIL", s.n - 1u, a[0] ? "equal" : "CHANGED");
        std::printf("JUDGE %s A2 %s: best tokens changed without forcing %zu%s, largest count of the nudges %zu\n", t, a[1] ? "ok" : "FAIL", other.size(), list(other).c_str(), allowed);
        std::printf("JUDGE %s A3 %s: best tokens changed after forcing %zu%s%s\n", t, a[2] ? "ok" : "FAIL", rest.size(), list(rest).c_str(), r.done ? "" : ", forcing did not settle");
        }
        std::printf("JUDGE %s A4 %s: three cards equal %d\n", t, a[3] ? "ok" : "FAIL", int(cards_equal));
        std::printf("JUDGE   %s old rule A (all best tokens equal without forcing, printed only): %s\n", t, other.empty() && cards_equal ? "ok" : "FAIL");
        std::printf("JUDGE %s B %s: all choices equal %d%s%s, largest logit difference %.4g (pos %u) limit %.4g | caches %.3g (layer %d) limit %.3g | keys %.3g (layer %d) limit %.3g\n", t, B ? "ok" : "FAIL", int(r.done), r.why.empty() ? "" : ": ", r.why.c_str(), r.left.logit, r.left.pos, ll, r.left.cache, r.left.cache_layer, lc, r.left.keys, r.left.key_layer, lk);
        std::printf("JUDGE %s C %s: %zu forced choices, all of them ties %d\n", t, C ? "ok" : "FAIL", r.forced.size(), int(C));
        std::printf("JUDGE %s D %s: %zu forced choices, at most %.3g\n", t, D ? "ok" : "FAIL", r.forced.size(), most);
        b_ok = B, c_ok = C, d_ok = D; const bool ok = nudges_ok && !program_error && (nudged.size() == 8u || (nudged.size() == 16u && !yard)) && A && B && C && D; const auto near = [](double v, double limit) { return v <= 1.5 * limit; };
        const int over = int(!a[1]) + int(!(r.left.logit <= ll)) + int(!(r.left.cache <= lc)) + int(!(r.left.keys <= lk));
        scatter = !yard && !ok && over == 1 && nudges_ok && nudged.size() == 8u && a[0] && a[2] && a[3] && C && D && r.done && near(double(other.size()), double(allowed)) && near(r.left.logit, ll) && near(r.left.cache, lc) && near(r.left.keys, lk);
        std::printf("JUDGE   %s set of %zu nudges, only by scatter (A2 or one limit of B, at most factor 1.5): %s\n", t, nudged.size(), ok ? "no FAIL" : scatter ? "yes" : "no");
        std::printf("JUDGE %s: %s\n", t, ok ? "PASS" : nudges_ok ? "FAIL" : "FAIL (nudges not settled)"); return ok;
    }
};
}  // namespace vegajet::hy41::judge
