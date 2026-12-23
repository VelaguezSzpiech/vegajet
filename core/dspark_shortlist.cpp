// SPDX-License-Identifier: AGPL-3.0-only
#include "core/dspark_shortlist.hpp"

#include "core/fr_spec.hpp"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <sys/stat.h>
#include <unistd.h>

namespace vegajet::dspark {

bool gather_plane(const std::vector<RowPlane>& source, const std::vector<uint32_t>& ids,
                  uint64_t row_bytes, uint8_t* out, uint64_t out_bytes) {
    if (!row_bytes || !out || ids.size() > out_bytes / row_bytes) return false;
    size_t s = 0;
    for (size_t j = 0; j < ids.size(); ++j) {
        const uint64_t id = ids[j];
        while (s < source.size() && id >= source[s].row0 && id - source[s].row0 >= source[s].rows) ++s;
        if (s == source.size() || id < source[s].row0 || !source[s].data ||
            id - source[s].row0 >= source[s].bytes / row_bytes) return false;
        std::memcpy(out + j * row_bytes, source[s].data + (id - source[s].row0) * row_bytes, row_bytes);
    }
    return true;
}

namespace {
bool rd32(const std::vector<uint8_t>& b, size_t off, uint32_t* v) {
    if (off + 4 > b.size()) return false;
    std::memcpy(v, b.data() + off, 4);
    return true;
}

std::string fmt_counts(const std::vector<uint32_t>& c) {
    std::string s;
    for (size_t i = 0; i < c.size(); ++i) s += (i ? "/" : "") + std::to_string(c[i]);
    return s;
}

// Fill sections B/C of a shortlist from its sorted ids and balanced rank quotas.
bool finish_shortlist(Shortlist* s, const std::string& path, std::string* why) {
    const auto no = [&](const std::string& m) {
        if (why) *why = path + ": " + m;
        return false;
    };
    if (!s->n || !s->vocab || s->n > s->vocab || !s->n_ranks || s->n_ranks > 8) return no("inconsistent header geometry");
    if (!std::is_sorted(s->ids.begin(), s->ids.end())) return no("ids are not sorted");
    for (uint32_t i = 0; i < s->n; ++i) {
        if (s->ids[i] >= s->vocab) return no("id out of vocabulary at " + std::to_string(i));
        if (i && s->ids[i] <= s->ids[i - 1]) return no("ids are not strictly ascending at " + std::to_string(i));
    }
    s->inverse.assign(s->vocab, 0xFFFFFFFFu);
    for (uint32_t i = 0; i < s->n; ++i) s->inverse[s->ids[i]] = i;
    const std::vector<uint32_t> want = balanced_rank_counts(s->n, s->n_ranks);
    s->rank_count = want;
    s->rank_offset.resize(s->n_ranks);
    s->rank_rows.assign(s->n_ranks, {});
    uint32_t pos = 0;
    for (uint32_t r = 0; r < s->n_ranks; ++r) {
        s->rank_offset[r] = pos;
        s->rank_rows[r].assign(s->ids.begin() + pos, s->ids.begin() + pos + want[r]);
        pos += want[r];
    }
    if (pos != s->n) return no("balanced rank counts sum to " + std::to_string(pos) + ", not " + std::to_string(s->n));
    return true;
}

// A plain FR-Spec v1 text frequency table (the ds41_fr_spec_32k.bin artifact): take the top 32K ranked ids, sort them
// ascending and shard them evenly across all 3 draft-head ranks.
bool load_text_table(const std::string& path, const std::string& text, Shortlist* out, std::string* why) {
    const auto no = [&](const std::string& m) {
        if (why) *why = path + ": " + m;
        return false;
    };
    uint32_t vocab = 0;
    {
        std::istringstream in(text);
        std::string line;
        while (std::getline(in, line)) {
            if (line.empty() || line[0] != '#') continue;
            std::istringstream hs(line.substr(1));
            std::string key;
            hs >> key;
            if (key == "vocab") {
                unsigned long long v = 0;
                if (hs >> v && v > 0 && v <= 0xFFFFFFFFull) vocab = static_cast<uint32_t>(v);
            }
        }
    }
    if (vocab == 0) {
        // Fallback: derive the vocabulary bound from the largest id in the table.
        std::istringstream in(text);
        std::string line;
        uint64_t max_id = 0, found = 0;
        while (std::getline(in, line)) {
            if (line.empty() || line[0] == '#') continue;
            std::istringstream ls(line);
            std::string a;
            ls >> a;
            char* end = nullptr;
            const long long id = std::strtoll(a.c_str(), &end, 10);
            if (end == a.c_str() || *end != '\0' || id < 0) continue;
            max_id = std::max(max_id, static_cast<uint64_t>(id));
            ++found;
        }
        if (!found || max_id >= 0xFFFFFFFFull) return no("frequency table has no usable '# vocab' header or ids");
        vocab = static_cast<uint32_t>(max_id + 1);
    }
    fr_spec::FrequencyTable ft;
    std::string perr;
    if (!fr_spec::parse_frequency_table(text, vocab, &ft, &perr)) return no("frequency table: " + perr);
    if (ft.ranked.empty()) return no("frequency table has no entries");
    const uint32_t take = std::min<uint32_t>(kShortlistRows, static_cast<uint32_t>(ft.ranked.size()));
    std::vector<uint32_t> ids, freq_order;
    ids.reserve(take);
    freq_order.reserve(take);
    for (uint32_t i = 0; i < take; ++i) {
        const int32_t id = ft.ranked[i];
        if (id < 0 || static_cast<uint32_t>(id) >= vocab) return no("frequency table id outside the vocabulary");
        ids.push_back(static_cast<uint32_t>(id));
        freq_order.push_back(static_cast<uint32_t>(id));
    }
    std::sort(ids.begin(), ids.end());
    ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
    if (ids.size() != take) return no("frequency table lists duplicate ids");
    Shortlist s;
    s.vocab = vocab;
    s.n = take;
    s.n_ranks = kDefaultRanks;
    s.ids = std::move(ids);
    s.freq_order = std::move(freq_order);  // most frequent first (dynamic shortlist eviction tail)
    if (!finish_shortlist(&s, path, why)) return false;
    if (out) *out = std::move(s);
    return true;
}
}  // namespace

std::vector<uint32_t> balanced_rank_counts(uint32_t n, uint32_t n_ranks, uint32_t granule) {
    std::vector<uint32_t> out(n_ranks, 0u);
    if (!n || !n_ranks) return out;
    uint32_t unit = granule ? granule : 1u;
    if (n % unit != 0u) unit = 1u;  // odd sizes fall back to single-row quorums
    const uint32_t total_units = n / unit;
    const uint32_t base = total_units / n_ranks;
    const uint32_t rem = total_units % n_ranks;
    for (uint32_t r = 0; r < n_ranks; ++r) out[r] = (base + (r < rem ? 1u : 0u)) * unit;
    return out;
}

bool balanced(const Shortlist& s) {
    if (!s.n || !s.n_ranks || s.rank_count.size() != s.n_ranks) return false;
    const std::vector<uint32_t> want = balanced_rank_counts(s.n, s.n_ranks);
    uint64_t sum = 0;
    for (uint32_t r = 0; r < s.n_ranks; ++r) {
        if (s.rank_count[r] == 0u || s.rank_count[r] != want[r]) return false;
        sum += s.rank_count[r];
    }
    return sum == s.n;
}

namespace {
bool shortlist_file_ok(const std::string& p) {
    struct stat st {};
    return !p.empty() && ::stat(p.c_str(), &st) == 0 && S_ISREG(st.st_mode) && st.st_size > 0 &&
           ::access(p.c_str(), R_OK) == 0;
}
bool mtp_auto_enabled() {
    for (const char* key : {"VJ_DS41_DSPARK", "VJ_DS41_DSPARK_FAST_DRAFT"}) {
        const char* e = std::getenv(key);
        if (!e || !*e) continue;
        const std::string s(e);
        if (s == "1" || s == "on" || s == "true" || s == "yes") return true;
    }
    return false;
}
}  // namespace

ShortlistPath resolve_path(const std::string& pack_dir, bool allow_auto) {
    for (const char* key : {kEnvVar, "VJ_DS41_DSPARK_SHORTLIST", "VJ_DS41_SHORTLIST"}) {
        const char* e = std::getenv(key);
        if (!e) continue;
        const std::string s(e);
        ShortlistPath r;
        r.env_key = key;
        if (s != "0" && s != "off" && s != "false" && s != "no" && !s.empty()) {
            r.path = s;
            r.explicit_env = true;
        }
        return r;
    }
    if (!allow_auto || !mtp_auto_enabled()) return ShortlistPath{};
    std::vector<std::string> cands;
    if (!pack_dir.empty()) {
        const std::string base = pack_dir.back() == '/' ? pack_dir.substr(0, pack_dir.size() - 1) : pack_dir;
        cands.push_back(base + "/ds41_fr_spec_32k.bin");
        cands.push_back(base + "/../ds41_fr_spec_32k.bin");
        cands.push_back(base + "/../source/ds41_fr_spec_32k.bin");
    }
    for (const std::string& cand : cands) {
        if (!shortlist_file_ok(cand)) continue;
        ShortlistPath r;
        r.path = cand;
        r.auto_discovered = true;
        return r;
    }
    return ShortlistPath{};
}

std::string armed_path(const std::string& pack_dir, bool allow_auto) {
    return resolve_path(pack_dir, allow_auto).path;
}

const char* object_if_armed() { return resolve_path({}, false).path.empty() ? nullptr : kObject; }

bool load(const std::string& path, Shortlist* out, std::string* why) {
    const auto no = [&](const std::string& m) {
        if (why) *why = path + ": " + m;
        return false;
    };
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return no("cannot open");
    std::vector<uint8_t> b;
    uint8_t buf[1 << 16];
    for (size_t n; (n = std::fread(buf, 1, sizeof buf, f)) > 0;) b.insert(b.end(), buf, buf + n);
    std::fclose(f);
    if (b.empty()) return no("empty shortlist file");
    if (b.size() < 4 || std::memcmp(b.data(), "DSPK", 4) != 0) {
        // A FR-Spec v1 text frequency table (ds41_fr_spec_32k.bin) is a valid shortlist source too.
        const std::string text(reinterpret_cast<const char*>(b.data()), b.size());
        bool looks_text = false;
        for (uint8_t c : b) {
            if (c == 0) { looks_text = false; break; }
            if (c == '#' || (c >= '0' && c <= '9') || c == ' ' || c == '\n' || c == '\r' || c == '\t' || c == '.') looks_text = true;
        }
        if (looks_text && b[0] == '#') return load_text_table(path, text, out, why);
        return no("not a shortlist file (magic DSPK) and not a FR-Spec text table");
    }
    if (b.size() < 128) return no("truncated header");
    Shortlist s;
    uint32_t version = 0, hdr = 0;
    if (!rd32(b, 4, &version) || !rd32(b, 8, &s.vocab) || !rd32(b, 12, &s.n) || !rd32(b, 16, &s.n_ranks) || !rd32(b, 20, &hdr))
        return no("truncated header");
    if (version != 1) return no("unsupported version " + std::to_string(version));
    if (hdr != 128 || !s.n || !s.vocab || s.n > s.vocab || s.n_ranks == 0 || s.n_ranks > 8) return no("inconsistent header geometry");
    // rank offsets then counts, 4 B each, directly after the 24 B fixed part
    s.rank_offset.resize(s.n_ranks);
    s.rank_count.resize(s.n_ranks);
    for (uint32_t r = 0; r < s.n_ranks; ++r)
        if (!rd32(b, 24 + 4 * r, &s.rank_offset[r]) || !rd32(b, 24 + 4 * (s.n_ranks + r), &s.rank_count[r])) return no("truncated rank table");
    const size_t a_off = hdr, b_off = a_off + size_t(s.n) * 4, c_off = b_off + size_t(s.vocab) * 4, end = c_off + size_t(s.n) * 4;
    if (b.size() != end) return no("size " + std::to_string(b.size()) + " != expected " + std::to_string(end));
    s.ids.resize(s.n);
    s.inverse.resize(s.vocab);
    std::memcpy(s.ids.data(), b.data() + a_off, size_t(s.n) * 4);
    std::memcpy(s.inverse.data(), b.data() + b_off, size_t(s.vocab) * 4);
    // Validate inverse map before checking the balanced rank stripes.
    for (uint32_t i = 0; i < s.n; ++i) {
        if (s.ids[i] >= s.vocab) return no("id out of vocabulary at " + std::to_string(i));
        if (i && s.ids[i] <= s.ids[i - 1]) return no("ids are not strictly ascending at " + std::to_string(i));
    }
    uint64_t present = 0;
    for (uint32_t t = 0; t < s.vocab; ++t) {
        if (s.inverse[t] == 0xFFFFFFFFu) continue;
        ++present;
        if (s.inverse[t] >= s.n || s.ids[s.inverse[t]] != t) return no("inverse map disagrees with the id list at token " + std::to_string(t));
    }
    if (present != s.n) return no("inverse map holds " + std::to_string(present) + " ids, expected " + std::to_string(s.n));
    // Balanced 3-way stripe: every rank works, never a Rank-0-only compact head.
    const std::vector<uint32_t> want_counts = balanced_rank_counts(s.n, s.n_ranks);
    if (s.rank_count != want_counts)
        return no("rank counts " + fmt_counts(s.rank_count) + " are not balanced " + fmt_counts(want_counts) +
                  " (the draft head must be striped across all ranks, never Rank-0 solo)");
    uint64_t pos = 0;
    s.rank_rows.resize(s.n_ranks);
    for (uint32_t r = 0; r < s.n_ranks; ++r) {
        if (s.rank_offset[r] != pos) return no("rank " + std::to_string(r) + " does not start where the previous one ended");
        s.rank_rows[r].resize(s.rank_count[r]);
        if (c_off + (pos + s.rank_count[r]) * 4 > b.size()) return no("rank table runs past the file");
        std::memcpy(s.rank_rows[r].data(), b.data() + c_off + pos * 4, size_t(s.rank_count[r]) * 4);
        for (uint32_t i = 0; i < s.rank_count[r]; ++i)
            if (s.rank_rows[r][i] != s.ids[pos + i]) return no("rank " + std::to_string(r) + " row table differs from the sorted ids");
        pos += s.rank_count[r];
    }
    if (pos != s.n) return no("rank counts sum to " + std::to_string(pos) + ", not " + std::to_string(s.n));
    if (out) *out = std::move(s);
    return true;
}

}  // namespace vegajet::dspark
