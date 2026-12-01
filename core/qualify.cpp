// SPDX-License-Identifier: AGPL-3.0-only
#include "core/qualify.hpp"

#include "core/gguf_reader.hpp"
#include "core/gpu_family.hpp"
#include "core/gpu_select.hpp"
#include "core/hsaco_bundle.hpp"
#include "core/json_lite.hpp"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <poll.h>
#include <sys/prctl.h>
#include <signal.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

namespace vegajet::qualify {
namespace {

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

std::string join(const std::string& root, const std::string& rel) {
    if (root.empty() || root == ".") return rel;
    if (root.back() == '/') return root + rel;
    return root + "/" + rel;
}

double seconds_since(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

std::string utc_now() {
    const std::time_t now = std::time(nullptr);
    std::tm tm{};
    if (::gmtime_r(&now, &tm) == nullptr) return "1970-01-01T00:00:00Z";
    char buf[32];
    if (std::strftime(buf, sizeof(buf), "%Y-%m-%dT%H:%M:%SZ", &tm) == 0) return "1970-01-01T00:00:00Z";
    return buf;
}

// Report strings are ours, but a detail borrowed from sysfs could carry a separator or a control byte.
std::string clean(const std::string& text) {
    std::string out = text;
    for (char& c : out)
        if (c == '/' || static_cast<unsigned char>(c) < 32) c = ' ';
    return out;
}
std::string jstr(const std::string& value) { return json::quote(clean(value)); }
std::string jbool(bool value) { return value ? "true" : "false"; }
std::string juint(uint64_t value) { return std::to_string(value); }
std::string jnum(double value, int precision = 3) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.*f", precision, value);
    return buf;
}

// Minimal ordered JSON object writer: every value is already serialised, so nested metrics can be built
// bottom-up without a second JSON dependency.
struct Fields {
    std::string body;
    Fields& add(const std::string& key, std::string raw) {
        if (!body.empty()) body += ',';
        body += json::quote(key);
        body += ':';
        body += std::move(raw);
        return *this;
    }
    std::string str() const { return "{" + body + "}"; }
};

// --------------------------------------------------------------------------------------------- system runner
class SystemRunner final : public Runner {
public:
    bool exists(const std::string& path) override {
        std::error_code ec;
        return fs::exists(path, ec) && !ec;
    }
    std::string read_file(const std::string& path, size_t max_bytes) override {
        std::ifstream in(path, std::ios::binary);
        if (!in) return {};
        std::string out(max_bytes, '\0');
        in.read(&out[0], static_cast<std::streamsize>(max_bytes));
        out.resize(static_cast<size_t>(in.gcount()));
        return out;
    }
    Command run(const std::vector<std::string>& argv,
                const std::vector<std::pair<std::string, std::string>>& env, double timeout_s) override {
        Command out;
        if (argv.empty()) return out;
        int fds[2];
        if (::pipe(fds) != 0) return out;
        const auto start = Clock::now();
        const pid_t parent = ::getpid();
        const pid_t pid = ::fork();
        if (pid < 0) {
            ::close(fds[0]);
            ::close(fds[1]);
            return out;
        }
        if (pid == 0) {
            // A step (bench/soak) must never outlive qualify: when qualify dies (supervisor SIGINT, timeout, fault)
            // the child gets SIGTERM, which the KFD runtime turns into its drain-and-exit path. Without this an
            // orphaned `vegajet soak` kept /dev/kfd after a GPU fault and the next rig step was refused.
            ::prctl(PR_SET_PDEATHSIG, SIGTERM);
            if (::getppid() != parent) ::_exit(127); // parent already gone before prctl took effect
            ::close(fds[0]);
            if (::dup2(fds[1], STDOUT_FILENO) < 0 || ::dup2(fds[1], STDERR_FILENO) < 0) ::_exit(127);
            ::close(fds[1]);
            for (const auto& kv : env) ::setenv(kv.first.c_str(), kv.second.c_str(), 1);
            std::vector<char*> args;
            args.reserve(argv.size() + 1);
            for (const auto& a : argv) args.push_back(const_cast<char*>(a.c_str()));
            args.push_back(nullptr);
            ::execv(args[0], args.data());
            ::_exit(127);
        }
        out.started = true;
        ::close(fds[1]);
        constexpr size_t kMaxOutput = 4u << 20;
        char buf[8192];
        bool eof = false;
        while (!eof) {
            if (seconds_since(start) > timeout_s) {
                out.timed_out = true;
                ::kill(pid, SIGKILL);
                break;
            }
            struct pollfd pfd { fds[0], POLLIN, 0 };
            const int ready = ::poll(&pfd, 1, 200);
            if (ready < 0 && errno == EINTR) continue;
            if (ready < 0) break;
            if (ready == 0) continue;
            const ssize_t n = ::read(fds[0], buf, sizeof(buf));
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0) { eof = true; break; }
            if (out.output.size() < kMaxOutput) out.output.append(buf, static_cast<size_t>(n));
        }
        ::close(fds[0]);
        int status = 0;
        while (::waitpid(pid, &status, 0) < 0 && errno == EINTR) {}
        if (WIFEXITED(status)) out.exit_code = WEXITSTATUS(status);
        else if (WIFSIGNALED(status)) out.exit_code = 128 + WTERMSIG(status);
        out.seconds = seconds_since(start);
        return out;
    }
    std::string make_temp_dir() override {
        std::string templ = join(fs::temp_directory_path().string(), "vj-qualify-XXXXXX");
        std::vector<char> buf(templ.begin(), templ.end());
        buf.push_back('\0');
        if (::mkdtemp(buf.data()) == nullptr) return {};
        return std::string(buf.data());
    }
    void remove(const std::string& path) override {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};

// ---------------------------------------------------------------------------------------------------- parsing
double number_after(const std::string& line, const std::string& marker) {
    const size_t at = line.find(marker);
    if (at == std::string::npos) return -1.0;
    size_t end = at;
    while (end > 0 && (line[end - 1] == ' ' || line[end - 1] == ')')) --end;
    size_t begin = end;
    while (begin > 0 && ((line[begin - 1] >= '0' && line[begin - 1] <= '9') || line[begin - 1] == '.')) --begin;
    if (begin == end) return -1.0;
    return std::strtod(line.substr(begin, end - begin).c_str(), nullptr);
}

double gen_tok_s(const std::string& output) {
    const size_t at = output.find("[GEN ");
    if (at == std::string::npos) return 0.0;
    return std::strtod(output.c_str() + at + 5, nullptr);
}

uint64_t uint_after(const std::string& line, const std::string& marker) {
    const size_t at = line.find(marker);
    if (at == std::string::npos) return 0;
    return std::strtoull(line.c_str() + at + marker.size(), nullptr, 10);
}

struct Scorecard {
    bool parsed = false;
    std::string architecture;
    double raw_tok_s = 0.0;
    bool has_code = false;
    uint32_t code_match = 0, code_total = 0;
    bool has_spec = false;
    std::string spec_mode;
    uint32_t spec_match = 0, spec_total = 0;
};

bool json_number(const json::Value* object, const char* key, double& out) {
    if (!object) return false;
    const auto* v = object->get(key);
    if (!v || !v->is_number()) return false;
    out = v->num;
    return true;
}

Scorecard parse_scorecard(const std::string& text) {
    Scorecard s;
    json::Value root;
    if (!json::parse(text, root) || !root.is_object()) return s;
    s.parsed = true;
    if (const auto* meta = root.get("meta"); meta && meta->is_object())
        if (const auto* arch = meta->get("architecture"); arch && arch->is_string()) s.architecture = arch->str;
    if (const auto* throughput = root.get("throughput"); throughput && throughput->is_object())
        json_number(throughput, "raw_m1_tok_s", s.raw_tok_s);
    const auto* parity = root.get("parity");
    if (!parity || !parity->is_object()) return s;
    if (const auto* code = parity->get("code_vs_tier1"); code && code->is_object()) {
        double match = 0, total = 0;
        if (json_number(code, "match", match) && json_number(code, "total", total) && total > 0) {
            s.has_code = true;
            s.code_match = static_cast<uint32_t>(match);
            s.code_total = static_cast<uint32_t>(total);
        }
    }
    // The 129/129 speculative gate is published as <mode>_lossless by the engine's own bench lines.
    for (const auto& kv : parity->obj) {
        constexpr const char* kSuffix = "_lossless";
        const size_t n = std::strlen(kSuffix);
        if (kv.first.size() <= n || kv.first.compare(kv.first.size() - n, n, kSuffix) != 0) continue;
        if (!kv.second.is_object()) continue;
        double match = 0, total = 0;
        if (!json_number(&kv.second, "match", match) || !json_number(&kv.second, "total", total)) continue;
        if (s.has_spec && static_cast<uint32_t>(total) <= s.spec_total) continue;
        s.has_spec = true;
        s.spec_mode = kv.first.substr(0, kv.first.size() - n);
        s.spec_match = static_cast<uint32_t>(match);
        s.spec_total = static_cast<uint32_t>(total);
    }
    return s;
}

struct Step {
    std::string name;
    std::string status; // pass | fail | skip | needs-rig | not-run
    std::string reason;
    double duration_s = 0.0;
    std::string metrics = "{}";
};

Step make_step(const char* name, const char* status) {
    Step s;
    s.name = name;
    s.status = status;
    return s;
}

// ---------------------------------------------------------------------------------------------------- hashing
const char kSaltSeparator = '\x1f';

std::string hash_unique_id(Runner& runner, const gpu_family::Card& card, std::vector<std::string>& warnings) {
    if (!card.has_unique_id) {
        warnings.push_back("KFD unique_id unavailable; hashed_id omitted");
        return {};
    }
    // Per-report random salt, deliberately not stored: two reports about one card cannot be linked.
    const std::string salt = runner.read_file("/dev/urandom", 32);
    if (salt.size() < 16) {
        warnings.push_back("No random salt available; hashed_id omitted rather than an unsalted hash");
        return {};
    }
    std::string material = salt;
    material.push_back(kSaltSeparator);
    material += std::to_string(card.unique_id);
    const auto digest = bundle::sha256(reinterpret_cast<const uint8_t*>(material.data()), material.size());
    return "sha256:" + bundle::to_hex(digest);
}

// ----------------------------------------------------------------------------------------------------- steps
bool reference_architecture(const std::string& arch) {
    // The frozen Ornith oracle is the only model with built-in golden token references (its GGUF aliases).
    return arch == "ornith" || arch == "qwen35moe" || arch == "qwen3_5_moe";
}

std::vector<std::pair<std::string, std::string>> pin(uint32_t gpu) {
    return {{gpusel::kEnvVar, std::to_string(gpu)}};
}

// Parity may need more than one card: a 42.8 GiB-per-GPU reference model cannot be checked at TP=1 on a 32 GiB
// card, so the bench child is pinned to the whole selection instead of the measured card alone.
std::vector<std::pair<std::string, std::string>> pin_cards(const std::vector<uint32_t>& gpus) {
    std::string list;
    for (size_t i = 0; i < gpus.size(); ++i) {
        if (i) list += ',';
        list += std::to_string(gpus[i]);
    }
    return {{gpusel::kEnvVar, list}};
}

// The engine refuses a plan it cannot fit before loading anything: "gpu0 needs 29.82 GiB > 29.79 GiB VRAM".
// Only the two numbers are kept (the report never carries child output), and only that refusal turns parity into
// an honest "not applicable" instead of a failure of the card.
bool vram_refusal(const std::string& output, double* needs_gib, double* budget_gib) {
    const size_t at = output.find(" needs ");
    if (at == std::string::npos) return false;
    const size_t sep = output.find(" GiB > ", at);
    if (sep == std::string::npos || output.find(" GiB VRAM", sep) == std::string::npos) return false;
    const double need = std::strtod(output.c_str() + at + 7, nullptr);
    const double budget = std::strtod(output.c_str() + sep + 7, nullptr);
    if (!(need > 0.0) || !(budget > 0.0)) return false;
    if (needs_gib) *needs_gib = need;
    if (budget_gib) *budget_gib = budget;
    return true;
}

Step step_parity(const Options& o, Runner& runner, uint32_t gpu, const std::vector<uint32_t>& parity_gpus,
                 double& tok_s) {
    Step s = make_step("parity", "fail");
    const auto start = Clock::now();
    GgufFile model;
    if (!model.open(o.model)) {
        s.reason = "Model metadata unreadable; parity not executed";
        s.duration_s = seconds_since(start);
        return s;
    }
    const std::string arch = model.architecture();
    const std::string dir = runner.make_temp_dir();
    if (dir.empty()) {
        s.reason = "No scratch directory for scorecard or token dumps";
        s.duration_s = seconds_since(start);
        return s;
    }
    if (reference_architecture(arch)) {
        // Reuse the bench parity path: 32/32 code against the Tier-1 reference plus the 129/129 suffix gate.
        const std::string score = dir + "/parity.json";
        runner.remove(score);
        std::vector<std::string> argv = {o.exe, "bench", o.model, "--json-out", score, "--tp",
                                         std::to_string(parity_gpus.size())};
        if (parity_gpus.size() > 1u) {   // an explicit list keeps TP=N off the wrong (uneven) card pair
            argv.push_back("--gpu");
            argv.push_back(pin_cards(parity_gpus).front().second);
        }
        argv.push_back("--suffix-decode");
        const Command c = runner.run(argv, pin_cards(parity_gpus), 7200.0);
        const Scorecard card = parse_scorecard(runner.read_file(score));
        runner.remove(score);
        runner.remove(dir);
        s.duration_s = seconds_since(start);
        if (c.timed_out) { s.reason = "Bench parity timed out"; return s; }
        if (!c.started || c.exit_code != 0) {
            double needs_gib = 0.0, budget_gib = 0.0;
            if (vram_refusal(c.output, &needs_gib, &budget_gib)) {
                // Not a property of the card: the model needs more per-card VRAM than the runner's arena budget at
                // this TP. Report it as not applicable (parity is unobservable here), never as a failed parity.
                s = make_step("parity", "skip");
                s.reason = "Reference model does not fit the qualification layout; parity is not applicable";
                s.metrics = Fields().add("mode", jstr("reference-parity"))
                                    .add("tp", juint(static_cast<uint32_t>(parity_gpus.size())))
                                    .add("needs_gib", jnum(needs_gib))
                                    .add("vram_gib", jnum(budget_gib))
                                    .str();
                return s;
            }
            s.reason = "Bench parity exited without a result";
            return s;
        }
        if (!card.parsed) { s.reason = "Bench scorecard missing or unparsable"; return s; }
        tok_s = card.raw_tok_s;
        Fields metrics;
        metrics.add("mode", jstr("reference-parity"))
            .add("tp", juint(static_cast<uint32_t>(parity_gpus.size())))
            .add("code_match", juint(card.code_match))
            .add("code_total", juint(card.code_total))
            .add("spec_mode", jstr(card.has_spec ? card.spec_mode : ""))
            .add("spec_match", juint(card.spec_match))
            .add("spec_total", juint(card.spec_total))
            .add("tok_s", jnum(card.raw_tok_s));
        s.metrics = metrics.str();
        if (!card.has_code || card.code_total != 32) {
            s.reason = "Code parity reference is missing or not the 32-token capture";
            return s;
        }
        if (card.code_match != card.code_total) {
            s.reason = "Greedy code tokens diverge from the 32-token reference";
            return s;
        }
        if (!card.has_spec || card.spec_total != 129) {
            s.reason = "Speculative parity is missing or not the 129-token capture";
            return s;
        }
        if (card.spec_match != card.spec_total) {
            s.reason = "Speculative decode is not lossless against the 129-token reference";
            return s;
        }
        s.status = "pass";
        s.reason.clear();
        return s;
    }
    // Not the reference model: same binary, same prompt, two runs must produce identical greedy tokens.
    const std::string first = dir + "/first.tokens", second = dir + "/second.tokens";
    runner.remove(first);
    runner.remove(second);
    auto one = [&](const std::string& out) {
        return runner.run({o.exe, "run", o.model, "--prompt", "Write one sentence about a two-card workstation.",
                           "-n", "32", "--dump-tokens", out},
                          pin(gpu), 3600.0);
    };
    const Command a = one(first);
    const Command b = one(second);
    const std::string ta = runner.read_file(first), tb = runner.read_file(second);
    runner.remove(first);
    runner.remove(second);
    runner.remove(dir);
    s.duration_s = seconds_since(start);
    if (a.timed_out || b.timed_out) { s.reason = "Self-consistency run timed out"; return s; }
    if (!a.started || !b.started || a.exit_code != 0 || b.exit_code != 0) {
        s.reason = "Self-consistency run exited without tokens";
        return s;
    }
    uint32_t tokens = 0;
    for (size_t i = 0; i < ta.size(); ++i) {
        const bool space = ta[i] == ' ' || ta[i] == '\n' || ta[i] == '\t' || ta[i] == '\r';
        if (!space && (i == 0 || ta[i - 1] == ' ' || ta[i - 1] == '\n' || ta[i - 1] == '\t' || ta[i - 1] == '\r'))
            ++tokens;
    }
    tok_s = gen_tok_s(a.output);
    Fields metrics;
    metrics.add("mode", jstr("self-consistency"))
        .add("runs", "2")
        .add("tokens", juint(tokens))
        .add("identical", jbool(!ta.empty() && ta == tb))
        .add("tok_s", jnum(tok_s));
    s.metrics = metrics.str();
    if (ta.empty() || ta != tb) {
        s.reason = "Two greedy runs of the same prompt diverged";
        return s;
    }
    s.status = "pass";
    s.reason.clear();
    return s;
}

Step step_soak(const Options& o, Runner& runner, uint32_t gpu, double& host_wall_gbs) {
    Step s = make_step("soak-600s", "fail");
    const auto start = Clock::now();
    if (o.soak_seconds < kSoakSeconds) {
        s.reason = "Qualification soak must be at least 600 s";
        s.duration_s = seconds_since(start);
        return s;
    }
    std::vector<std::string> argv = {o.exe, "soak", "--seconds", std::to_string(o.soak_seconds),
                                     "--gib", std::to_string(o.soak_gib)};
    if (!o.hsaco_dir.empty()) { argv.push_back("--hsaco-dir"); argv.push_back(o.hsaco_dir); }
    const Command c = runner.run(argv, pin(gpu), static_cast<double>(o.soak_seconds) + 1800.0);
    s.duration_s = seconds_since(start);
    if (c.timed_out) { s.reason = "Soak timed out"; return s; }
    if (!c.started || c.exit_code != 0) { s.reason = "Soak exited without a result"; return s; }
    uint32_t measured = 0;
    uint64_t mismatches = 0, ce_delta = 0;
    double gbs = -1.0;
    size_t begin = 0;
    while (begin < c.output.size()) {
        size_t end = c.output.find('\n', begin);
        if (end == std::string::npos) end = c.output.size();
        const std::string line = c.output.substr(begin, end - begin);
        begin = end + 1;
        if (line.find("[SOAK gpu") == std::string::npos) continue;
        if (line.find("mismatches=") != std::string::npos) {
            ++measured;
            mismatches += uint_after(line, "mismatches=");
            const double wall = number_after(line, "GB/s by host wall (");
            if (wall >= 0.0) gbs = gbs < 0.0 ? wall : std::min(gbs, wall);
            continue;
        }
        if (line.find("umc CE delta=") != std::string::npos) ce_delta = uint_after(line, "umc CE delta=");
    }
    host_wall_gbs = gbs < 0.0 ? 0.0 : gbs;
    Fields metrics;
    metrics.add("seconds", juint(o.soak_seconds))
        .add("gib", juint(o.soak_gib))
        .add("passes_measured", juint(measured))
        .add("mismatches", juint(mismatches))
        .add("host_wall_gbs", jnum(host_wall_gbs))
        .add("ce_delta_reported", juint(ce_delta));
    s.metrics = metrics.str();
    if (measured < 2) { s.reason = "Soak reported no single-chunk and full-arena pass"; return s; }
    if (mismatches != 0) { s.reason = "Soak data-pattern mismatches on the selected card"; return s; }
    s.status = "pass";
    s.reason.clear();
    return s;
}

Step step_ecc(const Ras& before, const Ras& after, bool have_render_node) {
    Step s = make_step("ecc-delta", "fail");
    if (!have_render_node || !before.present || !after.present) {
        s.status = "skip";
        s.reason = before.present || after.present ? "RAS counters disappeared during the run"
                                                   : "No RAS counter blocks for this card; ECC evidence unavailable";
        s.metrics = Fields().add("blocks", juint(0)).str();
        return s;
    }
    const uint64_t ce = after.ce >= before.ce ? after.ce - before.ce : after.ce;
    const uint64_t ue = after.ue >= before.ue ? after.ue - before.ue : after.ue;
    const uint64_t de = after.de >= before.de ? after.de - before.de : after.de;
    Fields metrics;
    metrics.add("blocks", juint(before.blocks))
        .add("ce_before", juint(before.ce))
        .add("ce_after", juint(after.ce))
        .add("ce_delta", juint(ce))
        .add("ue_delta", juint(ue))
        .add("de_delta", juint(de));
    s.metrics = metrics.str();
    if (ce != 0 || ue != 0 || de != 0) {
        s.reason = "Non-zero RAS delta across the qualification run";
        return s;
    }
    s.status = "pass";
    s.reason.clear();
    return s;
}

} // namespace

// ------------------------------------------------------------------------------------------------------ RAS
Ras read_ras(const std::string& root, uint32_t drm_render_minor) {
    Ras out;
    const fs::path dir = fs::path(join(join(root, "sys/class/drm"),
                                       "renderD" + std::to_string(drm_render_minor) + "/device/ras"));
    std::error_code ec;
    if (!fs::is_directory(dir, ec) || ec) return out;
    uint64_t ce = 0, ue = 0, de = 0;
    uint32_t blocks = 0;
    std::vector<fs::path> files;
    for (fs::directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec)) files.push_back(it->path());
    if (ec) return out;
    std::sort(files.begin(), files.end());
    for (const auto& file : files) {
        const std::string name = file.filename().string();
        constexpr const char* kSuffix = "_err_count";
        const size_t n = std::strlen(kSuffix);
        if (name.size() <= n || name.compare(name.size() - n, n, kSuffix) != 0) continue;
        std::ifstream in(file);
        if (!in) return out;
        uint64_t block_ce = 0, block_ue = 0, block_de = 0;
        bool any = false;
        std::string line;
        while (std::getline(in, line)) {
            if (line.empty() || line[0] == '#') continue;
            const size_t colon = line.find(':');
            if (colon == std::string::npos) return out; // fail closed on an unknown layout
            std::string key = line.substr(0, colon);
            while (!key.empty() && (key.back() == ' ' || key.back() == '\t')) key.pop_back();
            size_t pos = colon + 1;
            while (pos < line.size() && (line[pos] == ' ' || line[pos] == '\t')) ++pos;
            if (pos == line.size() || line[pos] < '0' || line[pos] > '9') return out;
            char* stop = nullptr;
            const unsigned long long value = std::strtoull(line.c_str() + pos, &stop, 10);
            if (stop == line.c_str() + pos || (*stop != '\0' && *stop != ' ' && *stop != '\t' && *stop != '\r')) return out;
            if (key == "ce") { block_ce += value; any = true; }
            else if (key == "ue") { block_ue += value; any = true; }
            else if (key == "de") { block_de += value; any = true; }
            else return out;
        }
        if (!any) return out;
        ce += block_ce;
        ue += block_ue;
        de += block_de;
        ++blocks;
    }
    if (blocks == 0) return out;
    out.present = true;
    out.blocks = blocks;
    out.ce = ce;
    out.ue = ue;
    out.de = de;
    return out;
}

std::unique_ptr<Runner> system_runner() { return std::make_unique<SystemRunner>(); }

// --------------------------------------------------------------------------------------------- qualification
Report run_qualification(const Options& o, Runner& runner) {
    Report out;
    const gpu_family::Detection det = gpu_family::detect(o.root);
    std::vector<std::string> warnings = det.warnings;

    // The CLI exports --gpu / VJ_GPU_DEVICES as a canonical selection; qualification exercises the first
    // selected card and pins every child to it, so measured evidence always matches the reported index.
    uint32_t gpu = o.gpu;
    std::vector<uint32_t> selected;
    {
        gpusel::Selection selection;
        std::string why;
        if (gpusel::resolve(nullptr, std::getenv(gpusel::kEnvVar), selection, &why) && !selection.all &&
            !selection.indices.empty()) {
            selected = selection.indices;
            gpu = selection.indices.front();
        } else if (!why.empty()) {
            warnings.push_back("GPU selection could not be resolved; measuring the first card");
        }
    }
    // Parity runs on as many cards as the model needs (--tp), taken from the same selection so a pinned even-split
    // pair such as 0,2 stays intact; the soak and the RAS/ECC delta stay on the measured card.
    std::vector<uint32_t> parity_gpus{gpu};
    if (o.parity_tp > 1u) {
        parity_gpus.clear();
        if (selected.size() >= o.parity_tp) {
            parity_gpus.assign(selected.begin(), selected.begin() + static_cast<std::ptrdiff_t>(o.parity_tp));
        } else {
            for (uint32_t i = 0; i < o.parity_tp; ++i) parity_gpus.push_back(i);
        }
        if (selected.size() < o.parity_tp)
            warnings.push_back("Fewer selected GPUs than --tp; parity runs on the first cards of the rig");
    }
    const bool kfd = runner.exists(join(o.root, "dev/kfd"));
    const gpu_family::Card* card = gpu < det.cards.size() ? &det.cards[gpu] : nullptr;
    std::vector<Step> steps;
    std::string hashed_id;
    double parity_tok_s = 0.0, soak_gbs = 0.0;

    if (!kfd) {
        for (const char* name : {"parity", "soak-600s", "ecc-delta"}) {
            Step s = make_step(name, "needs-rig");
            s.reason = "No KFD device node; GPU steps are not executable here";
            steps.push_back(s);
        }
        warnings.push_back("CPU-only host: qualification needs the card's rig");
        out.verdict = "needs-rig";
    } else if (card == nullptr) {
        for (const char* name : {"parity", "soak-600s", "ecc-delta"}) {
            Step s = make_step(name, "not-run");
            s.reason = "Selected card index is not in the KFD inventory";
            steps.push_back(s);
        }
        warnings.push_back("Selected card index is outside the detected inventory");
        out.verdict = "needs-rig";
    } else if (o.model.empty()) {
        Step parity = make_step("parity", "skip");
        parity.reason = "No model given; parity not executed";
        steps.push_back(parity);
        for (const char* name : {"soak-600s", "ecc-delta"}) {
            Step s = make_step(name, "not-run");
            s.reason = "No model given; nothing executed";
            steps.push_back(s);
        }
        warnings.push_back("KFD present but no model was given: no GPU step was executed");
        out.verdict = "needs-rig";
    } else {
        hashed_id = hash_unique_id(runner, *card, warnings);
        const Ras before = card->has_render_node ? read_ras(o.root, card->drm_render_minor) : Ras{};
        steps.push_back(step_parity(o, runner, gpu, parity_gpus, parity_tok_s));
        if (steps.back().status == "skip" && steps.back().reason.find("not applicable") != std::string::npos)
            warnings.push_back("Parity is not applicable at this TP; the report carries soak and RAS evidence only");
        steps.push_back(step_soak(o, runner, gpu, soak_gbs));
        const Ras after = card->has_render_node ? read_ras(o.root, card->drm_render_minor) : Ras{};
        steps.push_back(step_ecc(before, after, card->has_render_node));
        bool all = true;
        for (const auto& s : steps) all = all && s.status == "pass";
        out.verdict = all ? "qualified" : "unqualified";
    }
    out.qualified = out.verdict == "qualified";

    Fields report;
    report.add("schema", jstr(kSchema))
        .add("schema_version", "2")
        .add("generated_utc", jstr(utc_now()))
        .add("verdict", jstr(out.verdict))
        .add("qualified", jbool(out.qualified))
        .add("card_index", juint(gpu))
        .add("sku", jstr(card ? card->capabilities.sku : std::string("unknown")));

    std::string cards = "[";
    for (size_t i = 0; i < det.cards.size(); ++i) {
        if (i) cards += ',';
        cards += gpu_family::card_json(det.cards[i]);
    }
    cards += ']';
    report.add("cards", cards);
    if (!hashed_id.empty()) report.add("hashed_id", jstr(hashed_id));
    std::string step_list = "[";
    for (size_t i = 0; i < steps.size(); ++i) {
        if (i) step_list += ',';
        Fields s;
        s.add("name", jstr(steps[i].name))
            .add("status", jstr(steps[i].status))
            .add("duration_s", jnum(steps[i].duration_s, 2))
            .add("metrics", steps[i].metrics)
            .add("reason", jstr(steps[i].reason));
        step_list += s.str();
    }
    step_list += ']';
    report.add("gpu_steps", step_list);
    report.add("throughput",
               Fields().add("parity_tok_s", jnum(parity_tok_s)).add("soak_host_wall_gbs", jnum(soak_gbs)).str());
    std::string warning_list = "[";
    for (size_t i = 0; i < warnings.size(); ++i) {
        if (i) warning_list += ',';
        warning_list += jstr(warnings[i]);
    }
    warning_list += ']';
    report.add("warnings", warning_list);
    out.json = report.str() + "\n";
    return out;
}

// ------------------------------------------------------------------------------------------------ validator
namespace {

bool is_hex(char c) {
    return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
}

bool has_bdf(const std::string& s) {
    for (size_t i = 0; i + 12 <= s.size(); ++i) {
        if (!(is_hex(s[i]) && is_hex(s[i + 1]) && is_hex(s[i + 2]) && is_hex(s[i + 3]) && s[i + 4] == ':')) continue;
        if (!(is_hex(s[i + 5]) && is_hex(s[i + 6]) && s[i + 7] == ':')) continue;
        if (!(is_hex(s[i + 8]) && is_hex(s[i + 9]) && s[i + 10] == '.' && s[i + 11] >= '0' && s[i + 11] <= '7'))
            continue;
        if (i > 0 && is_hex(s[i - 1])) continue;
        if (i + 12 < s.size() && is_hex(s[i + 12])) continue;
        return true;
    }
    return false;
}

bool has_long_digit_run(const std::string& s) {
    size_t run = 0;
    for (char c : s) {
        run = (c >= '0' && c <= '9') ? run + 1 : 0;
        if (run >= 8) return true;
    }
    return false;
}

bool forbidden_key(const std::string& key) {
    static const char* kKeys[] = {"host", "hostname", "host_name", "serial", "serial_number", "bdf",
                                  "pci_address", "pci_bdf", "location_id", "unique_id", "uuid", "node_id",
                                  "gpu_id", "path", "root", "model", "exe", "hsaco_dir", "user", "home"};
    for (const char* k : kKeys) if (key == k) return true;
    return false;
}

bool check_string(const std::string& s, const std::string& where, std::string* why) {
    if (s.find('/') != std::string::npos) { *why = where + ": contains a path separator"; return false; }
    if (s.find('\0') != std::string::npos) { *why = where + ": contains a NUL byte"; return false; }
    if (has_bdf(s)) { *why = where + ": contains a PCI address"; return false; }
    if (has_long_digit_run(s)) { *why = where + ": contains a raw numeric identifier"; return false; }
    return true;
}

bool check_value(const json::Value& v, const std::string& where, std::string* why) {
    switch (v.type) {
        case json::Value::Type::Null: case json::Value::Type::Bool: case json::Value::Type::Number:
            return true;
        case json::Value::Type::String: return check_string(v.str, where, why);
        case json::Value::Type::Array:
            for (size_t i = 0; i < v.arr.size(); ++i)
                if (!check_value(v.arr[i], where + "[]", why)) return false;
            return true;
        case json::Value::Type::Object:
            for (const auto& kv : v.obj) {
                if (forbidden_key(kv.first)) { *why = where + ": identifying field '" + kv.first + "'"; return false; }
                // A random digest legitimately contains long digit runs; its shape is checked by the caller.
                if (kv.first == "hashed_id" && kv.second.is_string()) continue;
                if (!check_value(kv.second, where + "." + kv.first, why)) return false;
            }
            return true;
    }
    *why = where + ": unknown JSON type";
    return false;
}

bool only_keys(const json::Value& object, const char* const* allowed, size_t n, const std::string& where,
               std::string* why) {
    if (!object.is_object()) { *why = where + ": expected an object"; return false; }
    for (const auto& kv : object.obj) {
        bool ok = false;
        for (size_t i = 0; i < n; ++i) ok = ok || kv.first == allowed[i];
        if (!ok) { *why = where + ": unexpected field '" + kv.first + "'"; return false; }
    }
    return true;
}

} // namespace

bool validate_report(const std::string& json_text, std::string* why) {
    std::string scratch;
    std::string* reason = why ? why : &scratch;
    json::Value root;
    if (!json::parse(json_text, root)) { *reason = "not valid JSON"; return false; }
    static const char* kTop[] = {"schema", "schema_version", "generated_utc", "verdict", "qualified",
                                 "card_index", "sku", "cards", "hashed_id", "gpu_steps", "throughput", "warnings"};
    if (!only_keys(root, kTop, sizeof(kTop) / sizeof(kTop[0]), "report", reason)) return false;
    const auto* schema = root.get("schema");
    if (!schema || !schema->is_string() || schema->str != kSchema) { *reason = "unknown schema"; return false; }
    const auto* version = root.get("schema_version");
    if (!version || !version->is_number() || version->num != 2.0) { *reason = "unsupported schema_version"; return false; }
    const auto* generated = root.get("generated_utc");
    if (!generated || !generated->is_string() || generated->str.size() != 20 || generated->str[4] != '-' ||
        generated->str[7] != '-' || generated->str[10] != 'T' || generated->str[19] != 'Z') {
        *reason = "generated_utc is not a UTC timestamp";
        return false;
    }
    const auto* verdict = root.get("verdict");
    if (!verdict || !verdict->is_string() ||
        (verdict->str != "qualified" && verdict->str != "unqualified" && verdict->str != "needs-rig")) {
        *reason = "verdict is missing or unknown";
        return false;
    }
    const auto* qualified = root.get("qualified");
    if (!qualified || !qualified->is_bool() || qualified->b != (verdict->str == "qualified")) {
        *reason = "qualified must agree with verdict";
        return false;
    }
    const auto* sku = root.get("sku");
    if (!sku || !sku->is_string() || sku->str.empty()) { *reason = "sku is missing"; return false; }
    const auto* hashed = root.get("hashed_id");
    if (hashed) {
        const bool shape = hashed->is_string() && hashed->str.rfind("sha256:", 0) == 0 &&
                           hashed->str.size() == 71;
        if (!shape) { *reason = "hashed_id is not a salted SHA-256 digest"; return false; }
        for (size_t i = 7; i < hashed->str.size(); ++i)
            if (!((hashed->str[i] >= '0' && hashed->str[i] <= '9') || (hashed->str[i] >= 'a' && hashed->str[i] <= 'f'))) {
                *reason = "hashed_id is not lowercase hex";
                return false;
            }
    }
    const auto* cards = root.get("cards");
    if (!cards || !cards->is_array()) { *reason = "cards must be an array"; return false; }
    static const char* kCard[] = {"family", "gfx_target", "cu", "vram_bytes", "nominal"};
    static const char* kNominal[] = {"source", "vram_gib", "hbm_gbs", "cu", "pcie_gen", "xgmi_capable",
                                     "large_bar_expected", "default_power_cap_w"};
    for (const auto& card : cards->arr) {
        if (!only_keys(card, kCard, sizeof(kCard) / sizeof(kCard[0]), "cards[]", reason)) return false;
        const auto* nominal = card.get("nominal");
        if (nominal && !nominal->is_null() &&
            !only_keys(*nominal, kNominal, sizeof(kNominal) / sizeof(kNominal[0]), "cards[].nominal", reason))
            return false;
    }
    const auto* steps = root.get("gpu_steps");
    if (!steps || !steps->is_array() || steps->arr.size() != 3) { *reason = "gpu_steps must list three steps"; return false; }
    static const char* kStep[] = {"name", "status", "duration_s", "metrics", "reason"};
    static const char* kNames[] = {"parity", "soak-600s", "ecc-delta"};
    static const char* kStatus[] = {"pass", "fail", "skip", "needs-rig", "not-run"};
    for (size_t i = 0; i < steps->arr.size(); ++i) {
        const auto& step = steps->arr[i];
        if (!only_keys(step, kStep, sizeof(kStep) / sizeof(kStep[0]), "gpu_steps[]", reason)) return false;
        const auto* name = step.get("name");
        if (!name || !name->is_string() || name->str != kNames[i]) { *reason = "gpu_steps: unexpected step name"; return false; }
        bool known = false;
        const auto* status = step.get("status");
        if (status && status->is_string()) for (const char* s : kStatus) known = known || status->str == s;
        if (!known) { *reason = "gpu_steps: unknown status"; return false; }
        const auto* duration = step.get("duration_s");
        if (!duration || !duration->is_number() || duration->num < 0) { *reason = "gpu_steps: bad duration_s"; return false; }
        const auto* metrics = step.get("metrics");
        if (!metrics || !metrics->is_object()) { *reason = "gpu_steps: metrics must be an object"; return false; }
    }
    if (verdict->str == "qualified")
        for (const auto& step : steps->arr) {
            const auto* status = step.get("status");
            if (!status || !status->is_string() || status->str != "pass") {
                *reason = "qualified verdict with a non-passing step";
                return false;
            }
        }
    const auto* throughput = root.get("throughput");
    if (!throughput || !throughput->is_object()) { *reason = "throughput must be an object"; return false; }
    const auto* warnings = root.get("warnings");
    if (!warnings || !warnings->is_array()) { *reason = "warnings must be an array"; return false; }
    for (const auto& w : warnings->arr)
        if (!w.is_string()) { *reason = "warnings must be strings"; return false; }
    // Free-form numbers and strings (metrics, reasons, warnings, sku) still may not carry identity.
    for (const auto& kv : root.obj) {
        if (kv.first == "hashed_id") continue;
        if (!check_value(kv.second, kv.first, reason)) return false;
    }
    return true;
}

} // namespace vegajet::qualify
