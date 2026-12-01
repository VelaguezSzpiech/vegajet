// SPDX-License-Identifier: AGPL-3.0-only
// VJ-213 CPU proof of the GPU qualification path: a fake runner supplies the bench scorecard, soak output and
// token dumps, so every step decision (pass/fail/skip/needs-rig), the RAS delta and the anonymisation gate are
// exercised without a GPU. Real RAS counters come from the shared sysfs fixtures.
#include "core/gpu_family.hpp"
#include "core/qualify.hpp"
#include "tests/test_common.hpp"

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <csignal>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

namespace fs = std::filesystem;
namespace q = vegajet::qualify;

namespace {

void check(bool value, const char* message) {
    if (!value) throw std::runtime_error(message);
}

struct ScratchDir {
    fs::path root;
    ScratchDir() {
        std::string pattern = (fs::temp_directory_path() / "vj-qualify-XXXXXX").string();
        char* made = mkdtemp(pattern.data());
        check(made != nullptr, "mkdtemp failed");
        root = made;
    }
    ~ScratchDir() {
        std::error_code ec;
        fs::remove_all(root, ec);
    }
};

std::string read_all(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

void write_all(const fs::path& path, const std::string& text) {
    fs::create_directories(path.parent_path());
    std::ofstream out(path, std::ios::binary);
    out << text;
    check(bool(out), "scratch write failed");
}

struct Call {
    std::vector<std::string> argv;
    std::vector<std::pair<std::string, std::string>> env;
};

struct FakeRunner final : q::Runner {
    bool kfd = true;
    std::string salt = std::string(32, 'k');
    std::string temp = "/fake-qualify-scratch";
    std::map<std::string, std::string> files;
    std::function<q::Command(const std::vector<std::string>&)> handler;
    std::vector<Call> calls;

    bool exists(const std::string& path) override {
        if (path.size() >= 7 && path.compare(path.size() - 7, 7, "dev/kfd") == 0) return kfd;
        std::error_code ec;
        return fs::exists(path, ec) && !ec;
    }
    std::string read_file(const std::string& path, size_t max_bytes) override {
        if (path == "/dev/urandom") return salt.substr(0, std::min(salt.size(), max_bytes));
        auto it = files.find(path);
        if (it != files.end()) return it->second;
        return read_all(path);
    }
    q::Command run(const std::vector<std::string>& argv, const std::vector<std::pair<std::string, std::string>>& env,
                   double) override {
        calls.push_back(Call{argv, env});
        q::Command c;
        c.started = true;
        c.exit_code = 0;
        c.seconds = 1.0;
        if (handler) return handler(argv);
        return c;
    }
    std::string make_temp_dir() override { return temp; }
    void remove(const std::string& path) override { files.erase(path); }
};

std::string scorecard(const std::string& arch, int code_match, int code_total, int spec_match, int spec_total,
                      double tok_s) {
    return std::string("{\"schema\":\"vegajet.bench.v1\",\"meta\":{\"architecture\":\"") + arch +
           "\"},\"throughput\":{\"raw_m1_tok_s\":" + std::to_string(tok_s) + "},\"parity\":{\"code_vs_tier1\":" +
           "{\"match\":" + std::to_string(code_match) + ",\"total\":" + std::to_string(code_total) +
           ",\"verdict\":\"PASS\"},\"suffix_lossless\":{\"match\":" + std::to_string(spec_match) +
           ",\"total\":" + std::to_string(spec_total) + "}}}\n";
}

std::string soak_output(uint64_t mismatches) {
    return "[SOAK gpu0 synthetic-card] A: 1 x 512 MiB read  passes=3  1000.0 GB/s by s_memrealtime (0.100 ms/pass)"
           "  900.0 GB/s by host wall (0.110 ms/pass)  mismatches=" +
           std::to_string(mismatches) +
           "\n[SOAK gpu0 synthetic-card] B: full arena       passes=3  800.0 GB/s by s_memrealtime (0.200 ms/pass)"
           "  700.0 GB/s by host wall (0.220 ms/pass)  mismatches=" +
           std::to_string(mismatches) + "\n[SOAK gpu0 synthetic-card] umc CE delta=0\n";
}

q::Options options_for(const fs::path& root, const fs::path& model) {
    q::Options o;
    o.root = root.string();
    o.model = model.string();
    o.exe = "/fake/vegajet";
    o.soak_seconds = q::kSoakSeconds;
    return o;
}

void write_gguf(const fs::path& path, const std::string& arch) {
    vjtest::GgufWriter writer;
    writer.kv_str("general.architecture", arch);
    const auto bytes = writer.build();
    write_all(path, std::string(bytes.begin(), bytes.end()));
}

std::string json_string_field(const std::string& json, const std::string& key) {
    const std::string needle = "\"" + key + "\":\"";
    const size_t at = json.find(needle);
    if (at == std::string::npos) return {};
    const size_t begin = at + needle.size();
    const size_t end = json.find('"', begin);
    return json.substr(begin, end - begin);
}

q::Command ok_command() {
    q::Command c;
    c.started = true;
    c.exit_code = 0;
    c.seconds = 1.0;
    return c;
}

// Every scenario needs the same bench/soak behaviour; `extra` runs last and may override it.
std::function<q::Command(const std::vector<std::string>&)> rig_handler(
    FakeRunner& fake, const std::function<q::Command(const std::vector<std::string>&)>& extra) {
    return [&fake, extra](const std::vector<std::string>& argv) -> q::Command {
        q::Command c = ok_command();
        if (argv.size() > 1 && argv[1] == "bench") {
            fake.files[fake.temp + "/parity.json"] = scorecard("ornith", 32, 32, 129, 129, 41.5);
        } else if (argv.size() > 1 && argv[1] == "soak") {
            c.output = soak_output(0);
        } else {
            c.started = false;
        }
        if (extra) {
            q::Command overridden = extra(argv);
            if (overridden.started) return overridden;
        }
        return c;
    };
}

} // namespace

int main(int argc, char** argv) {
    try {
        check(argc == 2, "fixture directory required");
        const fs::path fixtures(argv[1]);
        unsetenv("VJ_GPU_DEVICES");
        ScratchDir scratch;
        const auto reference_model = scratch.root / "ornith.model";
        write_gguf(reference_model, "ornith");
        const auto other_model = scratch.root / "other.model";
        write_gguf(other_model, "gptoss");

        // ---- RAS: real fixture sysfs, summed over every block; absent or ambiguous counters fail closed.
        const q::Ras ras = q::read_ras(fixtures / "mi50_32_x1", 128);
        check(ras.present && ras.blocks == 3 && ras.ce == 4 && ras.ue == 0 && ras.de == 0, "RAS sum");
        check(!q::read_ras(fixtures / "radeon_vii_x1", 128).present, "absent RAS must not be present");
        check(!q::read_ras(fixtures / "mi50_32_x1", 129).present, "wrong minor must not read a counter");

        // ---- Reference model: bench scorecard drives 32/32 code + 129/129 spec.
        {
            FakeRunner fake;
            fake.handler = rig_handler(fake, nullptr);
            const q::Report report =
                q::run_qualification(options_for(fixtures / "mi50_32_x1", reference_model), fake);
            check(report.qualified && report.verdict == "qualified", "reference rig must qualify");
            check(json_string_field(report.json, "verdict") == "qualified", "verdict field");
            check(json_string_field(report.json, "sku") == "MI50-32", "sku field");
            check(report.json.find("\"card_index\":0") != std::string::npos, "card index");
            check(report.json.find("\"code_match\":32") != std::string::npos, "code parity recorded");
            check(report.json.find("\"spec_total\":129") != std::string::npos, "spec parity recorded");
            check(report.json.find("\"parity_tok_s\":41.500") != std::string::npos, "throughput recorded");
            check(report.json.find("\"ce_delta\":0") != std::string::npos, "RAS delta recorded");
            check(report.json.find("\"host_wall_gbs\":700.000") != std::string::npos, "soak throughput recorded");
            const std::string hashed = json_string_field(report.json, "hashed_id");
            check(hashed.rfind("sha256:", 0) == 0 && hashed.size() == 71, "salted hash shape");
            check(report.json.find("712345678901") == std::string::npos, "raw unique_id leaked");
            check(report.json.find("renderD") == std::string::npos, "render node leaked");
            check(report.json.find(fixtures.string()) == std::string::npos, "fixture path leaked");
            std::string why;
            check(q::validate_report(report.json, &why), ("self-validation: " + why).c_str());
            check(fake.calls.size() == 2, "one bench and one soak");
            check(fake.calls[0].argv.size() > 1 && fake.calls[0].argv[1] == "bench", "bench for a reference model");
            bool pinned = !fake.calls.empty();
            for (const auto& call : fake.calls) {
                bool found = false;
                for (const auto& kv : call.env) found = found || (kv.first == "VJ_GPU_DEVICES" && kv.second == "0");
                pinned = pinned && found;
            }
            check(pinned, "every child is pinned to the measured card");
        }
        // ---- Parity at TP=2: the bench child follows the pinned pair, the soak stays on the measured card.
        {
            FakeRunner fake;
            fake.handler = rig_handler(fake, nullptr);
            q::Options o = options_for(fixtures / "mi50_32_x1", reference_model);
            o.parity_tp = 2;
            setenv("VJ_GPU_DEVICES", "0,2", 1);
            const q::Report report = q::run_qualification(o, fake);
            unsetenv("VJ_GPU_DEVICES");
            check(report.qualified, "TP=2 parity still qualifies");
            const auto& bench = fake.calls.front().argv;
            const auto tp_at = std::find(bench.begin(), bench.end(), "--tp");
            const bool tp2 = tp_at != bench.end() && std::next(tp_at) != bench.end() && *std::next(tp_at) == "2";
            check(bench.size() > 1 && bench[1] == "bench" && tp2, "bench runs at --tp 2");
            check(std::find(bench.begin(), bench.end(), "0,2") != bench.end(), "bench pins the selected pair");
            bool bench_pinned = false, soak_pinned = false;
            for (const auto& kv : fake.calls[0].env) bench_pinned = bench_pinned || (kv.first == "VJ_GPU_DEVICES" && kv.second == "0,2");
            for (const auto& kv : fake.calls[1].env) soak_pinned = soak_pinned || (kv.first == "VJ_GPU_DEVICES" && kv.second == "0");
            check(bench_pinned, "parity child is pinned to the pair");
            check(soak_pinned, "soak stays on the measured card");
            check(report.json.find("\"tp\":2") != std::string::npos, "step metrics record the TP");
            std::string why;
            check(q::validate_report(report.json, &why), ("TP=2 report validates: " + why).c_str());
        }
        // ---- A model that does not fit the layout is "not applicable", not a failed parity (VJ-213 on a 32 GiB card).
        {
            FakeRunner fake;
            fake.handler = rig_handler(fake, [](const std::vector<std::string>& argv) -> q::Command {
                q::Command c;
                if (argv.size() > 1 && argv[1] == "bench") {
                    c.started = true;
                    c.exit_code = 3;
                    c.output = "== bench plan: plugin=ornith arch=qwen35moe TP=2 ctx=8192 reuse=1.0 -> fits\n"
                               "[ornith::gpu] ERROR: gpu0 needs 29.82 GiB > 29.79 GiB VRAM\n";
                }
                return c;
            });
            q::Options o = options_for(fixtures / "mi50_32_x1", reference_model);
            o.parity_tp = 2;
            const q::Report report = q::run_qualification(o, fake);
            check(!report.qualified, "an unobservable parity cannot qualify the card");
            check(report.json.find("\"name\":\"parity\",\"status\":\"skip\"") != std::string::npos, "parity is a skip");
            check(report.json.find("not applicable") != std::string::npos, "reason says not applicable");
            check(report.json.find("\"needs_gib\":29.820") != std::string::npos, "the refusal numbers are kept");
            check(report.json.find("\"status\":\"pass\"") != std::string::npos, "soak and ECC still run and pass");
            std::string why;
            check(q::validate_report(report.json, &why), ("not-applicable report validates: " + why).c_str());
        }
        // ---- A bench that fails for another reason is still a failure.
        {
            FakeRunner fake;
            fake.handler = rig_handler(fake, [](const std::vector<std::string>& argv) -> q::Command {
                q::Command c;
                if (argv.size() > 1 && argv[1] == "bench") {
                    c.started = true;
                    c.exit_code = 3;
                    c.output = "[vegajet] bench: kernel image missing\n";
                }
                return c;
            });
            const q::Report report =
                q::run_qualification(options_for(fixtures / "mi50_32_x1", reference_model), fake);
            check(report.json.find("\"name\":\"parity\",\"status\":\"fail\"") != std::string::npos,
                  "a non-VRAM bench failure stays a fail");
        }
        // ---- Failures: short code parity, short spec parity, soak mismatch, bench exit.
        for (int variant = 0; variant < 3; ++variant) {
            FakeRunner fake;
            fake.handler = rig_handler(fake, [&](const std::vector<std::string>& argv) -> q::Command {
                q::Command c;
                if (argv.size() > 1 && argv[1] == "bench")
                    fake.files[fake.temp + "/parity.json"] =
                        variant == 0 ? scorecard("ornith", 31, 32, 129, 129, 41.5)
                                     : scorecard("ornith", 32, 32, 128, 129, 41.5);
                if (variant == 2 && argv.size() > 1 && argv[1] == "soak") {
                    c.started = true;
                    c.exit_code = 0;
                    c.output = soak_output(1);
                }
                return c;
            });
            const q::Report report =
                q::run_qualification(options_for(fixtures / "mi50_32_x1", reference_model), fake);
            check(!report.qualified && report.verdict == "unqualified", "parity/soak failure must not qualify");
        }
        {
            FakeRunner fake;
            fake.handler = rig_handler(fake, [](const std::vector<std::string>& argv) -> q::Command {
                q::Command c;
                if (argv.size() > 1 && argv[1] == "bench") {
                    c.started = true;
                    c.exit_code = 2;
                }
                return c;
            });
            const q::Report report =
                q::run_qualification(options_for(fixtures / "mi50_32_x1", reference_model), fake);
            check(!report.qualified, "bench exit must fail parity");
            check(report.json.find("\"name\":\"parity\",\"status\":\"fail\"") != std::string::npos, "parity fail");
        }
        // ---- ECC delta: a counter that moves during the run fails the step.
        {
            ScratchDir counters;
            fs::copy(fixtures / "mi50_32_x1", counters.root, fs::copy_options::recursive);
            FakeRunner fake;
            fake.handler = rig_handler(fake, [&](const std::vector<std::string>& argv) -> q::Command {
                q::Command c;
                if (argv.size() > 1 && argv[1] == "soak")
                    write_all(counters.root / "sys/class/drm/renderD128/device/ras/umc_err_count",
                              "ce: 4\nue: 0\nde: 0\n");
                return c;
            });
            const q::Report report = q::run_qualification(options_for(counters.root, reference_model), fake);
            check(!report.qualified, "ECC delta must fail qualification");
            check(report.json.find("\"ce_delta\":1") != std::string::npos, "delta is after minus before");
        }
        // ---- A card without RAS counters cannot claim ECC evidence.
        {
            FakeRunner fake;
            fake.handler = rig_handler(fake, nullptr);
            const q::Report report =
                q::run_qualification(options_for(fixtures / "radeon_vii_x1", reference_model), fake);
            check(!report.qualified, "missing RAS must not qualify");
            check(report.json.find("\"name\":\"ecc-delta\",\"status\":\"skip\"") != std::string::npos,
                  "missing RAS is a skip");
        }
        // ---- Non-reference model: two identical greedy runs, then a divergence.
        auto run_handler = [&](FakeRunner& fake, bool identical) {
            uint32_t runs = 0;
            return [&fake, identical, runs](const std::vector<std::string>& argv) mutable -> q::Command {
                q::Command c;
                if (argv.size() > 1 && argv[1] == "run") {
                    std::string path;
                    for (size_t i = 0; i + 1 < argv.size(); ++i)
                        if (argv[i] == "--dump-tokens") path = argv[i + 1];
                    check(!path.empty(), "dump-tokens missing");
                    c.started = true;
                    c.exit_code = 0;
                    c.output = "[GEN 12.50 tok/s]: text\n";
                    fake.files[path] = identical ? "1 2 3 4 5\n" : (runs == 0 ? "1 2 3\n" : "1 2 4\n");
                    ++runs;
                    return c;
                }
                if (argv.size() > 1 && argv[1] == "soak") {
                    c.started = true;
                    c.exit_code = 0;
                    c.output = soak_output(0);
                    return c;
                }
                c.started = true;
                c.exit_code = 2;
                return c;
            };
        };
        {
            FakeRunner fake;
            fake.handler = run_handler(fake, true);
            const q::Report report = q::run_qualification(options_for(fixtures / "mi50_32_x1", other_model), fake);
            check(report.qualified, "identical greedy runs qualify a non-reference model");
            check(report.json.find("\"mode\":\"self-consistency\"") != std::string::npos, "self-consistency mode");
            check(report.json.find("\"tokens\":5") != std::string::npos, "token count recorded");
            check(fake.calls.size() == 3, "two run invocations plus soak");
            check(fake.calls[0].argv.size() > 1 && fake.calls[0].argv[1] == "run", "no bench for a foreign model");
        }
        {
            FakeRunner fake;
            fake.handler = run_handler(fake, false);
            const q::Report report = q::run_qualification(options_for(fixtures / "mi50_32_x1", other_model), fake);
            check(!report.qualified, "divergent greedy runs must fail");
        }
        // ---- CPU gates: no KFD, and KFD without a model.
        {
            FakeRunner fake;
            fake.kfd = false;
            const q::Report report =
                q::run_qualification(options_for(fixtures / "mi50_32_x1", reference_model), fake);
            check(!report.qualified && report.verdict == "needs-rig", "no KFD is needs-rig");
            check(fake.calls.empty(), "no KFD must not execute anything");
            check(report.json.find("\"status\":\"needs-rig\"") != std::string::npos, "needs-rig status");
            check(json_string_field(report.json, "hashed_id").empty(), "no execution, no hash");
        }
        {
            FakeRunner fake;
            const q::Report report = q::run_qualification(options_for(fixtures / "mi50_32_x1", ""), fake);
            check(!report.qualified && fake.calls.empty(), "no model must not execute anything");
            check(report.json.find("\"name\":\"parity\",\"status\":\"skip\"") != std::string::npos, "parity skip");
            check(report.json.find("\"name\":\"soak-600s\",\"status\":\"not-run\"") != std::string::npos, "soak not-run");
        }
        // ---- A unique_id-less card omits the hash instead of publishing an unsalted guess.
        {
            FakeRunner fake;
            fake.handler = rig_handler(fake, nullptr);
            const q::Report report = q::run_qualification(options_for(fixtures / "mi60_x1", reference_model), fake);
            check(json_string_field(report.json, "hashed_id").empty(), "hash omitted without unique_id");
        }
        // ---- The anonymisation gate rejects identity fields, addresses, paths and raw numbers.
        {
            FakeRunner fake;
            fake.handler = rig_handler(fake, nullptr);
            const q::Report report =
                q::run_qualification(options_for(fixtures / "mi50_32_x1", reference_model), fake);
            std::string why;
            check(q::validate_report(report.json, &why), "baseline report validates");
            auto warnings_with = [&](const std::string& entry) {
                std::string text = report.json;
                const std::string empty = "\"warnings\":[]";
                const size_t at = text.find(empty);
                check(at != std::string::npos, "scenario needs empty warnings");
                text.replace(at, empty.size(), "\"warnings\":[\"" + entry + "\"]");
                return text;
            };
            check(!q::validate_report(warnings_with(std::string("0000") + ":" + "0a:" + "00" + ".0"), &why),
                  "PCI address rejected");
            check(!q::validate_report(warnings_with(std::string("a") + "/" + "b"), &why), "path rejected");
            check(!q::validate_report(warnings_with("712345678901"), &why), "raw identifier rejected");
            const std::string with_host = report.json.substr(0, 1) + "\"hostname\":\"rig\"," + report.json.substr(1);
            check(!q::validate_report(with_host, &why), "unknown field rejected");
            std::string key_report = report.json;
            key_report.replace(key_report.find("\"warnings\":["), 12, "\"unique_id\":\"x\",\"warnings\":[");
            check(!q::validate_report(key_report, &why), "identifying field rejected");
            check(!q::validate_report("{", &why), "truncated JSON rejected");
        }
        // ---- SystemRunner: a step must not outlive qualify. Kill a qualify stand-in with SIGKILL while its step
        // runs; the step (here `sleep`) must be gone soon after (PR_SET_PDEATHSIG), not orphaned to init.
        {
            const auto pidfile = scratch.root / "step.pid";
            const pid_t standin = ::fork();
            check(standin >= 0, "fork qualify stand-in");
            if (standin == 0) {
                auto runner = q::system_runner();
                runner->run({"/bin/sh", "-c", "echo $$ > '" + pidfile.string() + "'; exec sleep 30"}, {}, 60.0);
                ::_exit(0);
            }
            pid_t step = 0;
            for (int i = 0; i < 200 && step <= 0; ++i) {
                ::usleep(20000);
                std::ifstream in(pidfile);
                if (in) in >> step;
            }
            check(step > 0, "step started");
            ::usleep(100000); // let the shell exec into sleep
            ::kill(standin, SIGKILL);
            int st = 0;
            ::waitpid(standin, &st, 0);
            bool gone = false;
            for (int i = 0; i < 100 && !gone; ++i) {
                ::usleep(20000);
                std::ifstream stat("/proc/" + std::to_string(step) + "/stat");
                std::string line;
                std::getline(stat, line);
                const auto rp = line.rfind(')');
                gone = !stat || rp == std::string::npos || line.size() < rp + 3 || line[rp + 2] == 'Z';
            }
            if (!gone) ::kill(step, SIGKILL);
            check(gone, "step outlived qualify (PR_SET_PDEATHSIG missing)");
        }

        std::cout << "qualify fake-runner, RAS delta and anonymisation gate passed\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "test_qualify FAILED: " << e.what() << "\n";
        return 1;
    }
}
