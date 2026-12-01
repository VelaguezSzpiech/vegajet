// SPDX-License-Identifier: AGPL-3.0-only
#include "cli/hardware_report.hpp"
#include "core/gpu_family.hpp"
#include "core/qualify.hpp"
#include "core/vj_error.hpp"
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <fcntl.h>
#include <fstream>
#include <string>
#include <unistd.h>

namespace vegajet::cli {
namespace {

std::string own_binary() {
    char buf[4096];
    const ssize_t n = ::readlink("/proc/self/exe", buf, sizeof(buf) - 1);
    if (n <= 0) throw Error(ErrorCode::Io, "Cannot resolve the vegajet binary path for qualification steps");
    return std::string(buf, static_cast<size_t>(n));
}

uint32_t parse_count(const std::string& text, const char* what, uint32_t max) {
    if (text.empty() || text[0] == '-') throw Error(ErrorCode::Usage, std::string(what) + " must be a positive count");
    char* stop = nullptr;
    const unsigned long long value = std::strtoull(text.c_str(), &stop, 10);
    if (stop == text.c_str() || *stop != '\0' || value == 0 || value > max)
        throw Error(ErrorCode::Usage, std::string(what) + " is out of range");
    return static_cast<uint32_t>(value);
}

std::string read_small_file(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw Error(ErrorCode::Io, "Cannot read the qualification report for validation");
    std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    if (text.size() > (4u << 20)) throw Error(ErrorCode::Io, "Report is too large to be a qualification report");
    return text;
}

void write_exclusive(const std::string& path, const std::string& json) {
    // Exclusive create also refuses symlinks. No device file is ever opened by a probe.
    const int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
    if (fd < 0) throw Error(ErrorCode::Io, "Cannot create qualification report (destination must not exist)");
    size_t written = 0;
    bool ok = true;
    while (written < json.size()) {
        const auto n = ::write(fd, json.data() + written, json.size() - written);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) { ok = false; break; }
        written += static_cast<size_t>(n);
    }
    if (::close(fd) != 0) ok = false;
    if (!ok) {
        ::unlink(path.c_str());
        throw Error(ErrorCode::Io, "Unable to write qualification report");
    }
}

} // namespace

int run_hardware_report(const std::string& command, const std::vector<std::string>& args) {
    const bool qualify = command == "qualify";
    std::string root = "/", output = "qualification.json", model, hsaco_dir, validate;
    uint32_t soak_seconds = qualify::kSoakSeconds, soak_gib = 12, parity_tp = 1;
    bool root_given = false, output_given = false, report_given = false;
    bool model_given = false, hsaco_given = false;
    bool soak_given = false, gib_given = false, validate_given = false, tp_given = false;
    for (size_t i = 0; i < args.size(); ++i) {
        const auto& a = args[i];
        if (a == "--help" || a == "-h") {
            if (qualify)
                std::printf("Usage: vegajet qualify [--root DIR] [--model FILE] [--hsaco-dir DIR] [--soak-seconds N]\n"
                            "                      [--soak-gib GiB] [--tp N] [--out FILE] [--validate FILE]\n"
                            "Runs parity, a 600 s soak and a RAS/ECC delta as real commands when the KFD device\n"
                            "node exists, then writes one anonymised report. Without a model nothing is executed.\n"
                            "Parity runs on the first --tp cards of the selection (VJ_GPU_DEVICES); the soak and the\n"
                            "RAS delta stay on the measured card. Default report: qualification.json; never\n"
                            "overwrites. --validate only checks a file.\n");
            else
                std::printf("Usage: vegajet doctor --report [--root DIR]\nRead-only anonymized inventory.\n");
            return 0;
        }
        if (a == "--report" && !qualify && !report_given) { report_given = true; continue; }
        const bool is_root = a == "--root" && !root_given;
        const bool is_out = a == "--out" && qualify && !output_given;
        const bool is_model = a == "--model" && qualify && !model_given;
        const bool is_hsaco = a == "--hsaco-dir" && qualify && !hsaco_given;
        const bool is_seconds = a == "--soak-seconds" && qualify && !soak_given;
        const bool is_gib = a == "--soak-gib" && qualify && !gib_given;
        const bool is_validate = a == "--validate" && qualify && !validate_given;
        const bool is_tp = a == "--tp" && qualify && !tp_given;
        if (is_root || is_out || is_model || is_hsaco || is_seconds || is_gib || is_validate || is_tp) {
            if (i + 1 == args.size() || args[i + 1].empty() || args[i + 1].rfind("--", 0) == 0)
                throw Error(ErrorCode::Usage, "Hardware report option requires a value");
            const auto value = args[++i];
            if (is_root) { root = value; root_given = true; }
            else if (is_out) { output = value; output_given = true; }
            else if (is_model) { model = value; model_given = true; }
            else if (is_hsaco) { hsaco_dir = value; hsaco_given = true; }
            else if (is_seconds) { soak_seconds = parse_count(value, "--soak-seconds", 7u * 24u * 3600u); soak_given = true; }
            else if (is_gib) { soak_gib = parse_count(value, "--soak-gib", 30); gib_given = true; }
            else if (is_tp) { parity_tp = parse_count(value, "--tp", 8); tp_given = true; }
            else { validate = value; validate_given = true; }
            continue;
        }
        throw Error(ErrorCode::Usage, "Unknown, duplicate or incompatible hardware report option");
    }
    if (!qualify) {
        const auto json = gpu_family::doctor_report_json(root);
        if (std::fwrite(json.data(), 1, json.size(), stdout) != json.size() || std::fflush(stdout) != 0)
            throw Error(ErrorCode::Io, "Unable to print hardware report");
        return 0;
    }
    if (validate_given) {
        if (output_given || model_given || hsaco_given || soak_given || gib_given || tp_given)
            throw Error(ErrorCode::Usage, "--validate checks one file and accepts no execution options");
        std::string why;
        if (!qualify::validate_report(read_small_file(validate), &why)) {
            std::fprintf(stderr, "qualify report rejected: %s\n", why.c_str());
            return 1;
        }
        std::printf("qualify report: valid\n");
        return 0;
    }
    qualify::Options options;
    options.root = root;
    options.model = model;
    options.exe = own_binary();
    options.hsaco_dir = hsaco_dir;
    options.soak_seconds = soak_seconds;
    options.soak_gib = soak_gib;
    options.parity_tp = parity_tp;
    auto runner = qualify::system_runner();
    const auto report = qualify::run_qualification(options, *runner);
    std::string why;
    if (!qualify::validate_report(report.json, &why))
        throw Error(ErrorCode::Io, "Generated qualification report failed the anonymisation gate: " + why);
    write_exclusive(output, report.json);
    return 0;
}
} // namespace vegajet::cli
