// SPDX-License-Identifier: AGPL-3.0-only
#include "cli/hardware_report.hpp"
#include "core/gpu_family.hpp"
#include "core/vj_error.hpp"
#include <cerrno>
#include <cstdio>
#include <fcntl.h>
#include <unistd.h>

namespace vegajet::cli {
int run_hardware_report(const std::string& command, const std::vector<std::string>& args) {
    const bool qualify = command == "qualify";
    std::string root = "/", output = "qualification.json";
    bool root_given = false, output_given = false, report_given = false;
    for (size_t i = 0; i < args.size(); ++i) {
        const auto& a = args[i];
        if (a == "--help" || a == "-h") {
            if (qualify)
                std::printf("Usage: vegajet qualify [--root DIR] [--out FILE]\n"
                            "CPU skeleton, not GPU evidence. Default: qualification.json; never overwrites.\n");
            else
                std::printf("Usage: vegajet doctor --report [--root DIR]\nRead-only anonymized inventory.\n");
            return 0;
        }
        if (a == "--report" && !qualify && !report_given) { report_given = true; continue; }
        if ((a == "--root" && !root_given) || (a == "--out" && qualify && !output_given)) {
            if (i + 1 == args.size() || args[i + 1].empty() || args[i + 1].rfind("--", 0) == 0)
                throw Error(ErrorCode::Usage, "Hardware report option requires a value");
            const bool is_root = a == "--root";
            const auto value = args[++i];
            if (is_root) { root = value; root_given = true; }
            else { output = value; output_given = true; }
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
    const auto json = gpu_family::qualification_report_json(root);
    // Exclusive create also refuses symlinks. No device file is ever opened by a probe.
    const int fd = ::open(output.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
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
        ::unlink(output.c_str());
        throw Error(ErrorCode::Io, "Unable to write qualification report");
    }
    return 0;
}
} // namespace vegajet::cli
