// SPDX-License-Identifier: AGPL-3.0-only
// Lease-scoped Unix-socket hot-code server for `vegajet bench --serve-socket` (fast loop piece 1).
// One JSON object per newline-delimited request/response; sequential connections; no daemon, no dlopen.
// The socket loop and thermal/RAS guard are pure host logic (CPU-testable without a GPU).
#pragma once

#include <csignal>
#include <cstdint>
#include <string>
#include <vector>

namespace vegajet::benchsock {

struct ThermalReading {
    bool ok = true;
    bool skipped = false;
    double max_tmem_c = 0.0;
    std::string error;
};

// Checks <sysfs_root>/class/drm/card{1,2,3}/device/hwmon/hwmon*/temp3_input < 75000 (75 C)
// and <sysfs_root>/class/drm/card{1,2,3}/device/ras/umc_err_count with ue == 0 and de == 0.
// Missing/unreadable telemetry fails closed. Skips only when mock_backend and
// VJ_SOCKET_SKIP_THERMAL_TEST=1 (CPU unit tests on a mock backend).
ThermalReading check_thermal_guard(const std::string& sysfs_root, bool mock_backend);
ThermalReading check_thermal_guard_from_env(bool mock_backend);
double sample_max_tmem_c(const std::string& sysfs_root);  // ignore RAS/missing; -1 when nothing readable

struct EvalRequest {
    std::string hsaco_dir;
    std::string swap_one_module;  // single-file .hsaco hot-swap module name (e.g. "vj_ds41_raw_dual_v3")
    std::string swap_one_path;    // single-file .hsaco path (e.g. "/dev/shm/cand.hsaco")
    std::string prompt;
    int32_t n = 64;
    uint32_t sweep = 1;
    bool raw_prompt = false;
    bool mri = false;
    std::string s3;  // optional: count, text, m1, mtp
    double dspark_p_min = -1; // unset: inherit process defaults, no profiling
};

struct EvalResponse {
    bool ok = true;
    std::string error;
    double tok_s = 0.0;
    double decode_ms = 0.0;
    double prefill_ms = 0.0;
    double wall_ms = 0.0;
    uint64_t prompt_tokens = 0;
    uint64_t completion_tokens = 0;
    uint64_t output_bytes = 0;
    std::string output_sha256;
    std::vector<std::string> swapped;
    double max_tmem_c = 0.0;
    std::vector<std::string> mri_lines, spec_lines;
    bool shutdown = false;
    std::string output_hex;
    uint64_t spec_verified = 0, spec_accepted = 0;
};

class Session {
  public:
    virtual ~Session() = default;
    virtual int s3_ikey_mx4() const { return -1; }  // -1: extension unavailable
    virtual bool loaded() const { return true; }
    virtual std::string arch() const { return "deepseek_v41"; }
    virtual bool mock_backend() const { return false; }
    virtual EvalResponse eval(const EvalRequest& req) = 0;
    virtual void drain() {}  // wait idle / drain AQL queues before teardown
};

struct ServeOptions {
    std::string socket_path;
    double idle_timeout_s = 300.0;
    std::string sysfs_root;
    bool sysfs_root_set = false;
};

// One protocol line -> one JSON response line (newline not included). Exposed for unit tests.
// Thermal/RAS guard runs before every eval; refusals never call Session::eval().
std::string handle_request_line(Session& session, const std::string& line, const ServeOptions& opt,
                                bool* shutdown, bool* stop);

// Creates a Unix stream socket at opt.socket_path (unlinks stale path first, chmod 0600), serves sequential
// newline-delimited JSON clients until shutdown, SIGINT/SIGTERM, or idle timeout. On every clean exit path:
// session.drain(), socket unlink, previous signal handlers restored. Returns 0 on clean exit, 1 on setup error.
int serve_unix_socket(Session& session, const ServeOptions& opt);

}  // namespace vegajet::benchsock
