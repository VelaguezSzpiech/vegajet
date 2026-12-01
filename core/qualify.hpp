// SPDX-License-Identifier: AGPL-3.0-only
// VJ-213 community qualification: parity, 10-minute soak and RAS/ECC delta as real commands when /dev/kfd
// exists, collected into one anonymised, versioned JSON report. CPU-only by construction: every device file
// and every child process goes through Runner, so the GPU path is exercised on a CPU host with a fake
// runner (tests/test_qualify.cpp) and the report can never claim a step it did not observe.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace vegajet::qualify {

// The qualification soak is 600 s; a shorter soak is reported as a failure, never as a pass.
constexpr uint32_t kSoakSeconds = 600;
constexpr const char* kSchema = "vegajet.qualify.v1";

// One read-only snapshot of a card's amdgpu RAS counters, summed over every <block>_err_count file below
// <root>/sys/class/drm/renderD<minor>/device/ras. present is false when the card exposes no usable block.
struct Ras {
    bool present = false;
    uint32_t blocks = 0;
    uint64_t ce = 0, ue = 0, de = 0;
};
Ras read_ras(const std::string& root, uint32_t drm_render_minor);

struct Command {
    bool started = false;
    int exit_code = -1;
    bool timed_out = false;
    double seconds = 0.0;
    std::string output; // merged stdout+stderr: parsed for numbers, never copied into a report
};

// The only way this module touches the machine. Tests substitute a fake.
class Runner {
public:
    virtual ~Runner() = default;
    virtual bool exists(const std::string& path) = 0;
    // Bounded read: device files such as /dev/urandom never reach EOF, so every caller states a cap.
    virtual std::string read_file(const std::string& path, size_t max_bytes = 8u << 20) = 0;
    // Runs argv[0] (argv included) with `env` added; a timeout kills the child. Never throws.
    virtual Command run(const std::vector<std::string>& argv,
                        const std::vector<std::pair<std::string, std::string>>& env,
                        double timeout_s) = 0;
    virtual std::string make_temp_dir() = 0;
    virtual void remove(const std::string& path) = 0;
};

// The real runner (fork/exec, poll timeouts, /dev/urandom, mkdtemp).
std::unique_ptr<Runner> system_runner();

struct Options {
    std::string root = "/";
    std::string model;     // model file for the parity step; without it no GPU step is executed
    std::string exe;       // the vegajet binary used for the bench/soak/run children
    std::string hsaco_dir; // optional soak --hsaco-dir
    uint32_t gpu = 0;      // index in the inventory (and in the KFD enumeration)
    uint32_t parity_tp = 1; // cards the parity bench runs on (the first N selected); soak stays on one card
    uint32_t soak_seconds = kSoakSeconds;
    uint32_t soak_gib = 12;
};

struct Report {
    std::string json;
    std::string verdict; // qualified | unqualified | needs-rig
    bool qualified = false;
};

Report run_qualification(const Options&, Runner&);

// Anonymisation gate for a finished report: schema/shape, unknown or identifying fields, PCI BDF text,
// machine paths and raw numeric identifiers. `why` explains the first rejection.
bool validate_report(const std::string& json, std::string* why);

} // namespace vegajet::qualify
