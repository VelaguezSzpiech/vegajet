// SPDX-License-Identifier: AGPL-3.0-only
// CPU-only gfx906 code-object bundle qualification (no ROCm, no <elf.h>, no GPU access):
//  * text manifest `<sha256> <bytes> <relative path>`: fail-closed parser, path sanitization, standalone
//    FIPS 180-4 SHA-256 verification against a bundle root;
//  * strict AMDGPU ELF64 reader for the NT_AMDGPU_METADATA MessagePack note (`amdhsa.target`,
//    `amdhsa.kernels`), rejecting truncated notes, trailing metadata bytes, duplicate notes/kernels and
//    .name/.symbol disagreement;
//  * gfx906 gates: private_segment_fixed_size == 0 (no scratch/spill), VGPR and LDS budgets, wavefront 64,
//    plus the ELF machine / e_flags target check.
// The parser is deliberately stricter than core/grid_planner.cpp: this is a release gate, so any ambiguity is
// a rejection rather than a skipped field.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace vegajet::bundle {

constexpr size_t kSha256Bytes = 32;
// Manifest entries above this size are rejected before hashing (code objects are well below it).
constexpr uint64_t kMaxBundleFileBytes = 64ull << 20;

using Digest = std::array<uint8_t, kSha256Bytes>;

// Incremental FIPS 180-4 SHA-256 hasher for bounded-memory streaming verification.
class Sha256 {
public:
    Sha256();
    void update(const uint8_t* data, size_t size);
    // Non-destructive digest so callers can audit a stream and keep hashing it.
    Digest peek() const;
    Digest finish();

private:
    uint32_t state_[8];
    uint64_t total_bytes_ = 0;
    uint8_t buffer_[64]{};
    size_t buffer_len_ = 0;
};

Digest sha256(const uint8_t* data, size_t size);
std::string to_hex(const Digest& digest);
bool digest_from_hex(std::string_view hex, Digest& out);

struct ManifestEntry {
    std::string path;      // sanitized, '/' separated, relative to the bundle root
    uint64_t size = 0;     // exact file size in bytes
    Digest digest{};       // raw SHA-256
    std::string digest_hex;  // lowercase, mirrors digest
};

struct Manifest {
    std::vector<ManifestEntry> entries;
};

// Parses `<sha256hex> <bytes> <relative path>` lines ('#' comments, blank lines, CRLF tolerated). Exactly
// three whitespace-free fields per entry; duplicate paths, non-hex digests, bad sizes, absolute paths and
// '.'/'..' components are errors. An empty manifest is an error.
bool parse_manifest(std::string_view text, Manifest& out, std::string* err);
bool load_manifest(const std::string& path, Manifest& out, std::string* err);

// Rejects empty, absolute, '\\'-containing, control-byte or non-ASCII paths and empty/'.'/'..' components.
bool sanitize_relative_path(std::string_view in, std::string& out, std::string* why);

struct Gfx906Budget {
    uint32_t max_vgpr = 64;          // 4 resident wave64/SIMD (hardware max is 256)
    uint32_t max_lds_bytes = 65536;  // 64 KiB workgroup segment per CU
    uint32_t max_private_bytes = 0;  // any scratch/spill is a gate failure
    uint32_t wavefront_size = 64;    // gfx906 is wave64
};

// Offline tri-state verdict: Unknown (missing metadata) is never a pass.
enum class TriState { Unknown, Pass, Fail };
const char* to_string(TriState s);

enum class ArgClass {
    Unknown,   // no .value_kind, or a value_kind this reader does not classify
    Explicit,  // user-visible kernel argument (by_value, global_buffer, ...)
    Hidden,    // compiler/runtime-injected argument (value_kind "hidden_*")
};

// One `.args` entry. Every field is optional in the metadata; has_* records presence.
struct KernelArg {
    std::string name;
    std::string value_kind;
    uint64_t offset = 0;
    uint64_t size = 0;
    bool has_name = false;
    bool has_offset = false;
    bool has_size = false;
    bool has_value_kind = false;
    ArgClass cls = ArgClass::Unknown;
};

struct KernelInfo {
    std::string name;
    uint32_t vgpr_count = 0;
    uint32_t sgpr_count = 0;
    uint32_t group_segment_fixed_size = 0;
    uint32_t private_segment_fixed_size = 0;
    uint32_t kernarg_segment_size = 0;
    uint32_t wavefront_size = 0;
    uint32_t max_flat_workgroup_size = 0;
    // false when the metadata has no .max_flat_workgroup_size (then the value above is meaningless).
    bool has_max_flat_workgroup_size = false;
    // `.args` present (possibly empty) vs missing. Missing => args is empty and all arg checks are Unknown.
    // Parsed args are already validated: no duplicate fields, no overflow, nothing past kernarg_segment_size,
    // no overlap between args that carry both .offset and .size.
    bool has_args = false;
    std::vector<KernelArg> args;
    bool within_budget = false;
    std::vector<std::string> problems;
};

// Explicit argument ABI the VM engine expects (core/vm_engine.cpp:2467): offsets 0/8/12/16, widths 8/4/4/8.
// Hidden args may sit after them, so kernarg_segment_size may exceed kVmExplicitArgBytes.
struct ArgSlot {
    uint64_t offset;
    uint64_t size;
    const char* value_kind;
};
// Declared order matters: explicit args are compared positionally (never sorted), so equal-width swaps fail.
constexpr std::array<ArgSlot, 4> kVmExplicitArgs = {{{0, 8, "global_buffer"},
                                                     {8, 4, "by_value"},
                                                     {12, 4, "by_value"},
                                                     {16, 8, "global_buffer"}}};
constexpr uint64_t kVmExplicitArgBytes = 24;

// Fail: definite mismatch (short kernarg segment, explicit arg whose recognized value_kind/offset/size differs
// from its declared-order slot, extra explicit arg, or fewer than 4 explicit args when every arg is classified).
// Pass: exactly the four explicit args in declared order matching slot offset/size/value_kind, every arg
// classified, and every arg (hidden included) carrying offset and size. Unknown: .args missing, or any arg
// lacks value_kind/offset/size so it cannot be ruled out (incomplete hidden offset/size included) and nothing
// else fails. Fail also covers any arg with a power-of-two size at an offset that is not a multiple of
// min(size, 8). `why` (optional) receives a human-readable reason for Fail/Unknown.
TriState compare_vm_explicit_args(const KernelInfo& kernel, std::string* why = nullptr);

// Offline launch request. Grid is in workgroups (blocks), block in work-items per workgroup.
struct LaunchRequest {
    uint64_t grid[3] = {1, 1, 1};
    uint64_t block[3] = {1, 1, 1};
    bool has_dynamic_lds = true;  // false => dynamic LDS not known => LDS check Unknown
    uint64_t dynamic_lds_bytes = 0;
};

struct LaunchLimits {
    uint32_t max_workgroup_threads = 1024;           // hardware cap on block.x*block.y*block.z
    uint32_t max_block_dim[3] = {1024, 1024, 1024};  // per-dimension block cap
    uint64_t max_grid_work_items = UINT32_MAX;       // HSA dispatch: grid size in work-items fits 32 bits, per dim
    uint32_t max_lds_bytes = 65536;                  // static + dynamic LDS per workgroup
};

struct LaunchCheck {
    TriState state = TriState::Unknown;     // Fail if any failure, else Unknown if any unknowns, else Pass
    std::vector<std::string> failures;
    std::vector<std::string> unknowns;
    uint64_t total_lds_bytes = 0;           // valid only when lds_known
    bool lds_known = false;
    uint64_t workgroup_threads = 0;         // valid only when no overflow (0 on overflow)
    // Grid in workgroups; set only by check_packet_launch when the unit conversion was exact.
    bool workgroups_known = false;
    uint64_t workgroups[3] = {0, 0, 0};
};

// Zero dimensions, overflowing products/sums, block/grid caps, kernel .max_flat_workgroup_size (Unknown if the
// metadata lacks it) and static+dynamic LDS vs limits.max_lds_bytes are all checked without wrapping.
// Wave-per-workgroup occupancy is bounded implicitly by max_workgroup_threads / kernel wavefront_size; no
// runtime occupancy code is consulted or changed.
LaunchCheck check_launch_limits(const KernelInfo& kernel, const LaunchRequest& req,
                                const LaunchLimits& limits = {});

// ---- Packet-level validation (offline; caller-described, nothing is guessed) ------------------------------
// A caller describes the kernarg packet it actually supplies: its extent in bytes, the explicit argument layout
// it writes (direct VM = vm_explicit_layout(); any other kernel = its own layout) and, per hidden value_kind,
// whether the kernel is KNOWN to read it. Metadata cannot say which hidden args a kernel reads, so anything the
// caller does not state is Unknown, never Pass.
struct ExplicitSlot {
    uint64_t offset = 0;
    uint64_t size = 0;
    std::string value_kind;
};
using ExplicitLayout = std::vector<ExplicitSlot>;
// The direct VM engine layout (kVmExplicitArgs) as a generic layout.
ExplicitLayout vm_explicit_layout();

enum class HiddenUse { Unknown, Unused, Used };
struct HiddenSemantics {
    std::string value_kind;  // e.g. "hidden_block_count_z"
    HiddenUse use = HiddenUse::Unknown;
};

struct KernargPacket {
    bool has_extent = false;     // false => supplied bytes not known => cannot rule out truncation (Unknown)
    uint64_t extent_bytes = 0;   // bytes the launcher really provides (vm_engine kKernargBytes = 32)
    std::vector<HiddenSemantics> hidden;       // per-kind knowledge; first matching entry wins
    HiddenUse hidden_default = HiddenUse::Unknown;  // for kinds not listed
};
// Direct VM packet: extent kVmKernargPacketBytes (32), no hidden knowledge.
constexpr uint64_t kVmKernargPacketBytes = 32;
KernargPacket vm_kernarg_packet();

struct PacketCheck {
    TriState state = TriState::Unknown;  // Fail if any failure, else Unknown if any unknowns, else Pass
    std::vector<std::string> failures;
    std::vector<std::string> unknowns;
};

// Fail: layout slot with zero size / overflow / overlap / misalignment; zero extent; kernel arg with zero
// size, overflow, overlap, misalignment or past kernarg_segment_size; explicit arg not equal to the layout slot
// at its declared position (or a surplus/missing explicit arg when every arg is classified); layout slot or
// explicit arg beyond the extent (truncation); hidden arg beyond/straddling the extent that the caller marked
// Used. Unknown: .args missing, extent unknown, arg lacking value_kind/offset/size, hidden arg beyond/straddling
// the extent whose use is not stated. Pass requires none of the above. Never throws, never wraps.
PacketCheck validate_kernarg_packet(const KernelInfo& kernel, const ExplicitLayout& layout,
                                    const KernargPacket& packet);

enum class GridUnits { Unknown, Workgroups, WorkItems };
struct PacketLaunch {
    GridUnits units = GridUnits::Unknown;  // what `grid` counts: workgroups, or work-items (HSA dispatch packet)
    uint64_t grid[3] = {1, 1, 1};
    uint64_t block[3] = {1, 1, 1};         // work-items per workgroup
    bool has_dynamic_lds = true;
    uint64_t dynamic_lds_bytes = 0;
    bool has_expected_workgroups = false;  // optional cross-check of the converted grid
    uint64_t expected_workgroups[3] = {1, 1, 1};
};
// Converts grid to workgroups (WorkItems must be an exact multiple of block; Unknown units => Unknown, block
// and LDS limits are still checked) and then applies check_launch_limits. Fills LaunchCheck::workgroups.
LaunchCheck check_packet_launch(const KernelInfo& kernel, const PacketLaunch& launch,
                                const LaunchLimits& limits = {});

struct CodeObjectReport {
    bool ok = false;
    std::string error;                 // structural failure: fail closed, kernels may be partial
    std::string target;                // amdhsa.target
    std::vector<KernelInfo> kernels;
    std::vector<std::string> problems;  // budget/metadata conflicts
};

CodeObjectReport inspect_code_object(const uint8_t* data, size_t size, const Gfx906Budget& budget = {});
CodeObjectReport inspect_code_object_file(const std::string& path, const Gfx906Budget& budget = {});

struct FileReport {
    std::string path;
    bool present = false;
    uint64_t size = 0;
    std::string digest_hex;  // digest actually computed from the file
    bool size_ok = false;
    bool digest_ok = false;
    CodeObjectReport code;
    bool ok = false;
    std::vector<std::string> problems;
};

struct BundleReport {
    bool ok = false;
    std::vector<FileReport> files;
    std::vector<std::string> problems;
};

// Verifies every manifest entry below `root` (empty root means paths are relative to the CWD): exact size,
// SHA-256, then the gfx906 code-object gates. Returns out.ok; `err` is set only for a top-level failure.
bool verify_bundle(const Manifest& manifest, const std::string& root, const Gfx906Budget& budget,
                   BundleReport& out, std::string* err);
bool verify_bundle(const Manifest& manifest, const std::string& root, BundleReport& out, std::string* err);

} // namespace vegajet::bundle
