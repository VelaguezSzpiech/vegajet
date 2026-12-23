// SPDX-License-Identifier: AGPL-3.0-only
// `--dump-hidden FILE.npz` contract for per-layer parity (the harness embeds-checks the marker string in the binary):
//   keys   h_layer_<L>            prefill step, real layer id L          (float32, any shape, element count compared)
//          h_layer_<L>_decode<k>  decode step k = 0, 1, ...
//          tokens                 int32 [n] the tokens the run consumed / produced
// The file is an uncompressed .npz (stored zip members, .npy v1.0), readable by numpy.load without extra packages.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace vegajet::dumphidden {

// The marker a binary must carry for the parity harness to trust --dump-hidden (see the harness' binary_supports()).
extern const char kMarker[];

std::string key_for(int layer, int decode_step /* -1 = prefill */);

class NpzWriter {
public:
    void add_f32(const std::string& key, const std::vector<uint64_t>& shape, const float* data);
    void add_i32(const std::string& key, const std::vector<uint64_t>& shape, const int32_t* data);
    bool write(const std::string& path, std::string* err) const;
    size_t members() const { return names_.size(); }

private:
    void add(const std::string& key, const char* descr, const std::vector<uint64_t>& shape, const void* data, size_t bytes);
    std::vector<std::string> names_;
    std::vector<std::vector<uint8_t>> blobs_;
};

// Receives hidden states as the engine produces them; flushes one npz. The engine side calls hidden()/tokens().
class Sink {
public:
    explicit Sink(std::string path) : path_(std::move(path)) {}
    void hidden(int layer, int decode_step, const std::vector<uint64_t>& shape, const float* data);
    void tokens(const std::vector<int32_t>& t);
    bool flush(std::string* err) const { return w_.write(path_, err); }
    size_t members() const { return w_.members(); }
    const std::string& path() const { return path_; }

private:
    std::string path_;
    NpzWriter w_;
};

}  // namespace vegajet::dumphidden
