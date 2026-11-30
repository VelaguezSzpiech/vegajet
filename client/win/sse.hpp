// SPDX-License-Identifier: AGPL-3.0-only
// Line splitting for a streamed text/event-stream body. Header-only so the chat command can inline the
// per-chunk callback without another translation unit.
#pragma once

#include <cstddef>
#include <string>
#include <string_view>

namespace vegajet::remote {

class LineReader {
public:
    // Feeds one body piece and calls on_line(std::string_view) for every complete line (CR stripped,
    // blank lines included). The view is valid for the duration of the call only.
    template <class Fn>
    void feed(std::string_view piece, Fn&& on_line) {
        pending_.append(piece.data(), piece.size());
        std::size_t start = 0;
        for (;;) {
            const std::size_t nl = pending_.find('\n', start);
            if (nl == std::string::npos) break;
            std::string_view line(pending_.data() + start, nl - start);
            if (!line.empty() && line.back() == '\r') line.remove_suffix(1);
            on_line(line);
            start = nl + 1;
        }
        pending_.erase(0, start);
    }

    // A final unterminated line (a server that closes without a trailing newline).
    template <class Fn>
    void flush(Fn&& on_line) {
        if (pending_.empty()) return;
        std::string_view line = pending_;
        pending_.clear();
        if (!line.empty() && line.back() == '\r') line.remove_suffix(1);
        on_line(line);
    }

private:
    std::string pending_;
};

}  // namespace vegajet::remote
