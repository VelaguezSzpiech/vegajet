// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include <string>
#include <utility>
#include "core/loop_guard.hpp"
#include "core/presence_window.hpp"

namespace vegajet::sampling {

// Scalar pack generation is greedy. Never retry a forward pass, mutate KV,
// or retract streamed bytes. On a loop, ban the offending id for one draw
// from the *same* logit row. Stop if that alternative also loops.
class GuardedGreedy {
public:
    GuardedGreedy(float penalty, uint32_t width, bool guard, const std::vector<int32_t>& prompt)
        : penalty_(penalty), guard_(guard), history_(penalty ? width : 0) {
        if (penalty) for (size_t i = prompt.size() > width ? prompt.size() - width : 0; i < prompt.size(); ++i)
            history_.accept(prompt[i]);
    }
    enum class Action { Emit, Stop, Error };
    template<class Read, class Decode, class Stop>
    Action choose(int32_t& id, std::string& piece, Read read, const Decode& decode, Stop stop) {
        bool loaded = false;
        return choose_with(id, piece, [&](const PresenceWindow& history, int32_t banned) {
            if (banned < 0 && !history.needs_row(id, penalty_)) return true;
            if (!loaded && !read(row_)) return false;
            loaded = true;
            id = history.greedy(row_.data(), row_.size(), penalty_, banned);
            return true;
        }, decode, stop);
    }
    // Select updates id from the same frozen row, first unbanned, then at most
    // once with the rejected ID excluded. Only an emitted choice enters history.
    template<class Select, class Decode, class Stop>
    Action choose_with(int32_t& id, std::string& piece, Select select, const Decode& decode, Stop stop) {
        if (!select(std::as_const(history_), -1)) return Action::Error;
        if (id < 0 || stop(id)) return Action::Stop;
        piece = decode(id);
        if (guard_ && loop_.try_append(piece)) {
            if (!select(std::as_const(history_), id)) return Action::Error;
            if (id < 0 || stop(id)) return Action::Stop;
            piece = decode(id);
            if (loop_.try_append(piece)) return Action::Stop;
        }
        if (penalty_) history_.accept(id);
        return Action::Emit;
    }
private:
    float penalty_;
    bool guard_;
    PresenceWindow history_;
    LoopGuard loop_;
    std::vector<float> row_;
};

} // namespace vegajet::sampling
