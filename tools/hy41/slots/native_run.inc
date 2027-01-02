// SPDX-License-Identifier: AGPL-3.0-only
// Included only by the optional patch to the pinned merged host. The baseline
// Prompt owns slot zero. A completed prompt is copied to its private home
// before that state is reused. Decode advances every slot in every pass.
if (raw_batch) {
    auto& batch = *raw_batch;
    try {
        const auto pause_slots = [&] {
            hy41_heat::check();
            if (const int q = Serve::ease_us()) std::this_thread::sleep_for(std::chrono::microseconds(q));
            cool(false);
            if (vj_quiesce_requested()) die("quiesce before independent batch");
        };
        std::vector<diagnostic::Trace> trace;
        for (const auto& item : cases) {
            auto& t = trace.emplace_back(item.name.c_str(), item.tokens, true);
            t.begin(item.tokens, context, item.gen, cache_form == far::kFar5 ? 5 : 8,
                    false, 0, "miss", "off");
        }
        const auto trace_state = [&](const char* phase, uint32_t m, const uint64_t* reader_sel) {
            if (!trace[m].details) return;
            const auto p = batch.result(m).first - 1;
            for (uint32_t c = 0; c < kCards; ++c) {
                const auto& q = row_set[c][reader_sel ? 0u : m];
                const auto sel = reader_sel ? reader_sel[c] : q.far.sel;
                if (vj_quiesce_requested() ||
                    !trace[m].tile(phase, p, c, q.b, q.far.packed, q.far.format, download) ||
                    !trace[m].selection(phase, p, c, sel, download))
                    die("invalid private cache state");
            }
        };
        const auto start = Clock::now();
        if (batch.prefill()) {
            prompt.settle = [&](bool first) {
                pause_slots();
                const auto t0 = Clock::now();
                while (!vj_quiesce_requested() && Clock::now() - t0 < std::chrono::seconds(10) &&
                       Serve::warm(first)) std::this_thread::sleep_for(std::chrono::milliseconds(40));
                if (const int q = Serve::switch_ms()) std::this_thread::sleep_for(std::chrono::milliseconds(q));
                pause_slots();
            };
            prompt.breathe = [&](uint32_t parts) {
                hy41_heat::check();
                static double owed = 0;
                owed += (prompt_rows / 64u) * Serve::brake_ms() / std::max(1u, parts - 1u);
                if (owed >= 1) {
                    std::this_thread::sleep_for(std::chrono::microseconds(int64_t(owed * 1e3)));
                    owed = 0;
                }
                cool(false);
            };
            for (uint32_t m = batch.width(); m-- > 0;) {
                if (m + 1 < batch.width() && prompt_rest) {
                    for (uint32_t t = 0; t < prompt_rest; t += 100) {
                        if (vj_quiesce_requested()) die("independent prompt pause");
                        std::this_thread::sleep_for(std::chrono::milliseconds(100));
                    }
                }
                pause_slots();
                Prompt::Times t;
                const auto best = prompt.read(cases[m].tokens, t, 0,
                    [&](uint32_t, double) { pause_slots(); return !vj_quiesce_requested(); });
                if (best >= kVocab || !weight_order.may(Order::decode)) die("private prompt or order failure");
                if (!trace[m].row(false, batch.result(m).first, best, t.rank_v, t.rank_id))
                    die("invalid private prompt rank outputs");
                trace_state("reader", m, t.trace_sel);
                std::printf("PRIVATE_PREFILL row=%u tokens=%zu prompt_us=%.0f copied=%u\n",
                            m, cases[m].tokens.size(), t.prompt_us, unsigned(m != 0));
                if (!m) continue;
                for (uint32_t c = 0; c < kCards; ++c) {
                    pause_slots();
                    auto& src = row_set[c][0];
                    auto& dst = row_set[c][m];
                    uint32_t queued = 0;
                    batch.snapshot(m, c, src.b, src.far, dst.b, dst.far, [&](CopyKA op) {
                        const auto gx = uint32_t((op.words + 255u) / 256u);
                        guard.dispatch(c, "vj_hy41_copy", gx, 1, 256, &op, sizeof op);
                        launch(c, "vj_hy41_copy", gx, 1, 256, &op, sizeof op);
                        if (++queued == 32) { finish(c); queued = 0; pause_slots(); }
                    });
                    if (queued) finish(c);
                }
            }
            prompt.breathe = {};
            prompt.settle = {};
        }
        // Every measured interval includes completion on all TP ranks. The
        // first target result refreshes the final prompt row after a prefill.
        std::vector<std::pair<double, double>> timeline;
        timeline.reserve(batch.outputs());
        while (!batch.done()) {
            const auto epoch = batch.epoch();
            const auto t0 = Clock::now();
            pause_slots();
            const auto row_ids = batch.inputs();
            pass(batch.pos(0), row_ids, epoch >= batch.prompt_steps(), res);
            batch.commit(epoch, std::span<const Row>(res, batch.width()));
            if (epoch >= batch.prompt_steps()) {
                timeline.emplace_back(us(start, t0), us(start, Clock::now()));
                for (uint32_t m = 0; m < batch.width(); ++m) {
                    const auto& r = res[m];
                    const auto at = batch.result(m).first + epoch - batch.prompt_steps();
                    if (!trace[m].row(true, at, r.best, r.v, r.id)) die("invalid private trace");
                    if (epoch == batch.prompt_steps()) trace_state("verify", m, nullptr);
                }
            }
        }
        if (timeline.size() != batch.outputs()) die("incomplete private results");
        std::printf("PRIVATE_BATCH slots=%u context=%u format=%u target_only=1 prefill_serial=%u "
                    "common_steps=%zu first_us=%.3f last_us=%.3f\n",
                    batch.width(), context, cache_form, unsigned(batch.prefill()), timeline.size(),
                    timeline.front().second, timeline.back().second);
        for (size_t i = 0; i < timeline.size(); ++i)
            std::printf("PRIVATE_STEP i=%zu slots=%u start_us=%.3f end_us=%.3f\n",
                        i, batch.width(), timeline[i].first, timeline[i].second);
        for (uint32_t m = 0; m < batch.width(); ++m) {
            const auto& row = batch.result(m);
            if (row.ids.size() != row.first + batch.outputs() ||
                row.logits.size() != kCards * batch.outputs()) die("invalid private output length");
            if (!trace[m].end(batch.outputs(), "length", 0, 0)) die("truncated private trace");
            const auto& name = cases[m].name;
            if (const char* d = std::getenv("HY41_BEST")) {
                FILE* f = std::fopen((std::string(d) + "/" + name + ".best").c_str(), "wbx");
                if (!f) die("need a fresh HY41_BEST output directory");
                const auto wrote = std::fwrite(row.logits.data(), 8, row.logits.size(), f);
                if (std::fclose(f) || wrote != row.logits.size()) die("private result write failed");
            }
            std::printf("PRIVATE_RESULT case=%s slot=%u prompt=%u count=%u ids=", name.c_str(), m,
                        row.first, batch.outputs());
            for (size_t i = row.first; i < row.ids.size(); ++i)
                std::printf("%s%u", i == row.first ? "" : ",", row.ids[i]);
            std::printf("\n");
        }
        if (std::fflush(stdout) || std::ferror(stdout)) die("private log write failed");
        case_at = cases.size() - 1;
    } catch (const std::exception& e) { die(std::string("private target batch: ") + e.what()); }
    continue;
}
