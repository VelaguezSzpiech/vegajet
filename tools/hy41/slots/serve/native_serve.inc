// SPDX-License-Identifier: AGPL-3.0-only
// This branch runs inside the existing unified engine's arm loop. The
// native reader, target pass, packet dispatch, all-rank fences and shutdown
// are the same ones used by the sealed independent batch.
if (slot_owner) {
    try {
        auto& owner=*slot_owner;
        slots::StreamCache<RowSet> cache(*raw_batch,stripe_store.get(),row_set,raw_width);
        slots::StreamService server(owner,*slot_wire);
        const auto pause_slots=[&] {
            hy41_heat::check();
            if (const int q=Serve::ease_us()) std::this_thread::sleep_for(std::chrono::microseconds(q));
            cool(false);
            if (vj_quiesce_requested()) die("quiesce before independent service transaction");
            server.pump();
        };
        prompt.settle=[&](bool first) {
            pause_slots();
            const auto t0=Clock::now();
            while (!vj_quiesce_requested() && Clock::now()-t0<std::chrono::seconds(10) &&
                   Serve::warm(first)) {
                std::this_thread::sleep_for(std::chrono::milliseconds(40));
                server.pump();
            }
            if (const int q=Serve::switch_ms()) std::this_thread::sleep_for(std::chrono::milliseconds(q));
            pause_slots();
        };
        prompt.breathe=[&](uint32_t parts) {
            hy41_heat::check();
            static double owed=0;
            owed+=(prompt_rows/64u)*Serve::brake_ms()/std::max(1u,parts-1u);
            if (owed>=1) {
                std::this_thread::sleep_for(std::chrono::microseconds(int64_t(owed*1e3)));
                owed=0;
            }
            cool(false);
            server.pump();
        };
        uint32_t queued=0;
        const auto flush_ops=[&](uint32_t c) {
            if (queued) { finish(c); queued=0; }
            pause_slots();
        };
        const auto emit=[&](uint32_t c,CopyKA op,bool packed) {
            const uint32_t gx=uint32_t((op.words+255u)/256u);
            if (packed) {
                if (op.src) guard.packed_copy(c,gx,op);
                else guard.packed_zero(c,gx,op);
            } else guard.dispatch(c,"vj_hy41_copy",gx,1,256,&op,sizeof op);
            launch(c,"vj_hy41_copy",gx,1,256,&op,sizeof op);
            if (++queued==32) flush_ops(c);
        };
        const auto trace_state=[&](diagnostic::Trace& z,uint32_t row,const uint64_t* reader_sel) {
            const auto p=z.prompt-1u;
            const auto phase=reader_sel ? "reader" : "verify";
            for (uint32_t c=0;c<kCards;++c) {
                const auto& q=row_set[c][row];
                const auto sel=reader_sel ? reader_sel[c] : q.far.sel;
                if (vj_quiesce_requested() ||
                    !z.tile(phase,p,c,q.b,q.far.packed,q.far.format,download) ||
                    !z.selection(phase,p,c,sel,download)) die("private cache trace failure");
            }
        };
        bool read_once=false;
        server.ready();
        for (;;) {
            pause_slots();
            const auto action=owner.next();
            server.events();
            using slots::Task;
            if (action.task==Task::idle) {
                if (!server.open()) break;
                server.pump(40);
                continue;
            }
            if (action.task==Task::transfer) {
                cache.prepare(owner,action,action.target,emit,flush_ops);
                cache.copy(owner,action,emit,flush_ops);
                owner.moved(action);
                server.events(action);
                continue;
            }
            if (action.task==Task::prefill) {
                server.load(action);
                const auto t=action.rows[0];
                const auto& q=owner.request(t.slot);
                if (read_once) for (uint32_t at=0;at<prompt_rest;at+=100) {
                    if (vj_quiesce_requested()) die("quiesce during private prompt pause");
                    std::this_thread::sleep_for(std::chrono::milliseconds(100));
                    server.pump();
                }
                if (!q.cancelled) cache.prepare(owner,action,0,emit,flush_ops);
                if (!q.cancelled) {
                    server.begin(t);
                    read_once=true;
                    Prompt::Times times;
                    const auto best=prompt.read(q.tokens,times,0,[&](uint32_t done,double) {
                        server.progress(t,done);
                        pause_slots();
                        return !q.cancelled;
                    });
                    if (!weight_order.may(Order::decode)) die("private reader weights not in decode order");
                    if (best==UINT32_MAX && q.cancelled) {
                        // Prompt::read stopped after a fully fenced reader tile.
                    } else {
                        if (best>=kVocab) die("private reader failed");
                        auto& z=server.read_rank(t,best,times.rank_v,times.rank_id);
                        trace_state(z,0,times.trace_sel);
                        server.pump();
                        if (!q.cancelled && t.slot) {
                            cache.prepare(owner,action,t.slot,emit,flush_ops);
                            if (!q.cancelled) cache.copy(owner,action,emit,flush_ops);
                        }
                    }
                }
                server.pump();
                owner.loaded(action);
                server.events(action);
                continue;
            }
            const auto begin_ns=slots::stream_now();
            if (cache.bind(owner,action)) {
                for (auto& card:lists_k) for (auto& region:card) for (auto& list:region) list.ready=false;
                std::memset(k_seen,0,sizeof k_seen);
                for (auto& plan:early) plan.ok=false;
            }
            const auto inputs=owner.inputs();
            pass(owner.pos(0),inputs,true,res);
            const auto end_ns=slots::stream_now();
            server.step(action,begin_ns,end_ns);
            // STOP may have arrived in the pass. Consume it before committing
            // any token. Validate all rank results even on a cancelled row.
            server.pump();
            owner.commit(action,std::span<const Row>(res,action.count));
            server.events(action,res,end_ns,[&](diagnostic::Trace& z,uint32_t row){ trace_state(z,row,nullptr); });
            cache.restore();
        }
        prompt.breathe={};
        prompt.settle={};
        server.finish();
    } catch (const std::exception& e) { die(std::string("private target service: ")+e.what()); }
    continue;
}
