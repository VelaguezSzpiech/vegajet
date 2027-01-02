                    uint32_t resumed=0, best=UINT32_MAX;
                    for (;;) {
                        // The original full prompt remains immutable. In particular
                        // never execute the final-layer head for a partial prefix.
                        uint32_t cut=0;
                        best=prompt.read(q.tokens,times,resumed,[&](uint32_t done,double) {
                            server.progress(t,done);
                            pause_slots();
                            if (owner.suspend_here(action,done)) cut=done;
                            server.events();
                            return !q.cancelled && !cut;
                        });
                        if (!weight_order.may(Order::decode)) die("private reader weights not in decode order");
                        if (q.cancelled) break;
                        if (!cut) {
                            if (best>=kVocab) die("private final reader result missing");
                            break;
                        }
                        if (best!=UINT32_MAX || cut<=resumed || cut>=q.first ||
                            cut%slots::SlotOwner::mixed_rows)
                            die("invalid partial reader completion");
                        for (uint32_t k=0;k<slots::SlotOwner::mixed_passes;++k) {
                            pause_slots();
                            const bool ready=owner.has_decoder(action);
                            server.events();
                            if (!ready) break;
                            const auto step=owner.between(action,cut);
                            decode(step);
                        }
                        if (q.cancelled) break;
                        pause_slots();
                        if (q.cancelled) break;
                        resumed=cut;
                    }
