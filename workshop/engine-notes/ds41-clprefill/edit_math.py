def edit(p,L):
    s=open(p).read()
    for a,b in L:
        assert s.count(a)==1,(p,s.count(a),a[:80]); s=s.replace(a,b)
    open(p,'w').write(s)
edit('core/ds41_iq1m_tile.hpp',[
('#include "core/ds41_iq1m_pool.hpp"\n','#include "core/ds41_iq1m_pool.hpp"\n#include "core/ds41_iq1m_prompt_math.hpp"\n'),
('    unsigned pack=0; // room for packed 8-bit inputs, set before set():','    unsigned pack=prompt_math::room; // room for packed 8-bit inputs, set before set() (default: what the precise 8-bit version needs, 0 = none):'),
('    unsigned nudge=0; // noise floor','    // Math of the prompt: precise 8-bit up to 4,096 tokens of the whole context, else normal (core/ds41_iq1m_prompt_math.hpp). total: the context after this\n    // prompt, i.e. pos of its first tile + its length; the same for all its tiles. Comparisons against normal math say Choice::plain, they do not rely on the default.\n    prompt_math::Choice math=prompt_math::Choice::automatic; unsigned total=0;\n    unsigned nudge=0; // noise floor'),
('return fail("prompt or last tile too short for the shortcut");\n','return fail("prompt or last tile too short for the shortcut");\n        if (math!=prompt_math::Choice::given) { prompt_math::Masks m; std::string x; if (!prompt_math::choose(math,pos+n,total,m,x)) return fail(x);\n            if (m.dot8 && (at.pack&prompt_math::room)!=prompt_math::room) return fail("no room for 8-bit inputs: TileLayout::pack, or choose normal math"); c.dot8=m.dot8; c.dot16=m.dot16; }\n'),
])
edit('tools/iq_tile_prefill.cpp',[
('struct CedArm { unsigned set,rows; bool first; unsigned dot8; };','struct CedArm { unsigned set,rows; bool first; unsigned dot8; bool rule=false; /* the default of the engine decides */ unsigned products(unsigned n) const { const char* v=std::getenv("VJ_IQ_PROMPT8"); return rule?(n<=4096 && !(v && *v==\'0\')?0x1feu:0u):dot8; } };'),
('if (first) q.pop_back(); unsigned dot8=0; char* e1=nullptr; if (','if (first) q.pop_back(); unsigned dot8=0; char* e1=nullptr; const bool rule=q.size()>5 && q.compare(q.size()-5,5,":auto")==0; if (rule) q.resize(q.size()-5); else if ('),
('ced.push_back({set,rows,first,dot8}); }','ced.push_back({set,rows,first,dot8,rule}); }'),
('ced.size()>16 || ced[0].dot8 ||','ced.size()>16 || ced[0].dot8 || ced[0].rule ||'),
('for (const auto& q:ced) pack8|=','for (const auto& q:ced) pack8|=(q.rule?prompt_math::room:0u)|'),
('step.card.at.pack=pack8;','step.card.at.pack=pack8; step.math=prompt_math::Choice::plain; /* every comparison names its math, only an arm with ":auto" takes the default */'),
('for (const auto& q:ced) if (q.dot8) { want++; have+=positions_done(std::getenv("VJ_IQ_POSITIONS"),text.name,q.rows==whole?0:q.rows,q.dot8,n,forced); }','for (const auto& q:ced) if (q.products(n)) { want++; have+=positions_done(std::getenv("VJ_IQ_POSITIONS"),text.name,q.rows==whole?0:q.rows,q.products(n),n,forced); }'),
('step.card.dot8=0; step.replay=0; step.mo','step.math=prompt_math::Choice::plain; step.replay=0; step.mo'),
('const unsigned dot8=ced[arm].dot8; step.card.dot8=dot8&255u;','const unsigned dot8=ced[arm].products(n); step.math=ced[arm].rule?prompt_math::Choice::automatic:dot8&0xffffu?prompt_math::Choice::given:prompt_math::Choice::plain; step.total=n; step.card.dot8=dot8&255u;'),
('step.card.dot8=step.card.dot16=step.nudge=0; if (!ok) break;','step.card.dot8=step.card.dot16=step.nudge=0; step.math=prompt_math::Choice::plain; if (!ok) break;'),
('// DOT8 bits 8-13:','// DOT8 = auto: the default of the engine, precise 8-bit up to 4,096 tokens and normal math above (VJ_IQ_PROMPT8=0: always normal).\n// DOT8 bits 8-13:'),
])
edit('tests/test_iq_tile_bounds.cpp',[
('PrefillEngine::TileStep t; std::string err; t.card.at.pack=room;','PrefillEngine::TileStep t; std::string err; t.card.at.pack=room; t.math=prompt_math::Choice::given; /* the modes below set the masks */'),
('        for (const auto& [k,z]:b.dev_.room) if (k.first==1199','''        // The default: precise 8-bit while the whole context has at most 4,096 tokens, counted over all tiles and all turns of a chat.
        if (cap==1280 && !tight && !only_dump) for (const bool pipe:{false,true}) {
            std::vector<int32_t> many(6000,3); const auto fresh=[&]{ e.seq_pos_=0; b.kv_cursor_=0; for (auto& plane:b.index_.plane) plane.written=0; for (unsigned l:{2u,8u,14u,20u}) { auto& h=e.layer_h_[l]; h.cmp_slots_written=0; h.cmp_kv.clear(); h.cmp_ikey.clear(); } };
            const PrefillEngine::TileStep untouched; if (untouched.math!=prompt_math::Choice::automatic || TileLayout().pack!=prompt_math::room) { std::printf("FAIL default of the prompt math\\n"); return 1; }
            t.pipe=pipe; const unsigned width=pipe?1280u:512u; unsigned eight=0,normal=0;
            const auto turn=[&](unsigned from,unsigned to,bool want,const char* what){ t.total=to; for (unsigned p=from;p<to;) { const unsigned m=std::min(width,to-p); t.card.dot8_launches=0; const uint64_t before=b.dev_.count;
                    if (!t.step(e,b,s.image,many.data()+p,p,m,false,emit,err) || !b.dev_.good || e.tier_.live || b.dev_.count==before) { std::printf("FAIL prompt math %s at %u: %s\\n",what,p,err.c_str()); return false; }
                    const bool is=t.card.dot8_launches!=0,masks=want?t.card.dot8==0xfeu && t.card.dot16==1u:!t.card.dot8 && !t.card.dot16; (is?eight:normal)++; runs++; if (is!=want || !masks) { std::printf("FAIL prompt math %s: tile at %u of %u reads with %s math\\n",what,p,to,is?"8-bit":"normal"); return false; } p+=m; } return true; };
            t.math=prompt_math::Choice::automatic;
            fresh(); if (!turn(0,1200,true,"1,200")) return 1; fresh(); if (!turn(0,4096,true,"4,096")) return 1; fresh(); if (!turn(0,4097,false,"4,097")) return 1;
            fresh(); if (!turn(0,3000,true,"chat, first turn") || !turn(3000,4096,true,"chat, up to 4,096") || !turn(4096,4097,false,"chat, one more") || !turn(4097,4300,false,"chat, short turn behind the limit")) return 1;
            fresh(); if (!turn(0,3000,true,"chat, first turn") || !turn(3000,4500,false,"chat, turn across the limit")) return 1;
            fresh(); uint64_t sent=b.dev_.count; const auto refused=[&](const char* what){ if (t.step(e,b,s.image,many.data(),0,1200,false,emit,err) || b.dev_.count!=sent) { std::printf("FAIL prompt math accepts %s\\n",what); return false; } return true; };
            t.total=0; if (!refused("a missing total")) return 1; t.total=1199; if (!refused("a total below the tile")) return 1;
            setenv("VJ_IQ_PROMPT8","2",1); t.total=1200; if (!refused("a wrong switch")) return 1; setenv("VJ_IQ_PROMPT8","0",1); if (!turn(0,1200,false,"switched off by VJ_IQ_PROMPT8=0")) return 1; unsetenv("VJ_IQ_PROMPT8");
            t.math=prompt_math::Choice::plain; fresh(); if (!turn(0,1200,false,"normal math by name")) return 1;
            t.math=prompt_math::Choice::automatic; const unsigned kept=t.card.at.pack; t.card.at.pack=0; t.total=1200; fresh(); sent=b.dev_.count; const bool right=refused("a layout without room"); t.card.at.pack=kept; if (!right) return 1;
            t.math=prompt_math::Choice::given; t.card.dot8=t.card.dot16=0; t.pipe=false; fresh(); std::printf("PASS prompt math, %s: 4,096 tokens 8-bit, 4,097 normal, chats counted whole, %u tiles 8-bit and %u normal, 4 refusals\\n",pipe?"one-pass tiles of 1,280":"tiles of 512",eight,normal);
        }
        for (const auto& [k,z]:b.dev_.room) if (k.first==1199'''),
])
