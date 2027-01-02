# patch.py SRC: the tried repairs in a copy (chat behind a kept state beyond 16,384 words) and a test case for them in test_chat_run.cpp
import sys
S=sys.argv[1]
def rep(f,a,b):
    s=open(S+f).read(); assert s.count(a)==1,(f,a[:60],s.count(a)); open(S+f,'w').write(s.replace(a,b))
rep('/tools/iq_chat_run.hpp','if (x.parts[0].ids.size()<128 || s->pos+x.parts[0].ids.size()>TileLayout::key_rows) { err="VJ_CHAT_STATE: the first message has at least 128 words and ends at 16,384 at the latest"; return false; }','if (x.parts[0].ids.size()<128 || s->pos+x.parts[0].ids.size()+264>IndexState::limit) { err="VJ_CHAT_STATE: the first message has at least 128 words and ends 264 words before the end of the context at the latest"; return false; }')
rep('/tools/iq_chat_run.hpp','in_tiles=std::min(text.size(),room)-known;','in_tiles=known<room?std::min(text.size(),room)-known:0,in_six=text.size()>room?text.size()-std::max(room,known):0;')
rep('/tools/iq_chat_run.hpp','(text.size()>room?six_seconds(text.size()-room):0.0)+5>end) { std::fprintf(stderr,"CHAT no time for the state check','(in_six?six_seconds(in_six):0.0)+5>end) { std::fprintf(stderr,"CHAT no time for the state check')
t='/tests/test_chat_run.cpp'
s=open(S+t).read(); a='e.plan_.opt.max_context=32768;'; i=s.index(a); s=s[:i]+'e.plan_.opt.max_context=room_for;'+s[i+len(a):]; open(S+t,'w').write(s); rep(t,'static std::vector<unsigned> repeat;','static unsigned room_for=32768; static std::vector<unsigned> repeat;')
a='    states=false; first={0}; repeat.clear(); state.clear(); before.clear(); ::unsetenv("VJ_CHAT_STATE");\n'
rep(t,a,'''    for (const unsigned far:{262144u,1047552u}) { room_for=1048576; { std::ofstream f(dir+"/kept.ids",std::ios::binary); before.clear(); for (unsigned i=0;i<far;i++) before.push_back(word_of(77,i)); f.write(reinterpret_cast<const char*>(before.data()),long(before.size()*4)); put(dir+"/kept.state",std::to_string(far)+" "+std::to_string(spec::LongPlace::checksum(before,far))); }
        states=true; first={0,2}; repeat.clear(); state="2:"+dir+"/kept"; fresh(); o=talk({300,20,300,40,30},60,"tile",false,false,2000); want(o.ok && o.answers.size()==5 && count(o.log,"(six words a step")==3 && count(o.log,"from the kept state at "+std::to_string(far)+" on")==1 && count(o.log,"state of chat 2")==1 && count(o.log,"FAIL")==0,"chat behind a kept state at "+std::to_string(far),o.err+"\\n"+o.log.substr(o.log.size()>3000?o.log.size()-3000:0)); line(far==262144u?"chat behind a kept state at 262,144":"chat behind a kept state at 1,047,552",o); room_for=32768; }
'''+a)
rep('/tests/chat_stand.hpp','return n<=32768; }','return n<=1048576; }')
