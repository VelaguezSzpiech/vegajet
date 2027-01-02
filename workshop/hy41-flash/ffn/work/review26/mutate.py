import sys
f=sys.argv[1]; assert '/ffn/review26/src/' in f; t=open(f).read()
def sub(a,b):
    global t; assert t.count(a)==1,(t.count(a),a); t=t.replace(a,b)
sub('const Form f = form_of(way);', '''Form f = form_of(way); if (const char* e = std::getenv("RV_OFF"); e && way == 26u) { const std::string o = e; bool hit = true;
        if (o == "wide") f.wide = false; else if (o == "joined") f.joined = false; else if (o == "same5") f.same5 = false; else if (o == "same8") f.same8 = false; else if (o == "attend") f.attend = false; else if (o == "small") f.small = false; else if (o == "lat") f.lat = false; else if (o == "rest") f.rest = false; else hit = false;
        if (hit) std::printf("REVIEW way 26 without %s\\n", e); }''')
sub('rn, w, b, peers, more); check_experts(', '''rn, w, b, peers, more);
    if (const char* e = std::getenv("RV_DEL")) for (size_t i = 0; i < l.size(); ++i) if (l[i].what == std::string(e)) { static bool said = false; if (!said) said = true, std::printf("REVIEW deleted %s layer %u position %u\\n", e, unsigned(l[i].layer), pos); l.erase(l.begin() + long(i)); break; }
    if (const char* e = std::getenv("RV_FLAG")) for (pf::Launch& x : l) if (x.what == std::string(e)) { pf::DiagKA a{}; std::memcpy(&a, x.ka, sizeof a); a.flags[0] ^= pf::kTokenMajor; std::memcpy(x.ka, &a, sizeof a); static bool said = false; if (!said) said = true, std::printf("REVIEW flag of %s\\n", e); break; }
    check_experts(''')
sub('(e.peer_tx ? "p" : e.write ? "w" : "r") + std::to_string(e.bytes);', '(e.peer_tx ? "p" : e.write ? "w" : "r") + std::to_string(e.va) + ":" + std::to_string(e.bytes);')
open(f,'w').write(t)
