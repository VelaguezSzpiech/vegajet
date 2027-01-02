import sys
R=sys.argv[1]
def sub(f,a,b):
    s=open(f'{R}/{f}').read(); assert s.count(a)==1,(f,s.count(a),a[:60]); open(f'{R}/{f}','w').write(s.replace(a,b))
S='tools/iq_spec_decode.hpp'; X='tools/iq_prefill_decode.cpp'
sub(S,'// Card memory really taken, as the driver counts it,','''// What --spec with the draft model (VJ_SPEC_DRAFT=dspark or both) runs with when nothing is named: as many expert slots as fit (auto), of two sizes, and the p8 layout of the dense matrices.
// Each of the three is set only if its variable is unset or empty, so a named value always wins; two sizes only with auto, because a number of slots was meant for one size.
// VJ_SPEC_STACK=off: none of them, that is 36 slots of one size and the normal matrices, with the same decode switches. Set in the environment before anything reads it.
inline constexpr const char* kStackSplit="64:2498560";
struct StackDefault { bool slots=false,split=false,p8=false; std::string off; }; // true = set here, not named by the caller; off: why nothing was set
inline StackDefault& stack() { static StackDefault s; return s; }
inline bool stack_default(std::string& err) {
    auto& s=stack(); s=StackDefault{}; const std::string v=env("VJ_SPEC_STACK"),d=env("VJ_SPEC_DRAFT");
    if (!v.empty() && v!="off") { err="VJ_SPEC_STACK="+v+" is unknown: unset = slots auto, two sizes, p8 matrices; off = 36 slots, normal matrices"; return false; }
    if (d!="dspark" && d!="both") { s.off="no draft model"; return true; }
    if (!v.empty()) { s.off="VJ_SPEC_STACK=off"; return true; }
    if (!env("VJ_HOLDER_SOCK").empty()) { s.off="VJ_HOLDER_SOCK: the memory plan of auto would count the holder's experts twice"; return true; }
    const auto give=[](const char* n,const char* x) { return env(n).empty() && !::setenv(n,x,1); };
    s.slots=give("VJ_IQ_CACHE_SLOTS","auto"); s.split=RamImage::wants_auto() && give("VJ_IQ_CACHE_SPLIT",kStackSplit); s.p8=give("VJ_IQ_DENSE_P8","1"); return true;
}
// Behind a refusal of the memory plan when the caller did not ask for auto: how to go on.
inline std::string stack_hint() { return stack().slots?" (auto is the default here: name VJ_SPEC_DRAFT_BYTES and VJ_IQ_CARD_LIMIT_GIB=31.5, or VJ_IQ_CACHE_SLOTS, or VJ_SPEC_STACK=off)":""; }
// One line at the start: slots of both sizes, form of the matrices, who said so, and what the plan leaves free. full, small: numbers per card; block: the big block of a card with the draft model.
inline std::string stack_text(size_t full,size_t full_bytes,size_t small,size_t small_bytes,int form,size_t block,size_t limit) {
    const auto& s=stack(); const char* forms[]={"normal","p8","normal with a p8 copy","p8 and normal in turn"}; const auto by=[&](bool ours,const char* n){ return std::string(ours?"default":!env(n).empty()?"named":s.off.empty()?"not set":"not set, "+s.off); };
    std::string t="SPEC STACK slots per card "+std::to_string(full+small)+": "+std::to_string(full)+" of "+std::to_string(full_bytes)+" bytes"; if (small) t+=" and "+std::to_string(small)+" of "+std::to_string(small_bytes)+" bytes (card 1: full ones)";
    return t+" ("+by(s.slots,"VJ_IQ_CACHE_SLOTS")+(small?", two sizes "+by(s.split,"VJ_IQ_CACHE_SPLIT"):"")+"); dense matrices "+(form>=0 && form<4?forms[form]:"?")+" ("+by(s.p8,"VJ_IQ_DENSE_P8")+"); DERIVED free per card under the limit of "+std::to_string(limit)+" bytes: "+std::to_string((long long)limit-(long long)block)+" beside the big block of "+std::to_string(block)+"\\n";
}
// Card memory really taken, as the driver counts it,''')
sub(X,'''    const bool spec_dry=is_spec && spec::env("VJ_SPEC_DRY")=="1";
''','''    const bool spec_dry=is_spec && spec::env("VJ_SPEC_DRY")=="1";
    if (is_spec && !is_chat) if (std::string why;!spec::stack_default(why)) { std::fprintf(stderr,"refused before KFD: %s\\n",why.c_str()); return 2; } // before anything reads these variables
''')
sub(X,'''    if (!outside) { std::fprintf(stderr,"refused before KFD: %s\\n",err.c_str()); return 2; }
''','''    if (!outside) { std::fprintf(stderr,"refused before KFD: %s%s\\n",err.c_str(),spec::stack_hint().c_str()); return 2; }
''')
sub(X,'and a reserve of %zu bytes\\n",RamImage::ordinary,RamImage::auto_reserve); return 1; }','and a reserve of %zu bytes%s\\n",RamImage::ordinary,RamImage::auto_reserve,spec::stack_hint().c_str()); return 1; }')
sub(X,'''        if (is_chat) { TileLayout at; at.pack=''','''        if (is_spec && !is_chat) std::fputs(spec::stack_text(image.cache_slots,image.plan.slot[0],image.small_slots,image.small[0],dense_r64::form(),arena,card_limit).c_str(),stderr);
        if (is_chat) { TileLayout at; at.pack=''')
