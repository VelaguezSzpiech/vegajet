from pathlib import Path
src=Path('../../src/tools/m5n')
def edit(p,ops):
 t=p.read_text()
 for a,b in ops:
    assert t.count(a)==1,(p,a)
    t=t.replace(a,b)
 p.write_text(t)
edit(src/'m5n_pages.hpp',[('    SavedPages root;', '''    SavedPages root;
    // Explicit, reusable prefix snapshots bind their image to the model and
    // producer. SessionDisk supplies its own tag. Diagnostic fixtures use v1.
    std::string binding;'''),('        auto expected=header;','''        if (!binding.empty()) ++header[0];
        auto expected=header;'''),('        std::vector<Digest> hashes;', '''        std::vector<Digest> hashes;
        if (!binding.empty() && !SHA256(reinterpret_cast<const unsigned char*>(binding.data()),
                                       binding.size(),hashes.emplace_back().data())) return false;''')])
edit(src/'m5n_resident.hpp',[('inline std::string session_build_key() {','inline std::string session_build_key(bool snapshot=false) {'),('        if(previous=="--kernels") kernels=arg;', '''        if(snapshot && arg=="--save-prefix") continue;
        if(previous=="--kernels") kernels=arg;''')])
