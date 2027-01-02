exec(open('bankcpu.py').read())
import subprocess
get('build_engine.sh')
build='''
if [ "$M5N_PACKED" = 1 ]; then
    # Match the expert nibble permutation across decode, draft, cached tails and prefill.
    for name in plan4 plan8 up4 up8 down4 down8 gridf8 gridf6 grid8 grid6 xone xpup xpdn; do
        flags=-DM5N_EX8
        case "$name" in
            plan*) k=compact; flags="$flags -DM5N_GROUP=${name#plan} -DM5N_ROUTE_PLAN";;
            up*) k=compact; flags="$flags -DM5N_GROUP=${name#up} -DM5N_ROUTE_UP";;
            down*) k=compact; flags="$flags -DM5N_GROUP=${name#down}";;
            gridf*) k=grid; flags="-DM5N_GRID_M=${name#gridf} -DM5N_GRID_FIXED";;
            grid*) k=grid; flags="-DM5N_GRID_M=${name#grid}";;
            xone) k=moe;;
            xpup) k=moe_prefill; flags="$flags -DM5N_EX8_UP";;
            xpdn) k=moe_prefill;;
        esac
        n=long20_vj_m5n_$name
        d="$src/ops/kernels/m5n"
        "$rocm/bin/hipcc" --offload-arch=gfx906 --genco -fuse-cuid=none -O3 -std=c++17 -I"$src" \\
            $flags -DM5N_LONG_SWARM -I"$d" -x hip "$d/vj_m5n_$k.hip" -o "$out/$n.hsaco"
        "$rocm/lib/llvm/bin/clang-offload-bundler" --type=o --unbundle --input="$out/$n.hsaco" \\
            --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --output="$out/$n.co"
        python3 -B "$src/tools/vj_strict_gate.py" --max-vgpr 48 --src "$d/vj_m5n_$k.hip" \\
            --kernarg-map "$src/tools/m5n/compact_abi.txt" "$out/$n.co"
    done
    long_flag="$long_flag -mssse3"
fi
'''
sub('"$rocm/lib/llvm/bin/clang++" $long_flag',build.lstrip()+'"$rocm/lib/llvm/bin/clang++" $long_flag')
save()
(root/'compact_abi.txt').write_text(Path('shipabi').read_text())
path=root/'vj_m5n_engine.cpp'
s=path.read_text()
sub('static constexpr bool kCompact = true;', '''#if !defined(M5N_TEN) || !defined(M5N_WIDE30) || !defined(M5N_WAVE_SPLIT)
#error Packed swarm requires the 30-row ten-lane kernels
#endif
static constexpr bool kCompact = true;''')
teacher=Path('teach.inc').read_text().replace('if(!tr.read((char*)ref,sizeof ref))', 'if(!tr.read((char*)ref,sizeof ref) || tr.peek()!=EOF)').replace('                    std::ofstream out', '''                    for (auto& answer : ref)
                        for (int id : answer) if (unsigned(id) >= vm::kVocab) die("reference token");
                    if (std::filesystem::exists(name+".f32")) die("teacher trace already exists");
                    std::ofstream out''')
teacher=teacher.replace('width>3||test.size()!=10','width>3||test.size()!=10||width*10>vm::kLaneMaxRows')
teacher='''            if (mode == "teacher") {
                e.index_mode = std::getenv("M5N_STACKED") ? Engine::stacked : Engine::exact;
                e.fast_read = std::getenv("M5N_FAST_READ") != nullptr;
'''+teacher+'''                for (unsigned w=1;w<=3;++w) teacher(w,"teacher"+std::to_string(w*10));
                return 0;
            }
'''
ct=subprocess.check_output(['clang-format-18','--style=file:../../src/.clang-format'],input=('void fixture() {\n'+teacher+'}\n').encode()).decode().splitlines()[1:-1]
sub('            if(mode=="final"){','\n'.join('        '+l for l in ct)+'\n            if(mode=="final"){')
save()
p=Path('staged/ops/kernels/m5n/vj_m5n_gemv_m_body.hiph')
g=p.read_text()
if 'if constexpr (Tiled) {\n#ifndef M5N_EMU' in g:
 g=g.replace('if constexpr (Tiled) {\n#ifndef M5N_EMU', '''if constexpr (Tiled) {
                auto offset = [](uint32_t t, uint32_t stride) {
#ifdef M5N_EMU
                    return t * stride;
#else
                    return __umul24(t, stride);
#endif
                };''').replace('__umul24(t, qs)','offset(t, qs)').replace('__umul24(t, ds)','offset(t, ds)').replace('                }\n#endif\n            } else {','                }\n            } else {')
 p.write_text(g)
