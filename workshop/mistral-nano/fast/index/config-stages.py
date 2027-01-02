from pathlib import Path
p=Path("tools/m5n/vj_m5n_engine.cpp")
s=p.read_text().replace('    bool reuse_previous=false;','    bool reuse_previous=false;\n    unsigned attention_pair=0;')
s=s.replace('                block.reuse_previous=ordinal++%2;', '                block.attention_pair=ordinal/2;\n                block.reuse_previous=ordinal++%2;')
s=s.replace('    unsigned block_budget() const {','    unsigned wider_pairs=15;\n    unsigned block_budget(const Block& b) const {\n        if(b.attention_pair>=4 || !(wider_pairs&(1u<<b.attention_pair)))return 2048;')
s=s.replace('block_budget()', 'block_budget(b)')
p.write_text(s)
p=Path("tools/m5n/m5n_fast_bench.inc")
s=p.read_text().replace('        if(op=="pairs"){','''        if(op=="layers"){
            if(!(plan>>e.wider_pairs) || e.wider_pairs>15)die("invalid layer mask");
            continue;
        }
        if(op=="pairs"){''')
p.write_text(s)
p=Path("tools/m5n/m5n_fast_offline.inc")
s=p.read_text().replace('if(op=="features" || op=="teacher" || op=="truth"){','''if(op=="features" || op=="teacher" || op=="truth" || op=="screen"){''')
s=s.replace('    auto logits=create(path.string()+".f32");','    std::ofstream logits;\n    if(op!="screen")logits=create(path.string()+".f32");').replace('    if(op=="teacher"){','    if(op!="truth"){')
s=s.replace('        uint32_t meta[]={i,t};','''        // Cheap early rejection only. Promotion always uses full logits.
        if(op=="screen"){
            top+=wanted[i][t]==token;
            ++total;
            return;
        }
        uint32_t meta[]={i,t};''')
s=s.replace('    logits.close();\n    if(total!=640 || !logits)','    if(op!="screen")logits.close();\n    if(total!=640 || (op!="screen" && !logits))')
s=s.replace('    fprintf(stderr,"TEACH %s width=%u top1=%u/640\\n",name.c_str(),m,top);','    fprintf(stderr,"%s %s width=%u top1=%u/640\\n",op=="screen"?"SCREEN":"TEACH",name.c_str(),m,top);')
p.write_text(s)
