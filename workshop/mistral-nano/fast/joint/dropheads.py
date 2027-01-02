from pathlib import Path
import re,os
root=Path("tools/m5n")
for name in ['vj_m5n_engine.cpp','m5n_spec_engine.inc','m5n_fast_bench.inc','m5n_fast_draft_time.inc']:
 p=root/name
 s=p.read_text()
 if 'draft_time.' in name:
  s=s.replace('#ifdef VJ_Q4_DOT8\n','').removesuffix('#endif\n')
  s=s.replace('    const unsigned heads[]={0,4,8,16};\n','').replace('for(unsigned j=0;j<4;j++){\n            const unsigned h=heads[(j+t)%4];\n            e.low_options=saved|h;', '{\n            constexpr unsigned h=0;').replace('        e.low_options=saved;\n','')
  s=s.replace('    const unsigned saved=e.low_options;\n    if(saved&28)die("draft timing requires original head as control");\n','')
 else:
  def simplify(m):
   z=m[1]
   assert '#if' not in z
   return z.split('#else\n',1)[1] if '#else\n' in z else ''
  s=re.sub(r'^#ifdef VJ_Q4_DOT8\n(.*?)^#endif\n',simplify,s,flags=re.M|re.S)
  s=s.replace('    // 1 dense, 2 fused routing, 4 all W4, 8 shortlist W4, 16 exhaustive Q8 shortlist.','    // 1 dense, 2 fused routing. Bits 4, 8 and 16 are retired.')
  s=s.replace('__builtin_popcount(flags&28)>1','(flags&28)').replace('#ifndef VJ_Q4_DOT8\n            if(flags&28)die("draft heads not built");\n#endif\n','')
  s=s.replace('(nh == 5 || nh == 6) && M >= 9 && M <= vm::kLaneMaxRows','(nh == 5 || nh == 6) && M >= 5 && M <= vm::kLaneMaxRows')
 assert 'VJ_Q4_DOT8' not in s
 p.write_text(s)
p=root/'build_engine.sh';s=p.read_text()
s=re.sub(r'    draft_heads=\n.*?    fi\n','',s,flags=re.S).replace('route12 $draft_heads head8','route12 head8')
s=re.sub(r'^ +draft_w4\|w4_pick\).*\n','',s,flags=re.M);p.write_text(s)
b=Path(os.environ['B'])
p=b/'joint/bank';s=p.read_text().replace(' -DVJ_Q4_DOT8','').replace('"$B/gates/work/dyn1/"*.co','"$B/gates/work/dyn1/long20_"once*.co "$B/gates/work/dyn1/long20_route12.co"')
p.write_text(s)
p=b/'validate-plan.py';s=p.read_text().replace('(z&28).bit_count()<=1','not (z&28)');p.write_text(s)
