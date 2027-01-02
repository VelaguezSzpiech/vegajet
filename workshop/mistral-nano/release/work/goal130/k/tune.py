from pathlib import Path
s=Path('bench.cpp').read_text()
i=s.index('      if(K==3072')
j=s.index('   if(up)outputs',i)
s=s[:i]+'''   }
''' +s[j:]
i=s.index('   for(unsigned m:{20,30})')
j=s.index('      Kernel direct',i)
s=s[:i]+'''   for(unsigned m:{15,20,30}) {
    unsigned code=a.gate_wgs&&a.router_wgs?(m==20?17:5):a.router_wgs?(m==20?21:m==15?34:11):
        g.rows>=87000?(m==20?17:5):a.gate_wgs?(m==20?23:11):g.rows==4096&&m==30?11:23;
    unsigned v=g.cols==1536?(m<=16?34:38):g.cols==4096?(m<=16?42:34):m<=16?34:m==20?38:42;
    unsigned splits=fixed?(code%12>=6?8:4):4;
    unsigned rows=fixed?4+code/12:2+v%24/4;
    double cos=0;
    for(unsigned variant: {5,11,17,21,23,29,34,38,42}){
      if(fixed&&(variant>34||variant==code||(variant%12>=6?8:4)!=splits)) continue;
      if(!fixed&&(variant<34||variant==v)) continue;
      std::string basefile="../n32bank/long20_"+std::string(fixed?"a":"b")+std::to_string(fixed?code:v)+".co";
      std::string name="../n32bank/long20_"+std::string(fixed?"a":"b")+std::to_string(variant)+".co";
''' +s[j:]
s=s.replace('const unsigned R=rows,S=splits;', 'const unsigned R=id?(fixed?4+variant/12:2+variant%24/4):rows,S=splits;')
assert 'R=id?' in s
Path('tune.cpp').write_text(s)
