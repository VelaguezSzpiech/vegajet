exec(open('harden.py').read())
import json
codes=(5,11,14,17,21,23,29,34)
for v in codes:
 a=json.load(open('ax1/autotune_results.json'))['compiled'][v]
 assert a['ok'] and a['macros']['ROWS']==4+v//12 and a['macros']['SPLIT_K']==(4 if v%12<6 else 8)
 link('a'+str(v),'ax1/v%03d.hsaco'%v)
link('fanup','fu1/v016.hsaco');link('fandown','fd1/v011.hsaco')
sub('sp[44],red[44]','sp[80],red[80]')
sub('        s.recent=K(','''        for(int v:{5,11,14,17,21,23,29,34}){
            std::string mod="a"+std::to_string(v);
            s.sp[44+v]=K(mod.c_str(),"tile2d");s.red[44+v]=K(mod.c_str(),"collapse");
        }
        s.recent=K(''')
sub('K(i ? "vj_m5n_up8" :','K(i ? "fanup" :')
sub('K(i ? "vj_m5n_down8" :','K(i ? "fandown" :')
sub('const unsigned h=2+v%24/4,splits=1u<<(v&3);','''unsigned h=2+v%24/4,splits=1u<<(v&3);
            // Only 3072-wide inline activations use the fixed row-pitch reader.
            bool fixed=m>=8;
            for(unsigned j=0;j<a.nseg;++j)
                fixed&=a.seg[j].cols==3072 && !a.seg[j].xd;
            if(fixed){
                unsigned code;
                if(a.gate_wgs && a.router_wgs)
                    code=m<=10?21:m<=12?29:m<=16?5:m==17?23:m==18?21:m==19?29:m==20?17:m<=24?34:m<=27?23:5;
                else if(a.router_wgs)
                    code=m==17||m==19||m==20?21:m%4==0||m==30?11:34;
                else if(a.gate_wgs)
                    code=m<=16?11:m<=21?23:m<=24?34:m<=27?21:5;
                else if(g.rows==4096)
                    code=m<=10||m==20?14:m<=14||m>=28?5:m<=16?23:34;
                else code=m==16?11:m<=21||m>=27?23:34;
                if(m>8 || !a.gate_wgs || !a.router_wgs){
                    v=44+code; h=4+code/12; splits=code%12>=6?8:4;
                }
            }''')
sub('const unsigned v=rows<=4?8:rows<8?6:','unsigned v=rows<=4?8:rows<8?6:')
sub('const unsigned split=1u<<(v&3),h=2+v/4;','''unsigned split=1u<<(v&3),h=2+v/4;
                if(fast && rows>=8){
                    const unsigned code=rows==8||rows>=25||(rows>=13&&rows<=16)?5:rows<=10|| (rows>=17&&rows<=20)?17:29;
                    v=44+code;h=4+code/12;split=4;
                }''')
sub('#include "wide7.hpp"','#include "wide11.hpp"')
a=Path('wide7.hpp').read_text()
a=a.replace('if(price)for','''if(price>=2)curve.ms={0,6.6,8.2,9.1,10,10.7,11.3,11.7,12.4,13.0,13.9,14.7,15.7,16,16.3,16.8,17.8,18.6,19.2,20.6,20.3,22,23.4,24,23.8,25.3,26.1,26.6,27.1,27.4,27.7};
    if(price==1)for''')
a=a.replace('        Plan p = prev[a][b];','''        if ((::price == 3 && a > 20) || (::price == 4 && a > 16)) continue;
        Plan p = prev[a][b];''')
Path('wide11.hpp').write_text(a)
sub('kind<22;kind++','kind<26;kind++')
sub('kind==15||kind==17))continue;', 'kind==15||kind==17||kind==18||kind==20||kind==23||kind==24))continue;')
sub('kind>=20?3:2;', 'kind==24?1:kind>=25?3:2;')
sub('                    pm=kind==1','''                    if(kind>=18){
                        price=kind<=21||kind>=25?2:kind<=23?3:4;
                        confidence=kind==18?0:kind==19||kind==22?.55:kind==21?.8:kind==24?0:.72;
                        dwindow=128;
                    }
                    pm=kind==1''')
Path('eleven.cpp').write_text(s)
