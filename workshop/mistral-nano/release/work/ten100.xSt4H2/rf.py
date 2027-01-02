from pathlib import Path
src=Path('rbench.cpp').read_text()
s=src.replace('ship/long20_vj_m5n_plan8","pick','ship/long20_wavepick","pick')
i=s.index(' auto fresh=')
s=s[:i]+s[s.index(' auto ids=',i):]
i=s.index('    auto combined=')
s=s[:i]+'''    auto fname=group==4?"rf1/v000.hsaco":"rf1/v001.hsaco";
    auto fresh=q.load(fname,"vj_m5n_pick",modules),combined=q.load(fname,"vj_m5n_group",modules);
'''+s[s.index('    std::map<unsigned,std::vector<double>> time',i):]
i=s.index('           if(p==2)q.dispatch(')
s=s[:i]+'''           {
'''+s[s.index('              q.dispatch(p?fresh:old',i):]
s=s.replace('q.dispatch(plan,PlanArgs', 'q.dispatch(p==2?combined:plan,PlanArgs')
Path('rfbench.cpp').write_text(s)
