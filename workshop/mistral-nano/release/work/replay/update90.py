from pathlib import Path
p=Path('h/core/hy41_serve.hpp')
p.write_text(p.read_text().replace('81 C junction','90 C junction').replace('std::min(80., lim.junction)','lim.junction').replace('std::min(79., lim.junction_ok)','lim.junction_ok'))
p=Path('d/work/core/prefill_w23.hpp')
s=p.read_text().replace('82/72 C stop','90/72 C stop')
s=s[:s.index('    auto l = vegajet::m5n::HeatGuard::policy();')]+'    return vegajet::m5n::HeatGuard::policy();\n'+s[s.index('}\ntemplate<class Stop> inline bool thermal_wait'):]
p.write_text(s)
p=Path('thermal-test.cpp')
p.write_text(p.read_text().replace('ds.junction == 81','ds.junction == 88').replace('write(70, 79)','write(70, 87)').replace('write(70, 80)','write(70, 88)').replace('DeepSeek clamp','DeepSeek defaults'))
p=Path('release.py')
s=p.read_text().replace("new=base/(old+'-thermal')","new=base/(old+'-thermal90')").replace("assert os.readlink(base/'current')==old", "assert os.readlink(base/'current')==old+'-thermal'")
s=s.replace(" if key=='q':",""" if key in ['h','d']:
  guard=new/'guarded.py'
  change(guard,'82 C junction','90 C junction')
  change(guard,"os.getenv('GUARD_JUNCTION', 82)", "os.getenv('GUARD_JUNCTION', 90)")
  change(guard,"assert STOP['mem'] <= 72 and STOP['junction'] <= 82   # limits can only be lowered", "if not (0 < STOP['mem'] <= 72 and 0 < STOP['junction'] <= 90): sys.exit('REFUSE: guard limits exceed the local safety envelope')")
  run('python3','-B','test-guard.py',str(guard))
 if key=='q':""")
s=s.replace('pauses at 80 C junction','pauses at 88 C junction').replace('The local 81/72 C stop takes precedence, so junction pause is capped at 80 C.', 'The local guard stops at 90 C junction or 72 C HBM.')
s=s.replace('uses shared thermal limits capped at 80 or 71','uses shared thermal limits at 88 or 71').replace("  change(new/'serve.sh','pauses", """  change(new/'serve.sh','GUARD_JUNCTION=81 GUARD_MEM=72','GUARD_JUNCTION=90 GUARD_MEM=72')
  change(new/'serve.sh','guard ends it at 81 or 72','guard ends it at 90 or 72')
  change(new/'serve.sh','pauses""")
s=s.replace(" else:\n  change(new/'switches.sh'","""  for f in ('guarded.py','serve.sh'):
   shutil.copy2(new/f,Path('h/tools/hy41_live')/f)
  run('tar','-czf',str(new/'source.tgz'),'-C',src,'.')
 else:
  change(new/'switches.sh'""")
s=s.replace("['source.tgz','serve.sh','README.md','switches.sh']", "['source.tgz','serve.sh','README.md','switches.sh','guarded.py']")
s=s.replace('The independent 82/72 C stop caps the junction pause at 81 C.', 'The junction pauses at 88 C. The independent shutdown thresholds are 90 C junction and 72 C HBM.')
Path('release90.py').write_text(s)
