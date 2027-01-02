from pathlib import Path
import os
p=Path('vj_m5n_engine.cpp')
s=p.read_text()
s=s.replace('''        return use_int8 && !tail_permille;
#elif defined(M5N_INT8_ROWS) && !defined(M5N_TURBO_MAX)
        return true;''','''        // This is the archived Turbo control only. Every staged profile
        // isolates the FP16 MTP block and uses a stable target precision.
        return use_int8 && !swarm_upgrade;''')
s=s.replace('if (swarm_upgrade && lane_step && splits==8 && a.nseg', 'if (swarm_upgrade && !up && lane_step && splits==8 && a.nseg')
s=s.replace('            const vm::IdxScoreLanesKA query{{b.ikey,iq,iw,s.score,fine,cols},span};','''#ifdef M5N_SWARM4
            if (cols>32768 || budget!=2048) die("golden score pitch mismatch");
#endif
            const vm::IdxScoreLanesKA query{{b.ikey,iq,iw,s.score,fine,cols},span};''')
s=s.replace('''                const bool low_lat = (low_options&2048) && lane_step && b.up.packed &&
                    M>=2 && M<=12 && down_chunks()==1 && !use_int8 && cells && half;''','''#ifdef M5N_SWARM4
                const bool low_lat=swarm_upgrade && lane_step && b.up.packed && !use_int8 &&
                    cells && half && down_chunks()==1 && vm::swarm::latent_row(M,768);
#else
                const bool low_lat = (low_options&2048) && lane_step && b.up.packed &&
                    M>=2 && M<=12 && down_chunks()==1 && !use_int8 && cells && half;
#endif''')
s=s.replace('            const bool parallel=focus && M>1;', '''#ifdef M5N_SWARM4
            // The two stages share an ABI but have independent crossovers.
            bool common_shape=swarm_upgrade && gdp && !replay_gdp && nh==8 && b.q.packed &&
                              lane_rows.runs==10;
            for (unsigned j=0;common_shape && j<10;++j)
                common_shape &= (lane_rows.run[j]>>8)*10u==M;
            const bool parallel=common_shape && vm::swarm::conv_parallel(M,nh);
            const bool recur=common_shape && vm::swarm::recur64(M,nh);
#else
            const bool parallel=focus && M>1;
            const bool recur=parallel;
#endif''')
s=s.replace('s.q.dispatch(parallel ? s.recur64 : s.k.recur_lanes,ka,true,(parallel ? 16 : 4)*heads,1,1,parallel ? 64 : 256);','s.q.dispatch(recur ? s.recur64 : s.k.recur_lanes,ka,true,(recur ? 16 : 4)*heads,1,1,recur ? 64 : 256);')
s=s.replace('        Clock::time_point decode_start{};','''        // All requests are admitted before the first decode. The final
        // prefill completion is the shared decode start for this cohort.
        Clock::time_point decode_start{};''')
p.write_text(s)
for name in ['vj_m5n_packed_score.hip','vj_m5n_lanes_large.hip']:
 p=Path('../../ops/kernels/m5n')/name
 s=p.read_text()
 a=next(v for v in s.splitlines()if '* 131072)' in v or '*131072)' in v)
 p.write_text(s.replace(a,'#ifdef M5N_SWARM4\n'+a.replace('131072','32768')+'\n#else\n'+a+'\n#endif'))
p=Path('build_engine.sh')
s=p.read_text()
i=s.index('export M5N_PACKED')
s=s[:i]+'''if [ "${M5N_SWARM4:-0}" != 0 ]; then
    echo "Swarm staging needs the pinned 250880-row bank. Use build_swarm_stage.sh." >&2
    exit 2
fi
'''+s[i:];p.write_text(s)
p=Path('m5n_swarm_bench.inc')
s=p.read_text().replace('shorten();continue;', 'shorten();arm.clear();continue;')
s=s.replace('if(!arms || record!="measure"', 'if(!arms || arm.empty() || record!="measure"')
s=s.replace('        std::deque<Req> req;', '        if(op=="native" && prefix!=Engine::boundary) die("native requires original context");\n        std::deque<Req> req;')
p.write_text(s)
w=Path(os.environ['B'])/'swarm4'
p=w/'rebuild'
s=p.read_text()
i=s.index(' elif [[ $k == turbo ]];then')
s=s[:i]+s[s.index(' fi\n',i):];p.write_text(s)
p=w/'dispatch.py'
s=p.read_text()
s=s.replace('assert len(expect)==28','''assert len(expect)==28
for line in log('other4'):
 if line.startswith('M') and 'isolated medians_us' in line:
  r=fields(line);paired('conv',line.split()[0][1:],8,'stock','parallel',r['A'],r['B'],float(r['paired_delta'])>0)
 if line.startswith('M') and 'local-sim' in line:
  r=fields(line);paired('latent',line.split()[0][1:],768,'stock','vector',r['stock'],r['latent'],float(r['paired_diff'])>0)
 if line.startswith('EXACT S+Y'):
  r=fields(line);m=r['M']
  if 'DROP' in line:
   # Paired interval includes zero. A faster median alone is insufficient.
   rows.append(dict(shape_key='recurrence_8',M=int(m),N=8,regime='recurrence',kernel_name='stock',us=float(r['base'])))
   expect['recurrence_8:'+m]='stock'
  else:paired('recurrence',m,8,'stock','recur64',r['base'],r['test'],float(r['delta'])>0)
assert len(expect)==37''')
s=s.replace("('gdp_strip','gdp'","('conv_parallel','conv','parallel'),('latent_row','latent','vector'),('recur64','recurrence','recur64'),('gdp_strip','gdp'")
p.write_text(s)
