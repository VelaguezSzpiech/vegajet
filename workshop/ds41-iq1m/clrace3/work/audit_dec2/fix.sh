# fix.sh: the missing refusals tried in a copy, and what they do to the dry runs
T=/srv/dev-bulk/builds/ds41-iq1m-clctx; Z=/srv/dev-bulk/builds/ds41-iq1m-clrace3; A=$Z/audit_dec2; W=/srv/dev/projects/ds41-iq1m/clrace3/work/audit_dec2; export TMPDIR=$Z/tmp; mkdir -p $A/x; cd $A/x; for k in core include ops; do ln -sfn $A/src/$k $k; done; cp -r $A/src/tools tools
python3 -I - <<'P'
f='tools/iq_spec_decode.hpp'; s=open(f).read()
a='    m1=m[0]; m6=m[1]; return true;\n}\n// Two lines'; assert s.count(a)==1
n='''    const auto is=[](const char* v,char c){ const char* e=std::getenv(v); return e && *e==c; }; const flowsw::Mask all=m[0]|m[1];
    if (flow && (all&flowsw::kCodeVram) && !is("VJ_CODE_BOTH",'1')) { err="the decode switches (codevram) need VJ_CODE_BOTH=1"; return false; }
    if (flow && (all&(flowsw::kGuDeal|flowsw::kDownToks|flowsw::kDownRows)) && is("VJ_IQ_PLANAR",'1')) { err="the decode switches (gudeal, downtoks, downrows) read the file layout: VJ_IQ_PLANAR=0"; return false; }
    if (!flow && strict_paths.on) { err="--spec and --chat need VJ_IQ_VERIFY_FLOW=1"; return false; }
'''
s=s.replace(a,n+a); open(f,'w').write(s)
f='tools/iq_prefill_decode.cpp'; s=open(f).read(); a='if (k>=spec::kNewArm) { if ('; assert s.count(a)==1
s=s.replace(a,'if (k>=spec::kNewArm) { if (spec::env("VJ_SPEC_OPT_M1").empty() || spec::env("VJ_SPEC_OPT_M6").empty()) { std::fprintf(stderr,"refused before KFD: arms from 100 on need VJ_SPEC_OPT_M1 and VJ_SPEC_OPT_M6\\n"); return 2; } if ('); open(f,'w').write(s)
P
diff -r $A/src/tools tools
g++ -std=c++17 -O1 -fopenmp -I$T/gbuild-ship/generated -I. -Iinclude -Itools -I/usr/include/libdrm -c tools/iq_prefill_decode.cpp -o m.o 2>&1 | grep error; g++ -o iq m.o $(ls $T/dec2b/obj/*.o | grep -v 'iq_prefill_decode\|iq_tile_prefill') -fopenmp -lpthread -ldl
python3 -I - <<'P'
s=open('/srv/dev/projects/ds41-iq1m/clrace3/work/audit_dec2/dry.py').read().replace("D+'/iq'","'/srv/dev-bulk/builds/ds41-iq1m-clrace3/audit_dec2/x/iq'"); exec(s)
P
bash $W/book.sh $A/x/iq | cut -c1-120; rm -rf $A/x; echo FIXDONE
