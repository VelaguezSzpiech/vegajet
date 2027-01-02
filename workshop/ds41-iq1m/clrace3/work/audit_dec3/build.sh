T=/srv/dev-bulk/builds/ds41-iq1m-clctx; Z=/srv/dev-bulk/builds/ds41-iq1m-clrace3; A=$Z/audit_dec3; S=$A/src; export TMPDIR=$Z/tmp; cd $A
# same path as the lane's build, so that names inside the objects match: compiled from the worktree only if equal to the archive
diff -rq $T/dec3/core $S/core; diff -rq $T/dec3/tools $S/tools; diff -rq $T/dec3/include $S/include; diff -rq $T/dec3/ops $S/ops
I="-I$T/gbuild-ship/generated -I$S -I$S/include -I$S/tools -I/usr/include/libdrm"
ls $T/dec3b/obj/*.o | xargs -n1 basename | sed 's/\.o$//' | xargs -P7 -I{} sh -c 'f='$S'/core/{}.cpp; [ -f $f ] || f='$S'/tools/{}.cpp; g++ -std=c++17 -O3 -DNDEBUG -fopenmp '"$I"' -c $f -o obj/{}.o 2>/dev/null; cmp -s obj/{}.o '$T'/dec3b/obj/{}.o && echo same {} || echo DIFFERENT {}'
g++ -o iq $(ls obj/*.o | grep -v iq_tile_prefill) -fopenmp -lpthread -ldl; cmp iq $T/dec3b/iq && echo iq same; cmp <(cd $T/dec2b/mod; sha256sum * | sort) <(cd $T/dec3b/mod; sha256sum * | sort) && echo modules same as dec2b; (cd $T/dec3b/mod; sha256sum -c SHA256SUMS | grep -vc OK); echo BUILDDONE
