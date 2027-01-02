#!/bin/bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")/../../work"
export HY_BUILDS=/srv/dev-bulk/builds/hy41 OPENBLAS_NUM_THREADS=1
if [[ ${1:-} != inner ]]; then exec ../../heavy.sh bash ../src/tools/hy41_climb_score.sh inner "$@"; fi
shift
R=/srv/dev/opt/therock-7.12; export VEGAJET_ROCM_PATH=$R
D=$HY_BUILDS/astra3; E=$HY_BUILDS/split9/engg
cd ../src
python3 -B tools/hy41_climb_bounds.py >&2
if [[ ! -x $D/pack ]]; then g++ -I. -O2 -std=c++20 tools/hy41_climb_pack.cpp -o $D/pack; fi
run(){
 local v=$1 f=23 s=iq4xs_p p=2 d=11 vg=64 src=ops/kernels/vj_hy41_down_rows.hip
 case $v in
 a*|b[0-9]*) export HY_DRAFT_BF16=${HY_DRAFT_BF16:-/srv/ai/work/hy4.1-flash-dfly2.1/model-00132-of-00132.safetensors};;
 q*) export HY_DRAFT_Q8=${HY_DRAFT_Q8:-/srv/ai/work/hy41-draft-q8/dfly2.1-q8_0.safetensors};;
 z*) ;;
 w*|f*|i*|l*|r*|o*) f=${v:1:1};;
 g*) f=${v:1:2}; vg=40;;
 base) ;;
 c*|t*) d=8;;
 d*) d=${v#d};;
 v*) vg=${v#v};;
 p*) p=${v#p};;
 s*) f=21; s=iq3s; p=0; d=${v#s};;
 x*) f=18; s=iq3xxs; p=0; d=${v#x};;
 *) return 2;; esac
 local o=$D/$v n=vj_hy41_down_rows_$s
 mkdir -p "$o"; export TMPDIR=$o
 local -a defs=(-DVJ_HY_FMT=$f -DVJ_DR_PAIRS=$p -DVJ_DR_DECODE=$d)
 local kernel=$n refmod='' compiler=$R
 if [[ $v == z* ]]; then
 if [[ $v == zbase ]]; then python3 -B tools/hy41_climb_sum.py zbase >&3; return; fi
 n=vj_hy41_draft_sum4_r3; kernel=$n; refmod=vj_hy41_draft_split; src=$o/sum.hip; defs=(-DHY41_DRAFT_SEPARATE_APPEND -mllvm -structurizecfg-skip-uniform-regions)
 python3 -B tools/hy41_climb_sum_gen.py "$v" "$src"
 fi
 if [[ $v == w* ]]; then
 export HY_GGUF_DIR=${HY_GGUF_DIR:-/srv/ai/work/hy4.1-flash-iq3_s-xylolabs}
 if [[ $v == wbase ]]; then python3 -B tools/hy41_climb_walk.py wbase >&3; return; fi
 compiler=/opt/rocm-6.4.1; n=vj_hy41_split_first2_walk$f; kernel=$n; src=$o/walk.hip
 vg=84; if [[ $f == 2 ]]; then vg=48; fi
 defs=(-DVJ_HY_WALK_N=${f}u -DVJ_HY_WALK_P=1u -DVJ_HY_VGPR=$vg)
 python3 -B tools/hy41_climb_walk_gen.py "$v" "$src"
 fi
 if [[ $v == f* ]]; then
 export HY_GGUF_DIR=${HY_GGUF_DIR:-/srv/ai/work/hy4.1-flash-iq3_s-xylolabs}
 if [[ $v == fbase ]]; then python3 -B tools/hy41_climb_fo.py fbase >&3; return; fi
 n=rows_k$f; kernel=vj_hy41_rows_lane8_k$f; src=$o/fo.hip; defs=(-DVJ_HY_K=$f -mllvm -structurizecfg-skip-uniform-regions)
 python3 -B tools/hy41_climb_fo_gen.py "$v" "$src"
 fi
 if [[ $v == i* ]]; then
 export HY_GGUF_DIR=${HY_GGUF_DIR:-/srv/ai/work/hy4.1-flash-iq3_s-xylolabs}
 if [[ $v == ibase ]]; then python3 -B tools/hy41_climb_in.py ibase >&3; return; fi
 n=vj_hy41_rmi; kernel=${n}_in4_k$f; src=$o/in.hip; defs=(-mllvm -structurizecfg-skip-uniform-regions)
 python3 -B tools/hy41_climb_in_gen.py "$v" "$src"
 fi
 if [[ $v == l* ]]; then
 if [[ $v == lbase ]]; then python3 -B tools/hy41_climb_val.py lbase >&3; return; fi
 n=vj_hy41_rmi; kernel=${n}_val_k$f; src=$o/val.hip; defs=(-mllvm -structurizecfg-skip-uniform-regions)
 python3 -B tools/hy41_climb_val_gen.py "$v" "$src"
 fi
 if [[ $v == r* ]]; then
 if [[ $v == rbase ]]; then python3 -B tools/hy41_climb_rmq.py rbase >&3; return; fi
 n=vj_hy41_rmq; kernel=${n}_k$f; src=$o/rmq.hip; defs=(-mllvm -disable-machine-licm -mllvm -structurizecfg-skip-uniform-regions)
 python3 -B tools/hy41_climb_rmq_gen.py "$v" "$src"
 fi
 if [[ $v == a* || $v == b[0-9]* ]]; then
 if [[ $v == abase ]]; then
 g++ -std=c++20 -O1 -I. -Iinclude tools/hy41_climb_df_list.cpp -o "$D/dflist"
 "$D/dflist" attn > "$D/ap.txt"
 python3 -B tools/hy41_climb_ap.py "$v" >&3; return
 fi
 n=vj_hy41_draft_q_r3; if [[ $v == b* ]]; then n=vj_hy41_draft_value_r3; fi
 kernel=$n; refmod=vj_hy41_draft_split; src=$o/ap.hip; defs=()
 python3 -B tools/hy41_climb_ap_gen.py "$v" "$src"
 fi
 if [[ $v == q* ]]; then
 if [[ $v == qbase ]]; then
 g++ -std=c++20 -O1 -I. -Iinclude tools/hy41_climb_df_list.cpp -o "$D/dflist"
 "$D/dflist" > "$D/df.txt"
 python3 -B tools/hy41_climb_df.py "$v" >&3; return
 fi
 n=vj_hy41_draft_q8w8_3v3072; kernel=$n; refmod=vj_hy41_draft_q8; src=$o/df.hip; defs=()
 python3 -B tools/hy41_climb_df_gen.py "${v:1}" "$src"
 fi
 if [[ $v == o* ]]; then
 if [[ $v == obase ]]; then python3 -B tools/hy41_climb_out.py obase >&3; return; fi
 n=rows_k$f; kernel=vj_hy41_rows_q8s16_k$f; src=$o/out.hip
 python3 -B tools/hy41_climb_out_gen.py "${v:2}" "$f" "$src"
 defs=(-DVJ_HY_K=$f)
 fi
 if [[ $v == g* ]]; then
 if [[ ! -x $D/gpack ]]; then g++ -I. -O2 -std=c++20 tools/hy41_climb_gu_pack.cpp -o $D/gpack; fi
 if [[ $v == gbase* ]]; then python3 -B tools/hy41_climb_gu.py "$v" "${v#gbase}" >&3; return; fi
 n=vj_hy41_gu_s64_rows_${f}_o; kernel=$n; src=$o/gu.hip
 python3 -B tools/hy41_climb_gu_gen.py "${v:3}" "$src"
 defs=(-DVJ_HY_GFMT=$f -DVJ_HY_UFMT=$f -DVJ_HY_OVERLAP_U=1 -DVJ_HY_VGPR=$vg)
 fi
 if [[ $v != base ]]; then
 if [[ $v == t* ]]; then
 src=$o/tail.hip
 python3 -B tools/hy41_climb_tail.py "${v#t}" "$src"
 fi
 if [[ $v == c* ]]; then
 python3 -B tools/hy41_climb_cut.py "${v#c}" "$o"
 g++ -O2 -std=c++20 -I"$o" -I. -DVJ_DR_DECODE=$d tools/hy41_climb_plan.cpp -o "$o/check"
 "$o/check"
 fi
 ROCM_PATH=$compiler $compiler/bin/hipcc --offload-arch=gfx906 --genco -fuse-cuid=none -O3 -ffp-contract=off -std=c++17 -I"$o" -I. "${defs[@]}" -DVJ_HY_NAME=$n -DVJ_DR_VGPR=$vg -x hip "$src" -o $o/last.bundle
 $R/lib/llvm/bin/clang-offload-bundler --type=o --unbundle --input=$o/last.bundle --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --output=$o/$n.hsaco
 $E/hsaco_gate $o/$n.hsaco
 python3 -B tools/hy41_hazard_check.py $o/$n.hsaco
 python3 -B tools/hy41_barrier_check.py $o/$n.hsaco
 python3 -B tools/hy41_fp_check.py $o/$n.hsaco:$kernel $E/mod/${refmod:-$n}.hsaco:$kernel
 fi
 if [[ $v == z* ]]; then python3 -B tools/hy41_climb_sum.py "$v" >&3; elif [[ $v == w* ]]; then python3 -B tools/hy41_climb_walk.py "$v" >&3; elif [[ $v == f* ]]; then python3 -B tools/hy41_climb_fo.py "$v" >&3; elif [[ $v == i* ]]; then python3 -B tools/hy41_climb_in.py "$v" >&3; elif [[ $v == l* ]]; then python3 -B tools/hy41_climb_val.py "$v" >&3; elif [[ $v == r* ]]; then python3 -B tools/hy41_climb_rmq.py "$v" >&3; elif [[ $v == a* || $v == b[0-9]* ]]; then python3 -B tools/hy41_climb_ap.py "$v" >&3; elif [[ $v == q* ]]; then python3 -B tools/hy41_climb_df.py "$v" >&3; elif [[ $v == o* ]]; then python3 -B tools/hy41_climb_out.py "$v" >&3; elif [[ $v == g* ]]; then python3 -B tools/hy41_climb_gu.py "$v" "$f" >&3; else python3 -B tools/hy41_climb_down.py "$v" "$f"; fi
}
exec 3>&1
for v in "$@"; do
 [[ $v =~ ^(base|abase|qbase|obase|rbase|lbase|ibase|fbase|zbase|z[0-9]+|wbase|w[24][0-9]+|[filor][234][0-9]+|gbase[0-9]+|[abqgcdvpsxt][0-9]+)$ ]] || exit 2
 (set -e; run "$v") >../work/"$v".log 2>&1
 if [[ $v != z* && $v != w* && $v != f* && $v != i* && $v != l* && $v != r* && $v != g* && $v != o* && $v != q* && $v != a* && $v != b[0-9]* ]]; then python3 -B tools/hy41_climb_score.py "$v"; fi
done
