#!/bin/bash
# Offline compile + ISA audit. No GPU is touched: hipcc --genco only emits a code object.
# Gates: 0 spills, 0 scratch, <= 64 VGPR, lds_dword=0, s_bfe_i64=0, buffer_wbinvl1=0.
set -u
W="$(cd "$(dirname "$0")" && pwd)"; B="$W/build"; mkdir -p "$B"
HIPCC=/opt/rocm/bin/hipcc; LLVM=/opt/rocm/llvm/bin
fail=0
for src in vj_prefill_moe_grouped_dot8 vj_moe_bucket_sort; do
  "$HIPCC" --offload-arch=gfx906 -O3 --genco -I"$W" "$W/$src.hip" -o "$B/$src.hsaco" 2>"$B/$src.log" || { echo "COMPILE FAIL $src"; cat "$B/$src.log"; exit 1; }
  # --genco emits a clang offload bundle; unbundle to the raw gfx906 ELF before inspecting it.
  T=$("$LLVM/clang-offload-bundler" --list --type=o --input="$B/$src.hsaco" | grep gfx906 | head -1)
  "$LLVM/clang-offload-bundler" --unbundle --type=o --targets="$T" --input="$B/$src.hsaco" --output="$B/$src.elf" || { echo "UNBUNDLE FAIL"; exit 1; }
  "$LLVM/llvm-objdump" -d --mcpu=gfx906 "$B/$src.elf" > "$B/$src.s" || exit 1
  "$LLVM/llvm-readobj" --notes "$B/$src.elf" > "$B/$src.notes" || exit 1
  echo "=== $src.hsaco ($(stat -c%s "$B/$src.hsaco") B)"
  python3 -I - "$B/$src.notes" "$B/$src.s" <<'PY'
import re,sys
notes=open(sys.argv[1]).read(); asm=open(sys.argv[2]).read()
# per-kernel metadata blocks
kern=re.split(r'\n\s*- \.agpr_count',notes)
names=re.findall(r'\.name:\s+(\S+)\n\s+\.private_segment_fixed_size:\s+(\d+)',notes)
def grab(key):
    return re.findall(r'\.%s:\s+(\d+)'%key,notes)
sgpr=grab('sgpr_count'); vgpr=grab('vgpr_count'); spill=grab('vgpr_spill_count'); sspill=grab('sgpr_spill_count')
lds=grab('group_segment_fixed_size'); priv=grab('private_segment_fixed_size')
syms=re.findall(r'\.symbol:\s+(\S+\.kd)',notes)
bad=0
if not syms: print("GATE: FAIL (no kernels parsed)"); sys.exit(1)
print("%-28s %5s %5s %6s %6s %6s %8s"%("kernel","VGPR","SGPR","spillV","spillS","scratch","LDS_B"))
for i,s in enumerate(syms):
    v=int(vgpr[i]);ok=(v<=64 and int(spill[i])==0 and int(sspill[i])==0 and int(priv[i])==0)
    bad|= (not ok)
    print("%-28s %5d %5d %6s %6s %6s %8s  %s"%(s[:-3],v,int(sgpr[i]),spill[i],sspill[i],priv[i],lds[i],"OK" if ok else "FAIL"))
lds_dword=len(re.findall(r'^\s+\w+:\s+[0-9a-f ]+\s+ds_(read|write|load|store|bpermute|permute|swizzle|add|max|min|inc|dec|and|or|xor|cmpst)\w*',asm,re.M))
ds_any=len(re.findall(r'\bds_\w+',asm))
bfe=len(re.findall(r'\bs_bfe_i64\b',asm))
wb=len(re.findall(r'\bbuffer_wbinvl1\w*',asm))
scr=len(re.findall(r'\bscratch_\w+',asm))+len(re.findall(r'buffer_(load|store)_\w+\s+\S+,\s*off,\s*s\[\d+:\d+\],\s*s\d+\s+offen',asm))
dot4=len(re.findall(r'\bv_dot4_i32_i8\b',asm)); dot8=len(re.findall(r'\bv_dot8_i32_i4\b',asm))
print("lds_dword(ds_* instr)=%d  s_bfe_i64=%d  buffer_wbinvl1=%d  scratch_*=%d   (v_dot4_i32_i8=%d v_dot8_i32_i4=%d)"%(ds_any,bfe,wb,scr,dot4,dot8))
if bad or ds_any or bfe or wb or scr: print("GATE: FAIL"); sys.exit(1)
print("GATE: PASS")
PY
  [ $? -eq 0 ] || fail=1
done
exit $fail
