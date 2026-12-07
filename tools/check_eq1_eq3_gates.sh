#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# Offline EQ1/EQ3 gate over the gfx906 code objects of the universal VM. EQ1 is the register/LDS/scratch shape of
# a kernel (0 B private segment, 0 SGPR spills, VGPR <= 64, .text < 24576 B); EQ3 is the ISA rule that bans
# LDS-direct buffer loads (`lds_dword`), which gfx906 cannot encode for loads wider than a dword. Both are
# properties of a built .hsaco, so this gate needs no device, no runtime and no GPU: it reads ELF files only.
#
# Sources of truth, in the order the repo already provides them:
#   * AMDHSA metadata is rendered by llvm-objdump --amdhsa-code-object-metadata, or by llvm-readobj --notes on
#     toolchains whose objdump does not carry the AMD patch (both print the same amdhsa.kernels YAML).
#   * Kernel .text sizes come from the ELF symbol table, and the LDS rule from the disassembly.
#   * vj_hsaco_gate (core/hsaco_gate.hpp, class limits and manifest from ops/kernels/hsaco_gates.txt) and
#     vj_isa_scan (core/hsaco_isa_scan.hpp) are run on every object they are found for, and their verdict is
#     folded into the exit code: they encode rules this script does not re-derive (kernel classification,
#     instruction-boundary decoding).
#
# A code object that is not there is a SKIP, never a pass: only a directory with no VM code object at all fails
# outright, because then the gate proved nothing.
#
# usage: tools/check_eq1_eq3_gates.sh [code-object-dir]
#   code-object-dir  defaults to $VEGAJET_HSACO_DIR, then to the first build directory under this repository that
#                    holds vj_universal_vm*.hsaco or vj_vm_spec_ops.hsaco.
set -euo pipefail

kMaxText=24576   # Vega 20's 32 KB SQC L1I ceiling with headroom; the build gate uses the same number
kMaxVgpr=64      # 4 waves/SIMD

die() {
    printf 'EQ1/EQ3 GATE: FAIL (%s)\n' "$1" >&2
    exit 1
}
say() { printf '%s\n' "$*"; }

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
root=$(cd -- "$script_dir/.." && pwd -P)
[[ -f $root/CMakeLists.txt ]] || die "no repository root above $script_dir"
[[ -f $root/tools/privacy_audit.sh ]] || die "tools/privacy_audit.sh is missing from $root"

# First existing command of a list; an entry with a slash is a path, anything else is looked up on PATH.
first_cmd() {
    local c
    for c in "$@"; do
        [[ -n $c ]] || continue
        if [[ $c == */* ]]; then
            [[ -x $c ]] && { printf '%s\n' "$c"; return 0; }
        elif command -v -- "$c" > /dev/null 2>&1; then
            command -v -- "$c"
            return 0
        fi
    done
    return 1
}

# The LLVM tools of the toolchain this tree was built with, without naming an install prefix: $VEGAJET_ROCM_PATH
# when set, else the prefix hipcc resolves to, else PATH.
rocm=${VEGAJET_ROCM_PATH:-}
if [[ -z $rocm ]] && command -v -- hipcc > /dev/null 2>&1; then
    rocm=$(dirname -- "$(dirname -- "$(readlink -f -- "$(command -v -- hipcc)")")")
fi
objdump=$(first_cmd "${VJ_LLVM_OBJDUMP:-}" llvm-objdump-18 llvm-objdump \
    "${rocm:+$rocm/llvm/bin/llvm-objdump}" 2> /dev/null) ||
    die 'no llvm-objdump found (set VJ_LLVM_OBJDUMP or put llvm-objdump on PATH)'
readobj=$(first_cmd "${VJ_LLVM_READOBJ:-}" llvm-readobj-18 llvm-readobj \
    "${rocm:+$rocm/llvm/bin/llvm-readobj}" 2> /dev/null) || true

md_flag=0
if "$objdump" --help 2> /dev/null | grep -q -- '--amdhsa-code-object-metadata'; then md_flag=1; fi
md_how='llvm-objdump --amdhsa-code-object-metadata'
if [[ $md_flag == 0 ]]; then
    [[ -n $readobj ]] || die "neither $objdump nor an llvm-readobj can render AMDHSA metadata"
    md_how="llvm-readobj --notes ($(basename -- "$objdump") has no AMD metadata patch)"
fi

# ---- code-object directory ----------------------------------------------------------------------------------
dir=''
dir_how=''
if [[ -n ${1:-} ]]; then
    dir=$1
    dir_how='argument'
elif [[ -n ${VEGAJET_HSACO_DIR:-} ]]; then
    dir=$VEGAJET_HSACO_DIR
    dir_how='$VEGAJET_HSACO_DIR'
else
    shopt -s nullglob
    for cand in "$root"/build*/hsaco "$root"/build* "$root"/cmake-build*/hsaco "$root"/out; do
        for probe in "$cand"/vj_universal_vm*.hsaco "$cand"/vj_vm_spec_ops.hsaco; do
            if [[ -f $probe ]]; then
                dir=$cand
                dir_how='first build directory under this repository with a VM code object'
                break 2
            fi
        done
    done
    shopt -u nullglob
fi
[[ -n $dir ]] || die 'no code-object directory: pass one, set $VEGAJET_HSACO_DIR, or build the VM code objects here'
[[ -d $dir ]] || die "code-object directory $dir does not exist"
dir=$(cd -- "$dir" && pwd -P)

# vj_hsaco_gate / vj_isa_scan next to the code objects' build directory, or on PATH.
gate_bin=$(first_cmd "${dir}/../vj_hsaco_gate" vj_hsaco_gate 2> /dev/null) || gate_bin=''
isa_bin=$(first_cmd "${dir}/../vj_isa_scan" vj_isa_scan 2> /dev/null) || isa_bin=''

tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT

# ---- metadata -> one record per kernel: name, symbol, private B, sgpr_spill, vgpr ---------------------------
# The kernel records are the shallowest `.field: value` lines of each `- ` bullet; .args entries are nested one
# level deeper, and `min` keeps the two apart whatever indentation the renderer uses.
cat > "$tmp/awk_meta" <<'AWK'
function flush() {
    if (name != "") printf "%s\t%s\t%s\t%s\t%s\n", name, (sym == "" ? name : sym), priv, sspill, vgpr
    name = ""; sym = ""; priv = "?"; sspill = "0"; vgpr = "?"; min = 999
}
BEGIN { flush() }
/^amdhsa\.kernels:[[:space:]]*$/ { in_k = 1; next }
in_k && /^amdhsa\./ { flush(); in_k = 0; next }
in_k && /^[[:space:]]*- / { flush(); next }
in_k && /^[[:space:]]+\./ {
    line = $0
    indent = match(line, /\./) - 1
    if (indent < min) min = indent
    if (indent != min) next
    rest = substr(line, indent + 2)
    colon = index(rest, ":")
    if (colon == 0) next
    key = substr(rest, 1, colon - 1)
    val = substr(rest, colon + 1)
    gsub(/^[[:space:]]+|[[:space:]]+$/, "", val)
    gsub(/"/, "", val)
    if (key == "name") name = val
    else if (key == "symbol") sym = val
    else if (key == "private_segment_fixed_size") priv = val
    else if (key == "sgpr_spill_count") sspill = val
    else if (key == "vgpr_count") vgpr = val
}
END { flush() }
AWK

# ---- symbol table -> kernel name and .kd-descriptor name -> function size ------------------------------------
# objdump prints `<addr> <flags> F .text <size> [.protected] <name>`: the size follows the section name and the
# visibility token, when there is one, sits between the size and the name - so the size is field 5 and the name is
# the last field, whatever the visibility.
cat > "$tmp/awk_sym" <<'AWK'
function hex(h,   i, n, c) {
    n = 0; h = tolower(h)
    for (i = 1; i <= length(h); ++i) {
        c = index("0123456789abcdef", substr(h, i, 1))
        if (c == 0) return -1
        n = n * 16 + (c - 1)
    }
    return n
}
$3 == "F" && $4 == ".text" && NF >= 6 { printf "%s\t%d\n", $NF, hex($5) }
AWK

# ---- disassembly -> LDS-direct buffer loads per kernel ------------------------------------------------------
cat > "$tmp/awk_dis" <<'AWK'
function header(line,   rest, gt) {
    rest = line
    sub(/^[[:space:]]*[0-9a-fA-F]+[[:space:]]*</, "", rest)
    gt = index(rest, ">")
    if (gt == 0) return ""
    return substr(rest, 1, gt - 1)
}
/^[0-9a-fA-F]+[[:space:]]*<[^>]*>:/ { cur = header($0); next }
{
    if (cur == "") next
    body = $0
    cut = index(body, "//")            # drop the address/encoding comment
    if (cut > 0) body = substr(body, 1, cut - 1)
    if (index(body, "buffer_load") == 0) next
    n = split(body, tok, /[ \t,]+/)
    for (i = 1; i <= n; ++i)
        if (tok[i] == "lds") { lds[cur]++; break }
}
END { for (k in lds) printf "%s\t%d\n", k, lds[k] }
AWK

# ---- the five EQ1/EQ3 rules per kernel ----------------------------------------------------------------------
cat > "$tmp/awk_join" <<'AWK'
function number(v) { return v ~ /^[0-9]+$/ }
function bad(reason) { why = why (why == "" ? "" : ", ") reason }
FILENAME == symf { split($0, f, "\t"); if (number(f[2])) size[f[1]] = f[2] + 0; next }
FILENAME == disf { split($0, f, "\t"); lds_of[f[1]] = f[2] + 0; next }
{
    split($0, f, "\t")
    if (f[1] == "") next
    ++kernels
    kname[kernels] = f[1]
    ksym[kernels] = f[2]; kpriv[kernels] = f[3]; ksspill[kernels] = f[4]; kvgpr[kernels] = f[5]
}
END {
    fails = 0
    for (i = 1; i <= kernels; ++i) {
        k = kname[i]; why = ""
        priv = kpriv[i]; sspill = ksspill[i]; vgpr = kvgpr[i]
        code = (ksym[i] in size) ? size[ksym[i]] : ((k in size) ? size[k] : 0)
        nlds = (k in lds_of) ? lds_of[k] : ((k ".kd" in lds_of) ? lds_of[k ".kd"] : 0)
        if (!number(priv)) bad("private_segment_fixed_size missing")
        else if (priv + 0 != 0) bad("private segment " priv " B")
        if (!number(sspill)) bad("sgpr_spill_count missing")
        else if (sspill + 0 != 0) bad(sspill " SGPR spills")
        if (!number(vgpr)) bad("vgpr_count missing")
        else if (vgpr + 0 > maxvgpr) bad("vgpr " vgpr " > " maxvgpr)
        if (code <= 0) bad("no .text symbol size for " ksym[i])
        else if (code >= maxtext) bad(".text " code " B >= " maxtext)
        if (nlds + 0 != 0) bad("lds_dword=" nlds)
        status = (why == "") ? "PASS" : "FAIL"
        if (why != "") ++fails
        printf "   %s %-40s vgpr=%-3s priv=%-3s B sgpr_spill=%-3s text=%-6s B lds_dword=%s%s\n", status, k,
               vgpr, priv, sspill, code, nlds, (why == "" ? "" : "  <- " why)
    }
    printf "%d %d\n", fails, kernels > counts
}
AWK

# ---- one code object ----------------------------------------------------------------------------------------
kernels_total=0
fails_total=0
objects=0
skipped=0

check_file() {
    local f=$1 name
    name=$(basename -- "$f")
    objects=$((objects + 1))
    say ''
    say "-- $name"

    if ! "$objdump" -t "$f" > "$tmp/sym" 2> "$tmp/err"; then
        say "   FAIL $name: not a readable ELF64 code object (clang bundle or truncated file): $(head -n 1 "$tmp/err")"
        fails_total=$((fails_total + 1))
        return
    fi
    if ((md_flag == 1)); then
        "$objdump" --amdhsa-code-object-metadata "$f" > "$tmp/meta" 2> "$tmp/err" || {
            say "   FAIL $name: metadata unavailable ($(head -n 1 "$tmp/err"))"
            fails_total=$((fails_total + 1))
            return
        }
    else
        "$readobj" --notes "$f" > "$tmp/meta" 2> "$tmp/err" || {
            say "   FAIL $name: metadata unavailable ($(head -n 1 "$tmp/err"))"
            fails_total=$((fails_total + 1))
            return
        }
    fi
    if ! "$objdump" -d --no-show-raw-insn "$f" > "$tmp/dis" 2> "$tmp/err"; then
        say "   FAIL $name: disassembly failed ($(head -n 1 "$tmp/err"))"
        fails_total=$((fails_total + 1))
        return
    fi

    awk -f "$tmp/awk_meta" "$tmp/meta" > "$tmp/k_meta"
    awk -f "$tmp/awk_sym" "$tmp/sym" > "$tmp/k_sym"
    awk -f "$tmp/awk_dis" "$tmp/dis" > "$tmp/k_dis"
    awk -v maxvgpr="$kMaxVgpr" -v maxtext="$kMaxText" -v counts="$tmp/counts" \
        -v symf="$tmp/k_sym" -v disf="$tmp/k_dis" \
        -f "$tmp/awk_join" "$tmp/k_meta" "$tmp/k_sym" "$tmp/k_dis" > "$tmp/table"

    if [[ ! -s $tmp/table ]]; then
        say "   FAIL $name: no amdhsa.kernels metadata, nothing to gate"
        fails_total=$((fails_total + 1))
        return
    fi
    cat "$tmp/table"
    local fails kern
    read -r fails kern < "$tmp/counts"
    fails_total=$((fails_total + fails))
    kernels_total=$((kernels_total + kern))

    # The repo's own gates: they add the kernel classification of ops/kernels/hsaco_gates.txt and a
    # instruction-boundary LDS decode, so their verdict is folded in whenever the binaries exist.
    local tool out rc
    for tool in "$gate_bin" "$isa_bin"; do
        [[ -n $tool ]] || continue
        rc=0
        out=$("$tool" "$f" 2>&1) || rc=$?
        if ((rc == 0)); then
            say "   PASS $(basename -- "$tool") (repo gate): ${out//$'\n'/ | }"
        else
            say "   FAIL $(basename -- "$tool") (repo gate): ${out//$'\n'/ | }"
            fails_total=$((fails_total + 1))
        fi
    done
}

say '== EQ1/EQ3 gate (gfx906 code objects, offline)'
say "   repository     : $root"
say "   code objects   : $dir ($dir_how)"
say "   metadata       : $md_how"
say "   symbols/ISA    : $objdump"
if [[ -n $gate_bin || -n $isa_bin ]]; then
    say "   repo gates     : ${gate_bin:-none} ${isa_bin:-none}"
else
    say '   repo gates     : not built here (the objdump parse below is then the whole gate)'
fi

shopt -s nullglob
for pattern in 'vj_universal_vm*.hsaco' 'vj_vm_spec_ops.hsaco'; do
    # nullglob drops an unmatched wildcard, but a pattern without a metacharacter is never globbed at all, so the
    # existing-file test has to run per candidate.
    matches=()
    for f in "$dir"/$pattern; do [[ -f $f ]] && matches+=("$f"); done
    if ((${#matches[@]} == 0)); then
        say ''
        say "   SKIP $pattern: no such code object in $dir"
        skipped=$((skipped + 1))
        continue
    fi
    for f in "${matches[@]}"; do check_file "$f"; done
done
shopt -u nullglob

if ((objects == 0)); then
    say ''
    say 'EQ1/EQ3 GATE: FAIL (proved nothing: no vj_universal_vm*.hsaco and no vj_vm_spec_ops.hsaco were found,'
    say "                  so not one ISA rule was checked - build the VM code objects or point this gate at a"
    say '                  directory that holds them)'
    exit 1
fi

# ---- release hygiene, folded into the same verdict ----------------------------------------------------------
say ''
say '== privacy audit'
privacy_rc=0
privacy_out=$(cd -- "$root" && ./tools/privacy_audit.sh 2>&1) || privacy_rc=$?
printf '%s\n' "$privacy_out" | tail -n 2
((privacy_rc == 0)) || say "   FAIL tools/privacy_audit.sh exited $privacy_rc"

say ''
say '== summary'
say "   code objects : $objects checked, $skipped pattern(s) skipped"
say "   kernels      : $kernels_total checked, $fails_total failed"
say "   privacy      : $([[ $privacy_rc == 0 ]] && echo PASS || echo "FAIL (rc=$privacy_rc)")"

if ((fails_total > 0 || privacy_rc != 0)); then
    say 'EQ1/EQ3 GATE: FAIL'
    exit 1
fi
say 'EQ1/EQ3 GATE: PASS'
exit 0
