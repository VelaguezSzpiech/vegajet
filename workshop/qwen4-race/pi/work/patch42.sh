#!/bin/bash
set -eu
piece() {
 local p=$1 d=$2 b=${3:-base}
 diff -U1 --label a/$p --label b/$p draft42/$b/${p##*/} draft42/$d/${p##*/} || [ $? -eq 1 ]
}
patch() {
 piece ops/kernels/q4/vj_q4_$2.hip $1 ${3:-base}
 piece tools/q4/q4_runtime.hpp $1
 piece tests/test_q4_emu.cpp $1 ${4:-base}
}
patch out gemv >out1642.patch
patch hc4 hc_ple >hc442.patch
patch down4 gemv down842 >down442.patch
patch verify lin_attn gdn gdn >verify42.patch
{
 piece ops/kernels/q4/q4_abi.hpp plan
 patch plan moe
} >plan42.patch
{
 piece tools/q4/q4_runtime.hpp host
 piece tools/q4/vj_q4_engine.cpp host
 piece tests/test_q4_emu.cpp host
 diff -u --label /dev/null --label b/tools/q4/q4_draft_inputs.hpp /dev/null draft42/host/q4_draft_inputs.hpp || [ $? -eq 1 ]
} >inputs42.patch
