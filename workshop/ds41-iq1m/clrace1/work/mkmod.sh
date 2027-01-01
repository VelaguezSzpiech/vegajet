#!/bin/bash
# mkmod.sh NAME: kernel folder = clmega m15 + the two new files
cd "$(dirname "$0")"; d=mod/$1; [ -e $d ] && { echo exists; exit 1; }; cp -a ../../clmega/work/mod/m15 $d
cp ch/oaob.hsaco $d/vj_ds41_iq1m_dense_r64_oaob.hsaco; cp qs/q.hsaco $d/vj_ds41_iq1m_dense_r64_qshare.hsaco
cd $d; for f in vj_ds41_iq1m_dense_r64_oaob.hsaco vj_ds41_iq1m_dense_r64_qshare.hsaco; do echo "$(sha256sum $f | cut -d' ' -f1) $(stat -c%s $f) $f" >> SHA256SUMS; done
awk '{print $1"  "$3}' SHA256SUMS | sha256sum -c --quiet && echo ok
