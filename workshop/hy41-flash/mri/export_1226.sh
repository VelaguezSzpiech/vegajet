#!/bin/bash
# export_1226.sh OUTDIR   Both exports of 2026-12-26: build inputs, pages, tables, pictures, one zip. No cards.
set -e; cd "$(dirname "$(readlink -f "$0")")"; O=$(readlink -f "$1"); S=$HOME/.agents/skills/mri-export/scripts/mri_export.py
python3 -B build_1226.py
for d in decode prefill; do (cd $d-1226; python3 -B $S config.json > export.log); done
python3 - <<'P'
def sub(f,L):
    s=open(f).read()
    for a,b in L: assert s.count(a)==1,(f,a,s.count(a)); s=s.replace(a,b)
    open(f,'w').write(s)
both=[("Before and after tonight's gains",'Before and after')]
sub('decode-1226/mri.html',both+[('Every speed measured since this afternoon','Every speed measured, 25 and 26 December')])
sub('prefill-1226/mri.html',both+[('<title>Where one token\'s time goes','<title>Where a prompt token\'s time goes'),("</span>: where one token's time goes","</span>: where a prompt token's time goes"),("D.model+': where one token goes'","D.model+': where a prompt token goes'"),
 ('One decode step','One prefill batch') if False else ('Measured per-kernel timeline (MRI) of one decode step','Measured per-kernel timeline (MRI) of prefill'),
 ('Time per part, against the memory floor','Time per part, against the floor'),
 ('One token, plain decoding. The light part is the least time the weights need at the best memory speed of a card. The dark part is everything above it: that is where speed can come from. For the output matrix (head), Engram and layer 0 no floor is worked out here, so their bars are all dark although they read weights too.','One prompt token out of a batch of 128. The light part is the least time the sums, the memory or the link between the cards need. The dark part is everything above it.'),
 ('memory floor (derived)','floor (derived)'),
 ('Raw stamps, so each launch includes about 1.5 to 2 µs for measuring. The exchange before attention runs twice in layers 1, 11, 21 and 31 (tap a cell to see the count).','µs a token; times 128 gives the launch.'),
 ('µs with stamps on each card, in running order.','µs a token on each card, in running order.')])
P
B=$(command -v chromium google-chrome 2>/dev/null | head -1 || true); [ -n "$B" ] || B=/opt/helium/chrome
for d in decode prefill; do t=$(mktemp -d); timeout 60 "$B" --headless --disable-gpu --user-data-dir="$t" --window-size=1100,6400 --screenshot="$O/$d.png" "file://$PWD/$d-1226/mri.html" >/dev/null 2>&1 || true; rm -rf "$t"; done
cp decode-1226/mri.html "$O/hy41-mri-decode.html"; cp prefill-1226/mri.html "$O/hy41-mri-prefill.html"
