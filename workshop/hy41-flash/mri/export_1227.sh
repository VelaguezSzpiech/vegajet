#!/bin/bash
# export_1227.sh OUTDIR [LOG]   three pages, tables, pictures and one zip of 2026-12-27. No cards.
set -e; cd "$(dirname "$(readlink -f "$0")")"; O=$(readlink -f "$1"); L=$(readlink -f "${2:-../prod/work/cards/mri-2.log}"); S=$HOME/.agents/skills/mri-export/scripts/mri_export.py; python3 -B pages_1227.py "$L"
for d in decode-short decode-long reading; do (cd 1227/$d; python3 -B $S config.json > export.log; head -1 export.log); done
python3 - <<'P'
def sub(f,Ls):
    s=open(f).read()
    for a,b in Ls: assert s.count(a)==1,(f,a,s.count(a)); s=s.replace(a,b)
    open(f,'w').write(s)
both=[("Before and after tonight's gains",'Before and after')]
for d in ('decode-short','decode-long'): sub(f'1227/{d}/mri.html',both+[('Every speed measured since this afternoon','Every speed of the release test')])
sub('1227/reading/mri.html',both+[('<title>Where one token\'s time goes','<title>Where a prompt word\'s time goes'),("</span>: where one token's time goes","</span>: where a prompt word's time goes"),("D.model+': where one token goes'","D.model+': where a prompt word goes'"),('Measured per-kernel timeline (MRI) of one decode step','Measured per-kernel timeline (MRI) of reading'),('Time per part, against the memory floor','Time per part, against the floor'),
 ('One token, plain decoding. The light part is the least time the weights need at the best memory speed of a card. The dark part is everything above it: that is where speed can come from. For the output matrix (head), Engram and layer 0 no floor is worked out here, so their bars are all dark although they read weights too.','One prompt word out of a batch of 64. The light part is the least time for sums, memory or the link, worked out on 26 Dec for 128 words at once; for 64 the true floor is the same or higher. The search parts have no floor worked out, so their bars are all dark.'),
 ('memory floor (derived)','floor (derived)'),('Raw stamps, so each launch includes about 1.5 to 2 µs for measuring. The exchange before attention runs twice in layers 1, 11, 21 and 31 (tap a cell to see the count).','µs a word; times 64 gives the launch.'),('µs with stamps on each card, in running order.','µs a word on each card, in running order.')])
P
B=$(command -v chromium google-chrome 2>/dev/null | head -1 || true); [ -n "$B" ] || B=/opt/helium/chrome
for d in decode-short decode-long reading; do (t=$(mktemp -d); timeout 60 "$B" --headless --disable-gpu --user-data-dir="$t" --window-size=1100,6400 --screenshot="$O/$d.png" "file://$PWD/1227/$d/mri.html" >/dev/null 2>&1 || true; rm -rf "$t"; cp 1227/$d/mri.html "$O/hy41-mri-$d.html") & done; wait
gzip -c "$L" > 1227/raw-log.gz; rm -f "$O/mri-data.zip"; (cd 1227; python3 - "$O/mri-data.zip" <<'P'
import sys,os,zipfile
with zipfile.ZipFile(sys.argv[1],'w',zipfile.ZIP_DEFLATED) as z:
    for r,_,F in os.walk('.'):
        for f in F: z.write(os.path.join(r,f))
P
); ls -la "$O"/hy41-mri-*.html "$O/mri-data.zip" "$O"/{decode-short,decode-long,reading}.png
