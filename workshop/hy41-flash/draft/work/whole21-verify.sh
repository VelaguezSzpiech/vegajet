cd /srv/dev/projects/hy41-flash/draft/work; b=/srv/dev-bulk/builds/hy41/draft
for c in 0 1; do n=short; [ $c = 1 ] && n=long; for a in 0 1 2 3 4 5 6; do r=3; [ $a = 0 ] && r=7
echo "case $c arm $a: $(../../light.sh timeout 100 python3 ../src/tools/hy41_draft_verify.py --case $b/cases/$n.dfin --ref $b/cases/$n.dfref --dump $b/dumps/whole21/c${c}_a$a.bin --slots 3 --rows $r 2>&1 | tail -n 1)"; done; done; echo VERIFYDONE
