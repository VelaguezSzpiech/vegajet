# exp-arms.sh   to be sourced behind walk8-arms.sh with DT=1 and one more file at the END of --code-list: .../decode3/verify/k-en3-rt-exp.txt (= @site6; same engine, same modules as walk8).
# One load, no stamps: base, walk8, walk8 + tails, walk8 + tails, walk8, base. Not replayed on the CPU yet.
[ -n "$DT" ] || { echo "exp-arms.sh needs DT=1" >&2; false; }
X6=${W8/@site5/@site6}; A8=$C@site4@k4$M$F$E,$B8,$W8,$X6,$X6,$W8,$B8
