# climb8-arms.sh   to be sourced behind the variables of draft2/work/climb7-run.sh (H, KO). One load, no stamps, no reload of weights (all arms +downsl @downrt).
# --code-list one-base,k-attn,k-en3,k-walk,k-en3-rt,k-exp,k-one: @site5 = today, @site6 = tails of the expert part, @site7 = @site6 and the one-row lines of the plain step
N8=$H+downsl+engram3@card@lines@site5$KO@trips2@soon@spec8hsjkw@copy@ram@first8@keep@ring5@downrt
S8=${N8/@site5/@site6}; W8=${S8/@walk/@walk8}; O8=${W8/@site6/@site7}@oneplain
A8=${ONLY:-$N8,$S8,$W8,$O8,$O8,$W8,$S8,$N8}
