# walk8-arms.sh   arms of the card test of @walk8, to be sourced behind the variables of draft2/work/climb7-run.sh (H, KO). One load: base, walk8, walk8, base, without stamps.
# DT=1: on top of the tiles for expert down (@downrt), if climb71 keeps them; else on the base of climb71. @keep as climb71 decides (KEEP= leaves it out).
KP=${KEEP-@keep}; D8=$H; X8=@site3; R8=; [ -z "$DT" ] || { D8=$H+downsl; X8=@site5; R8=@downrt; }
B8=$D8+engram3@card@lines$X8$KO@trips2@soon@spec8hsjkw@copy@ram@first8$KP@ring5$R8
W8=${B8/@walk/@walk8}
A8=$C@site4@k4$M$F$E,$B8,$W8,$W8,$B8
# ALL=1 (CPU replay only): both bases in one load
[ -z "$ALL" ] || { B9=${B8/+engram3/+downsl+engram3}; B9=${B9/@site3/@site5}@downrt; A8=$C@site4@k4$M$F$E,$B8,$W8,$B9,${B9/@walk/@walk8},$W8,$B8; }
