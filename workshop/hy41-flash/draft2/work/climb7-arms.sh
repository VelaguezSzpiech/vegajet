# arms.sh   arms of the card test of @downrt, to be sourced behind the variables of draft2/work/climb6-run.sh (H, KO, C, M, F, E). One load; base = last arm of climb61.
# Base (weights row by row), candidate twice (tiles), base again: the down weights are read again in the other order twice, 9.5 s each (MEASURED for down64 in raw6 and later).
B7=$H+engram3@card@lines@site3$KO@trips2@soon@spec8hsjkw@copy@ram@first8@keep@ring5
N7=$H+downsl+engram3@card@lines@site5$KO@trips2@soon@spec8hsjkw@copy@ram@first8@keep@ring5@downrt
K7=${B7/@keep/}   # base without the kept lists: decides about @keep
A7=$C@site4@k4$M$F$E,$B7,$K7,$N7,$N7,$K7,$B7
