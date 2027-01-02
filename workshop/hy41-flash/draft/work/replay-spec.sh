#!/bin/bash
# the accept loop on the CPU stand-in: base arm, then @spec with invented answers so that 0 to 3 drafts are accepted
A=ffn+dense+slice+site4+early+screen+q8attn+engram+grids+q8s+units+iq2+beside+lin+split_r2@card@lines@site@ahead@two
cd "$(dirname "$0")"; ARMS=$A,$A@spec GEN=40 SLIDE_K=127 exec ./replay.sh
