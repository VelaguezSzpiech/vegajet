#!/bin/bash
export RUNS=$'64 arms --arm-list whole,sites_v1,savings,tiles16\n64 arms --arm-list whole,values,dense,latents\n64 arms --arm-list whole,dense,all64\n64 tool --latents\n64 de --latents\n64 tool --dense\n128 arms --arm-list whole,latents'
exec ./vengine.sh replay
