savedcmd_gpuq_noreset.mod := printf '%s\n'   gpuq_noreset.o | awk '!x[$$0]++ { print("./"$$0) }' > gpuq_noreset.mod
