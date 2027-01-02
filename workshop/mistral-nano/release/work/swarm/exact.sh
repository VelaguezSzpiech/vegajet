set -eu
gpuq verify
exec ./vj_m5n_engine --gguf /srv/ai/work/m5n-scratch/synth6b.gguf --layers 6 --devices 0,1,2 --lanes 8 --shortlist 262144 --prompt-cache 4096 --prompts ../../../batch/work/real_lanes.jsonl --variants 'raw=;off|mtp=;mtp;1' --variant-dir .
