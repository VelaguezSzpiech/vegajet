# relay_args MODDIR: arguments of the one card load of the relay, the same for dry run, replay and cards. 64 rows, 768 tokens = 12 batches a pass, whole/relay forwards, relay/whole backwards, twice.
relay_args() { local M=/srv/ai/work/hy4.1-flash-iq3_s-xylolabs/Hy4.1-flash-IQ3_S
  A=(--model $M-00001-of-00002.gguf --table $M-00002-of-00002.gguf --mod $1 --context 2048 --batch 64 --allow-large-batch --decode-after 1 --with-relay --repeat 4 --pause 1 --budget 100 --case long:/srv/dev/projects/hy41-flash/prefill/work/long768.i32); }
