#!/usr/bin/env bash
# Flint Q4 single-card reference on xxDoman v5 control stack.
# GPU1 excluded via HIP_VISIBLE_DEVICES=0. Correctness smoke before benchmark.
set -u
ROOT=$HOME/local-ai
OUT=$ROOT/run/flint-59afbb/single-card-ref
mkdir -p $OUT
MODEL=$MNT/h/ai-runtime-work-59afbb/flint-models/flint-UD-Q4_K_XL.gguf
EXPECT_SHA=63c2ecc461ca545134b670c660e76fa20f47240f8d39b6510bfd21c4dd6e072f
# checksum gate
actual=$(sha256sum "$MODEL" | awk '{print $1}')
[ "$actual" = "$EXPECT_SHA" ] || { echo "CHECKSUM MISMATCH: $actual" | tee -a $OUT/summary.txt; exit 1; }
echo "checksum OK $actual" | tee -a $OUT/summary.txt

sudo docker run -d --name flint-ref-37e5de \
  --device=/dev/kfd --device=/dev/dri --group-add 992 --group-add 44 \
  -v $MNT/h/ai-runtime-work-59afbb/flint-models:/models:ro \
  -p 127.0.0.1:8011:8080 \
  -e HSA_OVERRIDE_GFX_VERSION=9.0.6 \
  -e HIP_VISIBLE_DEVICES=0 -e ROCR_VISIBLE_DEVICES=0 \
  --entrypoint /app/llama-server \
  xxdoman/llama-mi50-rocm7.2:v5 \
  -m $AI_MODELS/flint-UD-Q4_K_XL.gguf -ngl 99 -c 32768 -np 1 -fa on \
  --jinja --reasoning off --alias flint --temp 1.0 --top-p 0.95 --top-k 20 \
  --host 0.0.0.0 --port 8080 > $OUT/docker-run.log 2>&1 || { echo "docker run failed" | tee -a $OUT/summary.txt; exit 1; }

# wait for health
ok=0
for i in $(seq 1 240); do
  curl -s http://127.0.0.1:8011/health 2>/dev/null | grep -q '"ok"' && { ok=1; break; }
  sleep 5
done
[ $ok = 1 ] || { echo "SERVER FAILED TO START" | tee -a $OUT/summary.txt; sudo docker logs flint-ref-37e5de > $OUT/server-fail.log 2>&1; sudo docker rm -f flint-ref-37e5de >/dev/null 2>&1; exit 1; }
echo "server up" | tee -a $OUT/summary.txt
# offload verification: all 49 layers on GPU0, none on GPU1
sudo docker logs flint-ref-37e5de 2>&1 | grep -E 'offloaded|layers' | tail -3 | tee -a $OUT/summary.txt
echo "FLINT_REF_UP" | tee -a $OUT/summary.txt
