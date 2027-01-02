set -euo pipefail
W=(/srv/ai/work/*iq1m)
E=$MNT/ai-active/models-engram/deepseek-v4.1-flash-1214
for i in base 1 2 3; do
  args=()
  if [[ $i != base ]]; then args=(--noise-seed "$i"); fi
  for l in {0..15}; do
    d=real20/$i
    [[ -e $d/l40.pt ]] && break
    mkdir -p "$d"
    bash py14 ../src/tools/ram_t1.py "$W" decode.so "$E" "$d" --layers 6 "${args[@]}" >"$d/$l.log" 2>&1
  done
  test -s "$d/l40.pt"
done
