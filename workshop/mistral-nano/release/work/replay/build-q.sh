set -eu
bash q/tools/q4/build_serve.sh "$PWD/qb"
rocm=/srv/dev/opt/therock-7.12
nice -n 19 "$rocm/lib/llvm/bin/clang++" -O2 -std=c++20 -Wall -Wextra -Wno-unused-function -Iq -I"$rocm/include" q/tools/q4/vj_q4_engine.cpp q/core/gguf_reader.cpp -o qb/vj_q4_engine -L"$rocm/lib" -lhsa-runtime64 -pthread -Wl,-rpath,"$rocm/lib"
