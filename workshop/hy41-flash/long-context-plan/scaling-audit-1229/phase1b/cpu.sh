set -eu
export TMPDIR="$PWD/cpu"
g++ -std=c++20 -Isource -Isource/include -o room room.cpp
cd source
python3 -B /srv/dev/projects/vj-hy41-cert-1229/tools/hy41/slots/cpu_bounded.py . ../cpu
sed -i 's/(unsigned long long)slots::expected_taken(c)/(unsigned long long)raw_taken(c)/' ../cpu/cpu_room.cpp
g++ -std=c++20 -O1 -ffunction-sections -fdata-sections -I. -I../../build/cmake/generated -Iinclude -I/usr/include/libdrm -DHY41_WITH_PROMPT -DVJ_CPU_STANDIN ../cpu/{cpu_room,cpu_prompt}.cpp core/gguf_reader.cpp /srv/dev/projects/hy41-flash/draft/work/standin/fake_kfd.cpp -Wl,--gc-sections -lpthread -o ../cpu/room
cd ..
python3 -B check_room.py > cpu/result.txt
tail -1 cpu/result.txt
