set -eu
gpuq explain --cards 0,1,2
gpuq run --cards 0,1,2 --power-cap 175 --max-sec 299 --wait 30 --purpose nano-ten --desc "Check whether faster projections preserve all ten long chats and improve verified decode speed." -- bash test.sh "$1.jsonl" fast > "$1.log" 2>&1
