set -eu
for d in text fit-code fit-prose test-code test-prose; do
 test -s survey-in/$d.in || bash py14 ../src/tools/ram_survey_inputs.py $MNT/e/models-test/deepseek-v4.1-flash-1214/tokenizer.json $MNT/ai-active/models-engram/deepseek-v4.1-flash-1214 survey-in "$d"
done
cmp survey-in/text.in real20.in
nice -n19 ./t1-survey --dry /srv/ai/work/*iq1m/*00001-of*.gguf h275.place ../../main/work/kv/hs survey-in newdir survey
