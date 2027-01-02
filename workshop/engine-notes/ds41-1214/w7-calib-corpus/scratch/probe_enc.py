import sys, json
sys.path.insert(0, "/srv/dev-bulk/builds/vj-ds41-1214/w7-calib-corpus/ref/encoding_ds41_1214")
import encoding as E
from tokenizers import Tokenizer
tok = Tokenizer.from_file("$MNT/e/models-test/deepseek-v4.1-flash-1214/tokenizer.json")
class W: backend_tokenizer = tok
msgs = [
 {"role":"system","content":"You are a helpful assistant."},
 {"role":"user","content":"What is 2+2?"},
 {"role":"assistant","content":"4.","reasoning_content":"Simple arithmetic."},
 {"role":"user","content":"Weather in Paris?"},
 {"role":"assistant","content":"","tool_calls":[{"type":"function","function":{"name":"get_weather","arguments":json.dumps({"city":"Paris"})}}]},
 {"role":"tool","tool_call_id":"c1","content":json.dumps({"temp_c":21})},
 {"role":"assistant","content":"It is 21 C in Paris."},
]
tools=[{"type":"function","function":{"name":"get_weather","description":"Get weather","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}]
msgs[0]["tools"]=tools
for mode in ["thinking","chat"]:
    try:
        p = E.encode_messages(msgs, thinking_mode=mode, reasoning_effort=None)
        ids = E.tokenize_prompt(p, W())
        print(mode, len(ids), ids[:6], max(ids))
    except Exception as e:
        print(mode, "ERR", type(e).__name__, e)
print(repr(E.encode_messages(msgs[:2], thinking_mode="chat"))[:400])
p = E.encode_messages(msgs, thinking_mode="chat")
print(p[-900:])
print({s:tok.token_to_id(s) for s in ["<｜User｜>","<｜Assistant｜>","<｜begin▁of▁sentence｜>","<think>","</think>"]})
