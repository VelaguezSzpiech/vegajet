# Writes engram_hash_params.json (multipliers via numpy default_rng exactly as ref_model.EngramHash, primes, offsets, token map)
import json, numpy as np, sys
ck = sys.argv[1]; out = sys.argv[2]
a = json.load(open(ck + "/inference_config.json"))
primes = json.load(open(ck + "/config.json"))["tiny_model_args"]["engram_primes"]
tm = json.load(open(ck + "/engram_token_map.json"))
tm = tm["token_map"] if isinstance(tm, dict) and "token_map" in tm else tm
flat = [p for g in [primes] for layer in g for p in layer]
offs = [int(x) for x in np.cumsum([0, *flat[:-1]])]
V = a["engram_compressed_vocab_size"]; ng = a["engram_max_ngram_size"]
bound = max(1, (np.iinfo(np.int64).max // V) // 2)
mult = [int(x) for x in np.random.default_rng(10007 * a["engram_layer_ids"][0]).integers(0, bound, size=(ng,), dtype=np.int64) * 2 + 1]
json.dump({"primes": primes, "offsets": offs, "mult": mult, "token_map": tm, "pad_id": a["engram_pad_id"]}, open(out, "w"))
print("ok", len(tm), mult, offs)
