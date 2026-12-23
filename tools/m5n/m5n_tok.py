#!/usr/bin/env python3
"""Tekken v15 (tekken.json) tokenizer and the NemoChonk single-turn chat template, stdlib only.
Token id = special rank (0..999), or 1000 + mergeable rank."""
import base64
import json
import re
import sys
import unicodedata

# The tekken.json pattern, transcribed over one class letter per character (stdlib re has no \p{..}):
# U = Lu/Lt, l = Ll, m = Lm/Lo, M = mark, N = number, p = ' ', n = \r\n, s = other space, x = '/', o = rest.
_PAT = re.compile(
    r"[^nUlmN]?[UmM]*[lmM]+|[^nUlmN]?[UmM]+[lmM]*|N{1,3}(?=(?:NNN)*(?!N))|N{1,2}|p?[^psnUlmN]+[nx]*"
    r"|[psn]*n+|[psn]+(?![^psn])|[psn]+")


def _cls(ch):
    if ch in "\r\n":
        return "n"
    if ch == " ":
        return "p"
    if ch == "/":
        return "x"
    cat = unicodedata.category(ch)
    if cat in ("Lu", "Lt"):
        return "U"
    if cat == "Ll":
        return "l"
    if cat in ("Lm", "Lo"):
        return "m"
    if cat[0] == "M":
        return "M"
    if cat[0] == "N":
        return "N"
    if ch.isspace() and ch not in "\x1c\x1d\x1e\x1f":
        return "s"
    return "o"


class Tekken:
    def __init__(self, path):
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        nspec = d["config"]["default_num_special_tokens"]
        self.special = {t["token_str"]: t["rank"] for t in d["special_tokens"]}
        self.ranks = {base64.b64decode(t["token_bytes"]): t["rank"] + nspec for t in d["vocab"]}
        self.by_id = {v: k for k, v in self.ranks.items()}
        self.by_id.update({v: k.encode() for k, v in self.special.items()})
        self.bos, self.eos = self.special["<s>"], self.special["</s>"]

    def _bpe(self, piece):
        if piece in self.ranks:
            return [self.ranks[piece]]
        parts = [piece[i:i + 1] for i in range(len(piece))]
        while len(parts) > 1:
            best, at = None, -1
            for i in range(len(parts) - 1):
                r = self.ranks.get(parts[i] + parts[i + 1])
                if r is not None and (best is None or r < best):
                    best, at = r, i
            if best is None:
                break
            parts[at:at + 2] = [parts[at] + parts[at + 1]]
        return [self.ranks[p] for p in parts]

    def encode(self, text):
        classes = "".join(map(_cls, text))
        ids = []
        for m in _PAT.finditer(classes):
            ids += self._bpe(text[m.start():m.end()].encode("utf-8"))
        return ids

    def decode(self, ids):
        return b"".join(self.by_id.get(i, b"") for i in ids).decode("utf-8", "replace")

    def encode_chat(self, user, system=None, effort="high"):
        s = self.special
        ids = [self.bos]
        if system:
            ids += [s["[SYSTEM_PROMPT]"]] + self.encode(system) + [s["[/SYSTEM_PROMPT]"]]
        ids += [s["[MODEL_SETTINGS]"]] + self.encode(json.dumps({"reasoning_effort": effort})) + [s["[/MODEL_SETTINGS]"]]
        ids += [s["[INST]"]] + self.encode(user) + [s["[/INST]"]]
        return ids


if __name__ == "__main__":
    t = Tekken(sys.argv[1])
    ids = t.encode(sys.argv[2])
    print(ids, [t.decode([i]) for i in ids], repr(t.decode(ids)))
