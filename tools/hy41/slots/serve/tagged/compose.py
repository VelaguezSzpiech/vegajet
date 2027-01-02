#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Make a reversible, isolated increment on the frozen private v1 build."""
import difflib
import hashlib
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
SLOTS = 'tools/hy41/slots/'
WIRE = SLOTS + 'stream_wire.hpp'
SERVICE = SLOTS + 'serve/stream_service.hpp'
TAGS = SLOTS + 'serve/stream_tags.hpp'
PINS = {WIRE: '63a948ef9a8c2c0fde6bd44ae94ba0b67ba7f1659b4ee578426d6c82d9b7093a',
        SERVICE: 'f6e55206acdd237e9ea791eab3508080f4a53d8a6184eb8ee4be48bd2b48134d'}


def emit(base):
    src = base / 'source'
    old = {}
    for name, pin in PINS.items():
        raw = (src / name).read_bytes()
        if hashlib.sha256(raw).hexdigest() != pin:
            raise ValueError(f'wrong v1 file {name}')
        old[name] = raw.decode()
    if (src / TAGS).exists():
        raise ValueError('private increment already present')
    new = old.copy()
    new[TAGS] = (HERE / 'stream_tags.hpp').read_text()

    def change(path, before, after):
        if new[path].count(before) != 1:
            raise ValueError((path, before))
        new[path] = new[path].replace(before, after)

    change(WIRE, '#include "stream.hpp"', '#include "stream.hpp"\n#include "serve/stream_tags.hpp"')
    change(WIRE, '    std::string input_;', '    StreamTags tags_;\n    std::string input_;')
    change(WIRE, '    static void command(', '    void command(')
    change(WIRE, '        const auto kind=part(line);', '''        const auto tag=StreamTags::peel(line);
        const auto kind=part(line);''')
    change(WIRE, '        if (kind=="STOP") { owner.cancel(number<uint64_t>(line)); return; }',
           '''        if (kind=="STOP") {
            const auto id=number<uint64_t>(line);
            if (owner.cancel(id)) tags_.cancel(id,tag);
            return;
        }''')
    change(WIRE, '        owner.enqueue(std::move(q));',
           '        tags_.admit(q.id,tag);\n        owner.enqueue(std::move(q));')
    change(WIRE, 'if (++messages>=32)', 'if (++messages>=StreamTags::poll_limit)')
    change(WIRE, '    void send(const std::string& line) const {',
           '''    void retire(uint64_t id) { tags_.retire(id); }
    bool idle() const { return tags_.idle(); }
    void send(const std::string& line) const {''')
    change(WIRE, r"        const auto frame=line+'\n';", r'''        std::string_view data=line;
        const auto kind=part(data);
        std::string tail;
        if (kind!="READY") {
            if (kind!="READ" && kind!="START" && kind!="TOK" && kind!="END")
                throw std::logic_error("unexpected private response");
            const auto id=number<uint64_t>(part(data));
            tail=tags_.suffix(id,kind=="END" && data.starts_with("cancelled "));
        }
        const auto frame=line+tail+'\n';
        if (frame.size()>512) throw std::logic_error("private response exceeds atomic size");''')
    change(SERVICE, '        say("END "+dec(id)+" "+reason+" "+dec(rounds)+" 0 0 "+ms(last-first));',
           '''        say("END "+dec(id)+" "+reason+" "+dec(rounds)+" 0 0 "+ms(last-first));
        pipe_.retire(id);''')
    change(SERVICE, 'need(!open_ && tracks_.empty() && !owner_.pending(),',
           'need(!open_ && pipe_.idle() && tracks_.empty() && !owner_.pending(),')
    for name, body in new.items():
        sys.stdout.writelines(difflib.unified_diff(
            old.get(name, '').splitlines(True), body.splitlines(True),
            fromfile='a/'+name if name in old else '/dev/null', tofile='b/'+name))


if __name__ == '__main__':
    emit(Path(sys.argv[1]))
