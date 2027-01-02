# SPDX-License-Identifier: AGPL-3.0-only
"""Isolated T04 candidate for the existing HY41 bearer-ticket template cache."""
from array import array
from dataclasses import dataclass
import json
import secrets
from sys import getsizeof
from hy41_text import TemplateTokenCache


class Principal:
    """An opaque, process-local capability allocated by a trusted serving boundary."""
    __slots__=()


@dataclass(frozen=True,slots=True)
class Prefix:
    template: bytes
    schema: bytes
    text: str
    system_end: int
    system_count: int
    packed: bytes

    def size(self,key):
        return sum(map(getsizeof,(self,self.template,self.schema,self.text,self.system_end,
                                   self.system_count,self.packed,key)))


class Prepared:
    """Only admission publishes a prefix. A rejected request leaves no retained state."""
    __slots__=('ids','reused','_cache','_change','_closed')

    def __init__(self,cache,ids,reused=0,change=None):
        self._cache=cache
        self._change=change
        self._closed=False
        self.ids=ids
        self.reused=reused

    def finish(self,*,admit):
        if type(admit) is not bool:
            raise TypeError('admission must be explicit')
        with self._cache.lock:
            if self._closed:
                raise RuntimeError('already completed')
            self._closed=True
            change,self._change=self._change,None
            if admit and change is not None:
                return self._cache._publish(*change)
            return None


class ContinuationCache(TemplateTokenCache):
    """Reuse complete rendered turns at an atomic delimiter.

    Construct a separate bounded partition for each authenticated principal.
    The principal is a server-side object reference. Neither an HTTP header,
    a bearer ticket nor cache_session can establish the principal. With no
    trusted identity every request is fully tokenized without reuse.

    Equal template, ordered schema and rendered text are mandatory. The cap
    covers retained entries. Mapping metadata and temporary request storage
    are reported separately. Uncached tails are always fully tokenized.
    """
    def __init__(self,tokenizer,*,principal,max_entries=64,max_bytes=2<<20,window_chars=131072):
        if type(principal) is not Principal:
            raise TypeError('expected a server-owned principal')
        if any(type(n) is not int or n<1 for n in (window_chars,max_bytes,max_entries)):
            raise ValueError('invalid prefix bounds')
        super().__init__(tokenizer,max_entries,max_bytes)
        self._principal=principal
        self.window_chars=window_chars

    def encode(self,text,template_id,tools,key=None,*,principal=None):
        """Replay convenience for prompts already admitted by the caller."""
        pending=self.prepare(text,template_id,tools,key,principal=principal)
        return pending.ids,pending.finish(admit=True),pending.reused

    def prepare(self,text,template_id,tools,key=None,*,principal=None):
        tok=self.tokenizer
        end=text.find(self.END,0,self.MAX_CHARS)
        if principal is not self._principal or not self.safe_cut or not text.startswith(self.START) or end<0:
            return Prepared(self,tok.encode(text))
        system=end+len(self.END)
        # A special containing another '<' or an early '>' disables safe_cut.
        # The split can therefore never cut a longer special or a BPE span.
        last=text.rfind(self.END,system,min(len(text),self.window_chars))
        cut=system if last<0 else last+len(self.END)
        schema=json.dumps(tools,ensure_ascii=False,allow_nan=False,separators=(',',':')).encode('utf-8')
        old=None
        if key is not None and type(key) is str and len(key)==43:
            with self.lock:
                found=self.entries.get(key)
            if (found is not None and found.template==template_id and found.schema==schema and
                found.system_end==system and text.startswith(found.text[:system])):
                old=found
        if old is None:
            ids=tok.encode(text[:system])
            system_count=len(ids)
            used=0
            start=system
        else:
            whole=cut>=len(old.text) and text.startswith(old.text)
            start=len(old.text) if whole else system
            previous=memoryview(old.packed).cast('I')
            ids=list(previous if whole else previous[:old.system_count])
            system_count=old.system_count
            used=len(ids)
        if cut>start:
            ids.extend(tok.encode(text[start:cut]))
        if old is not None and whole and cut==start:
            ids.extend(tok.encode(text[cut:]))
            return Prepared(self,ids,used,(key,key,old,old))
        ticket=key if old is not None else secrets.token_urlsafe(32)
        entry=Prefix(template_id,schema,text[:cut],system,system_count,array('I',ids).tobytes())
        if entry.size(ticket)>self.max_bytes and cut>system:
            entry=Prefix(template_id,schema,text[:system],system,system_count,
                         array('I',ids[:system_count]).tobytes())
        ids.extend(tok.encode(text[cut:]))
        change=None if entry.size(ticket)>self.max_bytes else (ticket,key,old,entry)
        return Prepared(self,ids,used,change)

    def _publish(self,ticket,key,old,entry):
        # Called only by Prepared.finish under the partition lock.
        if old is not None:
            if self.entries.get(key) is not old:
                # The IDs remain exact, but a stale reader may not reissue a
                # bearer for an entry that was evicted or replaced.
                return None
            if entry is old:
                self.entries.move_to_end(key)
                return key
            self.entries.pop(key)
            self.bytes-=old.size(key)
        else:
            while ticket in self.entries or key==ticket:
                ticket=secrets.token_urlsafe(32)
        size=entry.size(ticket)
        while len(self.entries)>=self.max_entries or self.bytes+size>self.max_bytes:
            previous,removed=self.entries.popitem(last=False)
            self.bytes-=removed.size(previous)
        self.entries[ticket]=entry
        self.bytes+=size
        return ticket

    def usage(self):
        with self.lock:
            return dict(entries=len(self.entries),payload=self.bytes,mapping=getsizeof(self.entries))
