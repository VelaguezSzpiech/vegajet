# SPDX-License-Identifier: AGPL-3.0-only
"""Cold raw request transport for the optional HY41 private Q8 host.

The native owner alone chooses a free row, performs peer copies, retires each
generation and verifies target logits. A Python job is a mailbox, never a
physical row address. A stale response cannot address a recycled mailbox.
"""
from dataclasses import dataclass, field
import math
import os
import queue
import re
import secrets
import select
import signal
import stat
import subprocess
import sys
import threading
import time

CONTEXT = 262144
VOCAB = 120832
STOPS = (120025, 120000)
BUDGETS = (12, 24, 512, 4096)
FIRST = 100000000000
MAX_OPEN = 12
SEND_TIMEOUT = 120.0
DRAIN_TIMEOUT = 120.0
FRAME_LIMIT = 512


def require(ok, reason):
    if not ok:
        raise RuntimeError(reason)


def number(value, limit, lo=0):
    require(re.fullmatch(r'0|[1-9][0-9]{0,15}', value) is not None, 'invalid integer')
    n = int(value)
    require(lo <= n <= limit, 'integer out of bounds')
    return n


def duration(value):
    require(re.fullmatch(r'(?:0|[1-9][0-9]{0,7})(?:\.[0-9]{1,9})?', value), 'invalid time')
    n = float(value)
    require(math.isfinite(n) and 0 <= n <= 21600000, 'duration outside reservation')
    return n


def eligible(ids, budget):
    return (type(budget) is int and budget in BUDGETS and type(ids) in (tuple, list)
            and 2049 <= len(ids) <= CONTEXT - 4096
            and all(type(t) is int and 0 <= t < VOCAB for t in ids))


@dataclass
class Mailbox:
    key: str
    prompt: int
    budget: int
    # One READ per input tile at most, one TOK per committed row, START,
    # END and an independent poison notification.
    messages: queue.Queue = field(default_factory=lambda: queue.Queue(maxsize=2048 + 4096 + 4))
    progress: int = 0
    elapsed: float = 0
    started: bool = False
    count: int = 0
    eos: bool = False
    complete: bool = False
    stopping: bool = False
    written: int = 0
    stopped: int = 0
    tag: str = field(default_factory=lambda: secrets.token_hex(16), repr=False)
    stop_tag: str = field(default_factory=lambda: secrets.token_hex(16), repr=False)

    def receive(self, words):
        kind = words[0]
        require(not self.complete and words[1] == self.key, 'misdirected or late reply')
        if kind == 'READ':
            require(len(words) == 5 and not self.started, 'invalid reader frame')
            pos = number(words[2], self.prompt, self.progress + 1)
            elapsed = duration(words[4])
            require(number(words[3], CONTEXT) == self.prompt and elapsed >= self.elapsed
                    and pos == min(self.prompt, self.progress + 128), 'wrong reader frontier')
            self.progress, self.elapsed = pos, elapsed
        elif kind == 'START':
            require(len(words) == 5 and not self.started and words[2] == '0'
                    and words[4] == 'miss', 'unexpected cache or duplicate start')
            require(self.progress == self.prompt and number(words[3], 21600000) >= int(self.elapsed),
                    'start before final reader frontier')
            self.started = True
        elif kind == 'TOK':
            require(len(words) == 3 and self.started and not self.eos and self.count < self.budget,
                    'token outside active generation')
            self.eos = number(words[2], VOCAB - 1) in STOPS
            self.count += 1
        elif kind == 'END':
            require(len(words) == 7 and words[4:6] == ['0', '0'], 'bad raw terminal frame')
            reason = words[2]
            require(number(words[3], self.budget) == max(0, self.count - 1), 'round count mismatch')
            elapsed = duration(words[6])
            if reason == 'stop':
                require(self.eos, 'stop without committed EOS')
            elif reason == 'length':
                require(not self.eos and self.count == self.budget, 'incomplete raw generation')
            elif reason == 'cancelled':
                require(self.stopping and not self.eos and self.count < self.budget,
                        'unsolicited cancellation or cancellation after terminal token')
            elif reason == 'rejected':
                require(not self.started and not self.progress and not self.count, 'late rejection')
            else:
                raise RuntimeError('invalid native termination')
            require((self.count < 2) == (elapsed == 0), 'impossible round duration')
            self.complete = True
        else:
            raise RuntimeError('unknown native reply')
        self.messages.put_nowait(words)


class IndependentPipe:
    """Shared by the actual HY41 handler. Only frame emission is serialized."""

    def __init__(self, width, port):
        require(type(width) is int and width in (2, 4), 'unsupported active width')
        self.width = width
        self.port = port
        self.context = 0
        self.last = {}
        self.waiting = 0
        self.gone = threading.Event()
        self._state = threading.Lock()
        self._write = threading.Lock()
        self._admit = threading.BoundedSemaphore(MAX_OPEN)
        self._jobs = {}
        self._next = FIRST
        self._published = 0
        self._fragment = b''
        self._eligible = 0
        self._closing = False
        self._eof_sent = False
        self._fault = None
        self._responses = set()
        self.interrupted = False

    def attach(self, proc, sender, reader):
        require(not hasattr(self, 'p'), 'native pipe already connected')
        self.p, self.to, self.frm = proc, sender, reader
        os.set_blocking(sender.fileno(), False)
        os.set_blocking(reader.fileno(), False)
        self._listener = threading.Thread(target=self.listen, name='hy41-slot-listen', daemon=True)
        self._listener.start()

    def inflight(self):
        with self._state:
            return max(len(self._responses), sum(not job.complete for job in self._jobs.values()))

    def begin_response(self):
        """Admission spans the final HTTP write. Idle sockets are not work."""
        key = threading.get_ident()
        with self._state:
            if self._closing or self.gone.is_set() or self.interrupted:
                return False
            require(key not in self._responses, 'nested HTTP response')
            self._responses.add(key)
            return True

    def finish_response(self):
        with self._state:
            self._responses.remove(threading.get_ident())

    def interrupt(self, *_):
        self.interrupted = True
        if self.p.poll() is None:
            self.p.send_signal(signal.SIGINT)

    @staticmethod
    def control(fd, job):
        require(re.fullmatch('[a-f0-9]{32}', job) and stat.S_ISFIFO(os.fstat(fd).st_mode),
                'missing private owner control pipe')
        return b'DRAIN ' + job.encode('ascii') + b'\n'

    def wait_for_drain(self, fd, job):
        """Only an exact message and EOF on the parent's private pipe are orderly.

        stdin crosses execve and the unchanged thermal guard. The native
        service has /dev/null as stdin and receives EOF on its command FD.
        Owner death, a malformed frame or a missing completion aborts.
        """
        try:
            frame = self.control(fd, job)
            data = b''
            deadline = None
            while self.p.poll() is None:
                if deadline is not None:
                    require(time.monotonic() < deadline, 'private drain timeout')
                if not self._closing:
                    if not select.select([fd], [], [], .05)[0]:
                        continue
                    block = os.read(fd, len(frame) + 1)
                    if block:
                        if deadline is None:
                            deadline = time.monotonic() + 4
                        data += block
                        require(frame.startswith(data), 'malformed owner drain')
                        continue
                    require(data == frame, 'premature owner EOF')
                    with self._state:
                        self._closing = True
                with self._state:
                    if not self._eof_sent and not self.waiting and not self._jobs and not self._responses:
                        require(self.context == CONTEXT and not self.gone.is_set()
                                and not self._fragment, 'lost host before drain')
                        # Every sender is counted as waiting or in _jobs
                        # until after its last write. No new writer may enter.
                        self.to.close()
                        self._eof_sent = True
                try:
                    self.p.wait(timeout=.02)
                except subprocess.TimeoutExpired:
                    pass
            self._listener.join(timeout=1)
            require(not self._listener.is_alive() and self.gone.is_set()
                    and self._fault is None, 'incomplete native listener drain')
            require(self._eof_sent or self.p.returncode != 0, 'unrequested native exit')
            return self.p.returncode or (75 if self.interrupted else 0)
        except BaseException as exc:
            self._retire(exc)
            if self.p.poll() is None:
                self.p.send_signal(signal.SIGINT)
                try:
                    self.p.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    # Propagate the failure. The enclosing guard owns group teardown.
                    pass
            raise

    def _retire(self, fault):
        with self._state:
            if self.gone.is_set():
                return
            self._fault = fault
            self.gone.set()
            for item in self._jobs.values():
                if not item.complete:
                    item.messages.put_nowait(['END', item.key, 'gone', '0', '0', '0', '0'])
        if fault is not None:
            print('independent host transport failed', str(fault), file=sys.stderr, flush=True)
            if self.p.poll() is None:
                self.p.send_signal(signal.SIGINT)

    def _frame(self, data, eligible_at):
        require(len(data) < FRAME_LIMIT
                and re.fullmatch(rb'[A-Za-z0-9.]+(?: [A-Za-z0-9.]+)*', data),
                'malformed native pipe record')
        words = data.decode('ascii').split(' ')
        if words[0] == 'READY':
            require(not self.context and words == ['READY', str(CONTEXT), str(self.width)],
                    'native slot or context mismatch')
            self.context = CONTEXT
            return
        require(self.context and len(words) >= 3, 'native reply before ready')
        job = self._jobs.get(words[1])
        require(job is not None and 0 < job.written <= eligible_at,
                'unregistered or unsent native request')
        if words[0] == 'END' and words[2] == 'cancelled':
            require(0 < job.stopped <= eligible_at, 'cancellation before STOP was sent')
            require(words.pop() == job.stop_tag, 'wrong cancellation receipt')
        require(words.pop() == job.tag, 'wrong native request receipt')
        job.receive(words)

    def _receive_pending(self):
        """Under _state, drain the nonblocking pipe up to EAGAIN or EOF.

        A record inherits the last command published when its *first* byte
        was read. Never use BufferedReader here. A single kernel read may
        contain traffic for many requests, including a partial final line.
        """
        while True:
            try:
                data = os.read(self.frm.fileno(), 65536)
            except BlockingIOError:
                return True
            if not data:
                require(not self._fragment, 'truncated native reply')
                return False
            lines = (self._fragment + data).split(b'\n')
            epoch = self._eligible if self._fragment else self._published
            for record in lines[:-1]:
                self._frame(record, epoch)
                epoch = self._published
            self._fragment, self._eligible = lines[-1], epoch
            require(len(self._fragment) < FRAME_LIMIT, 'overlong native reply')

    def listen(self):
        problem = None
        try:
            while not self.gone.is_set():
                if not select.select([self.frm], [], [], .2)[0]:
                    continue
                with self._state:
                    was_ready = bool(self.context)
                    alive = self._receive_pending()
                if not was_ready and self.context:
                    print(f'ready on http://127.0.0.1:{self.port}, context {CONTEXT}, stock weights', flush=True)
                if not alive:
                    break
        except Exception as exc:
            problem = exc
        finally:
            self._retire(problem)

    def _send(self, payload, job, stop=False):
        """Under the frame lock, finish even partial writes or fail the pipe."""
        # A partial GEN may disclose the request id before the peer can
        # consume the full command. Its receipt key is sent only in the
        # final atomic write. STOP carries a second, independent receipt.
        require(payload.endswith(b'\n') and job.tag != job.stop_tag, 'invalid private command')
        tail = b' ' + (job.stop_tag if stop else job.tag).encode('ascii') + b'\n'
        fd = self.to.fileno()
        atomic = os.fpathconf(fd, 'PC_PIPE_BUF')
        require(len(tail) < atomic, 'non-atomic command trailer')
        split = max(0, len(payload) - 1 + len(tail) - atomic)
        require(not stop or not split, 'non-atomic stop')
        tail = payload[split:-1] + tail
        final = not split
        data = memoryview(tail if final else payload[:split])
        deadline = time.monotonic() + SEND_TIMEOUT
        try:
            while data:
                require(not self.gone.is_set(), 'host is gone')
                remain = deadline - time.monotonic()
                if stop:
                    with self._state:
                        if job.complete:
                            return
                        require(self._receive_pending(), 'native reply pipe closed')
                        if job.complete:
                            return
                require(remain > 0, 'native pipe timeout')
                if not select.select([], [fd], [], min(.05 if stop else .2, remain))[1]:
                    continue
                try:
                    # The listen thread must not observe a receptive mailbox
                    # before the write containing its final newline. Never
                    # hold _state across select or a blocking operation.
                    with self._state:
                        require(not self.gone.is_set(), 'host is gone')
                        require(self._receive_pending(), 'native reply pipe closed')
                        if stop and job.complete:
                            return
                        sent = os.write(fd, data)
                        if final and sent == len(data):
                            self._published += 1
                            if stop:
                                job.stopped = self._published
                                job.stopping = True
                            else:
                                job.written = self._published
                        elif final:
                            raise RuntimeError('partial atomic command trailer')
                except BlockingIOError:
                    continue
                require(sent > 0, 'short native pipe write')
                data = data[sent:]
                if not data and not final:
                    data = memoryview(tail)
                    final = True
        except BaseException as exc:
            self._retire(exc)
            raise

    def _stop(self, job, timings):
        # A complete request is independent of every writer. In particular
        # it may close while a different 258K GEN is still being transferred.
        def terminal():
            with self._state:
                return job.complete or self.gone.is_set()
        while not terminal():
            if not self._write.acquire(timeout=.05):
                continue
            try:
                if not terminal():
                    self._send(f'STOP {job.key}\n'.encode('ascii'), job, stop=True)
            finally:
                self._write.release()
            break
        deadline = time.monotonic() + DRAIN_TIMEOUT
        while True:
            if terminal() and job.messages.empty():
                return
            remain = deadline - time.monotonic()
            if remain <= 0:
                fault = RuntimeError('native cancellation timeout')
                self._retire(fault)
                raise fault
            try:
                reply = job.messages.get(timeout=min(.25, remain))
            except queue.Empty:
                continue
            if reply[0] == 'END':
                return
            if reply[0] == 'TOK' and timings is not None:
                timings['discarded'] = timings.get('discarded', 0) + 1

    def ask(self, ids, new, drafts, policy='', check_client=lambda: None, timings=None):
        require(drafts is False and policy == ' off' and eligible(ids, new), 'unsupported raw slot request')
        require(self.context == CONTEXT, 'host not ready')
        queued = time.monotonic_ns()
        admitted = False
        job = None
        with self._state:
            require((not self._closing or threading.get_ident() in self._responses)
                    and not self.gone.is_set() and not self.interrupted, 'host is draining')
            self.waiting += 1
        waiting = True
        try:
            while not self._admit.acquire(timeout=.2):
                check_client()
                require(not self.gone.is_set(), 'host is gone')
            admitted = True
            check_client()
            tokens = ' '.join(map(str, ids))
            while not self._write.acquire(timeout=.2):
                check_client()
                require(not self.gone.is_set(), 'host is gone')
            try:
                check_client()
                with self._state:
                    require(not self.gone.is_set() and self._next < 10**12, 'host unavailable')
                    job = Mailbox(str(self._next), len(ids), new)
                    self._next += 1
                    self._jobs[job.key] = job
                    self.waiting -= 1
                    waiting = False
                request = f'GEN {job.key} {new} 0 120025,120000 {len(ids)} {tokens} off\n'.encode('ascii')
                self._send(request, job)
                if timings is not None:
                    timings['queue_ms'] = round((time.monotonic_ns() - queued) / 1e6, 3)
                    timings['native_request'] = job.key
            finally:
                self._write.release()
            while True:
                try:
                    words = job.messages.get(timeout=.25)
                except queue.Empty:
                    require(not self.gone.is_set(), 'host is gone')
                    words = ['WAIT']
                yield words
                if words[0] == 'END':
                    return
        finally:
            try:
                if job is not None:
                    self._stop(job, timings)
            finally:
                with self._state:
                    if waiting:
                        self.waiting -= 1
                    if job is not None:
                        del self._jobs[job.key]
                if admitted:
                    self._admit.release()
