#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Isolated checked changes to the paired Spine launcher and standard HY41 HTTP service."""
import hashlib
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
BASE = 'c5f976dddd8a95e443c6fa1262bfb56312fc791ccb920f4545691b58191c969c'
PINS = {
    'vegajet-run':'d846fc1134bf92eee704013ca7a91f4dc50d1c6fc3da5a320cf9461eb201dde0',
    'server.py':'1dcfc80be3db0e0c8262dc251c6fb0e897921c22cef4107eb02508134f7b3856',
    'build/engines/hy41/hy41_serve.py':'fb25f511e821be307d4d2616fb5333f8810968aec1eb9184001d7c594a729f19',
}

def checked(path, expected):
    value=path.read_bytes()
    if path.is_symlink() or hashlib.sha256(value).hexdigest()!=expected:
        raise ValueError('input digest mismatch '+str(path))
    return value.decode('utf-8')

def once(s, old, new):
    if s.count(old)!=1:
        raise ValueError('expected one match for '+old[:60])
    return s.replace(old,new)

def adapter(s):
    s=once(s,'p = argparse.ArgumentParser();','p = argparse.ArgumentParser(allow_abbrev=False);')
    s=once(s,"p.add_argument('--engine',", """p.add_argument('--slot-width', type=int, required=True, choices=(2,4))
p.add_argument('--engine',""")
    s=once(s,'W = a.work_dir;',"""from independent import IndependentPipe, eligible
if (a.ctx != 262144 or not a.stock or not a.no_drafts or a.prefix_ram or a.more
        or a.mod != H or a.engine != H + '/hy41_flash'):
    p.error('fixed native Q8 slots require a stock, raw, cold launch')
W = a.work_dir;""")
    # Keep one canonical command builder, including all tuned kernel lists,
    # code packing and device policies. The alternate transport owns both pipes.
    start=s.index('        self.p = subprocess.Popen(cmd,')
    stop=s.index("PAGE = open(H + '/page.html'",start)
    s=s[:start]+"""        # The private native owner uses the multi-row far list
        # even after every peer has completed.
        env.pop('VJ_HY41_FAR_ONE', None)
        cmd[1:1] = ['--slot-width', str(a.slot_width)]
        cmd.append('--check-bounds')
        return cmd, env

    def start(self):
        self.verify_launch()
        ci, co = os.pipe()
        try:
            ei, eo = os.pipe()
        except BaseException:
            os.close(ci)
            os.close(co)
            raise
        try:
            cmd, env = self.config(ci, eo)
            child = subprocess.Popen(cmd, env=env, pass_fds=(ci, eo), stdin=subprocess.DEVNULL)
        except BaseException:
            os.close(co)
            os.close(ei)
            raise
        finally:
            os.close(ci)
            os.close(eo)
        try:
            self.attach(child, os.fdopen(co, 'wb', buffering=0), os.fdopen(ei, 'rb'))
        except BaseException:
            if child.poll() is None:
                child.send_signal(signal.SIGINT)
            child.wait()
            raise


class PrivateEngine(IndependentPipe, Engine):
    pass


CACHE = 'q5'; E = PrivateEngine(a.slot_width, a.port)
""" + s[stop:]
    # Remove the unused serial constructor in this private, fixed-mode build.
    start=s.index('    def __init__(self):',s.index('class Engine:'))
    stop=s.index('    def start(self):',start)
    s=s[:start]+"""    def verify_launch(self):
        if (os.environ.get('GPUQ_CARDS') != '0,1,2' or not os.environ.get('GPUQ_JOB_ID')
                or os.environ.get('HY41_TRACE_COMMITTED') != '2'
                or os.environ.get('HY41_RESET_FAR_PADDING') != '1' or not os.environ.get('HY41_PULSE_SOCKET')
                or os.environ.get('VJ_VA_SLIDE') != '1' or 'VJ_HY41_EARLY_CHECK' in os.environ
                or not heat() or STOPS != [120025,120000]):
            raise RuntimeError('missing stock slot guard or wrong tokenizer')
        self.control(0, os.environ['GPUQ_JOB_ID'])

"""+s[stop:]
    s=once(s,"    def start(self):\n        if not a.stock:",
           "    def config(self, ci, eo):\n        if not a.stock:")
    s=once(s,"        ci, co = os.pipe(); ei, eo = os.pipe(); lists = ","        lists = ")
    s=once(s,"'active_slots': 1, 'parked_slots': 0,",
           "'active_slots': E.width, 'parked_slots': 0, 'inflight': E.inflight(), 'target_only': True,")
    s=once(s,"ok = E.context and not E.gone.is_set() and not invalid",
           "ok = E.context and not E._closing and not E.gone.is_set() and not invalid")
    s=once(s,"    def do_POST(self):", """    def do_POST(self):
        if not E.begin_response():
            self.close_connection = True
            return self.error(503, 'service is draining')
        try:
            self.accepted_post()
            self.wfile.flush()
        finally:
            E.finish_response()

    def accepted_post(self):""")
    s=once(s,"signal.signal(s, lambda *_: E.p.poll() is None and E.p.send_signal(signal.SIGINT))",
           "signal.signal(s, E.interrupt)")
    s=once(s,"if u == '/': self.reply(200, PAGE, 'text/html; charset=utf-8')",
           "if u == '/': self.reply(200, dict(model=NAME, private=True, raw=True, active_slots=E.width,"
           " endpoints=['/v1/completions','/v1/chat/completions'], drafts=False, prefix_cache='off',"
           " max_tokens=[12,24,512,4096], prompt_tokens=[2049,258048]))")
    s=once(s, """while True:
    try: rc = E.p.wait(); break
    except KeyboardInterrupt: pass
E.gone.set(); print(f'engine ended with {rc}', flush=True); time.sleep(.3); sys.exit(rc)""",
           """rc = E.wait_for_drain(0, os.environ['GPUQ_JOB_ID'])
if E.interrupted and not rc: rc = 75
print(f'engine ended with {rc}', flush=True)
sys.exit(rc or (75 if E.interrupted else 0))""")
    # Keep native evidence single-writer. The authoritative timings still
    # accompany each JSON or SSE response with its own native request key.
    s=once(s,"; print(time.strftime('%H:%M:%S'), json.dumps(E.last), flush=True)","")
    # Keep both the owner-facing OpenAI chat endpoint and cold ID
    # completions. No implicit fallbacks, hidden tool policy or KV reuse.
    start=s.index("            if u == '/v1/messages':")
    stop=s.index("            self.answer(q, u.endswith('chat/completions'))",start)
    s=s[:start]+"""            required = {'drafts','max_tokens','prefix_cache'}
            optional = {'model','temperature','top_p','min_p','n','stream','tool_retries','return_token_ids'}
            if u == '/v1/chat/completions':
                required.add('messages')
                optional.update(('reasoning_effort','stream_options'))
                messages=q.get('messages')
                if (type(messages) is not list or not messages
                        or any(type(m) is not dict or set(m)!={'role','content'}
                               or type(m['content']) is not str or not m['content']
                               or m['role'] not in ('user','assistant','system') for m in messages)
                        or messages[-1]['role']!='user'
                        or q.get('reasoning_effort','high') not in ('high','no_think')
                        or type(q.get('stream',False)) is not bool
                        or type(q.get('return_token_ids',False)) is not bool
                        or (q.get('stream') and q.get('return_token_ids'))):
                    raise Bad('private chat requires plain text messages ending in a user request')
            elif u == '/v1/completions':
                required.update(('prompt','return_token_ids'))
                if (type(q.get('prompt')) is not list or q.get('return_token_ids') is not True
                        or q.get('stream',False) is not False):
                    raise Bad('private completions require a non-streaming token ID request')
            else:
                raise Bad('unsupported private endpoint')
            if (not required <= q.keys() <= required | optional or type(q.get('n',1)) is not int
                    or q.get('model','hy41') not in ('hy41','hy41-flash',NAME)):
                raise Bad('unsupported private slot request')
"""+s[stop:]
    s=once(s,"        i = ('chatcmpl-' if chat else 'cmpl-')", """        if (not eligible(ids, new) or session is not None or cache != 'off' or retries
                or q.get('drafts') is not False or stops
                or any(type(q[k]) not in (int,float) or q[k] != expected
                       for k, expected in (('temperature',0),('top_p',1),('min_p',0)) if k in q)):
            raise Bad('raw Q8 slots require 2049..258048 IDs, 12/24/512/4096 new tokens, greedy, drafts=false, prefix_cache=off and no session, stop or retry')
        i = ('chatcmpl-' if chat else 'cmpl-')""")
    return s

def frontend(s,host):
    if not re.fullmatch('[a-f0-9]{64}',host):
        raise ValueError('host digest required')
    s=once(s,'            q.add_argument("--session-mib",',
           '            q.add_argument("--slot-width", type=int, choices=(2,4), help="private HY41 raw active rows")\n'
           '            q.add_argument("--session-mib",')
    s=once(s,'a.name != "hy41" and (a.trace_committed',
           'a.name != "hy41" and (a.slot_width or a.trace_committed')
    s=once(s,'''        if a.chats != 1 or a.turbo:
            die("hy41 backend supports one active session and native precision only")''',
           '''        if (a.slot_width not in (2,4) or a.chats != a.slot_width or a.turbo or
                int(ctx) != 262144 or not a.stock or a.trace_committed != 2 or not a.reset_far_padding or
                a.prefix_ram or a.hy41_decode or a.session_mib is not None or a.session_slots is not None):
            die("fixed slots require matching chats, stock Q8, 262144 context, detail 2 and reset")
        if digest(b / "hy41_flash") != "''' + host + '''":
            die("unknown native slot host")''')
    s=once(s,'        if a.prefix_ram:\n            cmd.append("--prefix-ram")',
           '        cmd.extend(["--no-drafts", "--slot-width", str(a.slot_width)])')
    return s

def owner(s):
    s=once(s,"    q.add_argument('--g-replay',",
           "    q.add_argument('--slot-width',type=int,choices=(2,4),required=True)\n"
           "    q.add_argument('--g-replay',")
    s=once(s,'    return serve(a,files())',"""    if (not a.stock or a.ctx!=262144 or a.trace_committed!=2 or not a.reset_far_padding
            or a.prefix_ram or a.hy41_decode or a.g_replay):
        q.error('raw slots require stock 262144 Q8, detail 2, reset and cold prompts')
    return serve(a,files())""")
    s=once(s,"    if args.stock:cmd.append('--stock')",
           "    cmd+=['--chats',str(args.slot_width),'--slot-width',str(args.slot_width)]\n"
           "    if args.stock:cmd.append('--stock')")
    s=once(s,'def supervise(job,cmd,env,stop,samples,errors):',r"""def request_drain(stream,job):
    if not re.fullmatch('[a-f0-9]{32}',job):
        raise ValueError('invalid owner drain job')
    frame=b'DRAIN '+job.encode('ascii')+b'\n'
    if os.write(stream.fileno(),frame)!=len(frame):
        raise OSError('incomplete owner drain message')
    stream.close()

def supervise(job,cmd,env,stop,samples,errors):""")
    s=once(s,'stdin=subprocess.DEVNULL,stderr=errors)\n    sent=None',
           'stdin=subprocess.PIPE,stderr=errors)\n    sent=None\n    interrupted=False')
    s=once(s,"""            if (signals or os.path.lexists(stop)) and sent is None:
                print('HY41 shutdown',job,'signal' if signals else 'requested',flush=True)
                p.terminate()
                sent=time.monotonic()""",
           """            if signals and not interrupted:
                print('HY41 shutdown',job,'signal',flush=True)
                p.terminate()
                interrupted=True
                if sent is None:sent=time.monotonic()
            elif sent is None and os.path.lexists(stop):
                print('HY41 shutdown',job,'requested',flush=True)
                sent=time.monotonic()
                request_drain(p.stdin,job)""")
    s=once(s,'        final=telemetry.read()', '        p.stdin.close()\n        final=telemetry.read()')
    s=once(s,'    return p.returncode',
           '    if signals or sent is None:return p.returncode or 75\n    return p.returncode')
    return s

def changes(base,host):
    checked(base/'live.sha256',BASE)
    api='build/engines/hy41/hy41_serve.py'
    inputs={k:checked(base/k,h) for k,h in PINS.items()}
    files={api:adapter(inputs[api]),
           'vegajet-run':frontend(inputs['vegajet-run'],host),
           'server.py':owner(inputs['server.py']),
           'build/engines/hy41/independent.py':(HERE/'independent.py').read_text()}
    for key,text in files.items():
        compile(text,key,'exec')
    return files
