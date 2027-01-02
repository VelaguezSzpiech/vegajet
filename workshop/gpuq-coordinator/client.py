#!/usr/bin/python3 -I
"""GPUQ workstation client. No local locks or fallback allocation."""
import re
import argparse
import json
import os
import socket
import sys
import time

# While this file exists, `gpuq run` refuses jobs without --desc.
REQUIRE_DESC = '/etc/gpuq-require-desc'


HYPER = '/srv/dev/projects/gpuq-hyper/hyper.py'

# While this file exists, new runs wait here before joining the queue, so the queue can drain for
# a broker update. A file older than two hours is ignored, so a forgotten pause blocks nobody.
INTAKE_PAUSE = '/etc/gpuq-intake-pause'


def intake():
    told = False
    while True:
        try:
            if not 0 <= time.time()-os.stat(INTAKE_PAUSE).st_mtime < 7200:
                return
        except FileNotFoundError:
            return
        if not told:
            print('gpuq: short pause for a queue update; this job joins the queue by itself afterwards',file=sys.stderr,flush=True)
            told = True
        time.sleep(1)


def described(reply):
    # The broker stores the description in its otherwise unused session field, so
    # adding it needed no broker restart (which would drop every waiting job).
    for job in reply.get('jobs',[]):
        job['description'] = job.get('session','')
    return reply


def least_queued(jobs):
    # The one card with the least declared run time ahead of it.
    ahead = [0,0,0]
    for j in jobs:
        left = j.get('stop_requested_after_sec',j.get('max_sec',600))
        for c in j['cards']:
            ahead[c] += left
    return str(ahead.index(min(ahead)))


class PowerCap(argparse.Action):
    def __call__(self, parser, namespace, values, option_string=None):
        if hasattr(namespace, self.dest) or not re.fullmatch(r'1[6-9][0-9]|200',values):
            parser.error('--power-cap requires one whole number in 160..200 W')
        setattr(namespace,self.dest,int(values))


def main():
    p = argparse.ArgumentParser(prog='gpuq',description='One system queue for MI50 physical cards 0,1,2. CPU work needs no reservation.',
        epilog='Example: gpuq run --cards 1 --wait 30 --max-sec 120 --purpose test --desc "What this tests and why" -- COMMAND. '
               'Do not poll gpu.lock or FREE, nest gpuq run, or override visibility. See /etc/workstation/GPUQ.md.')
    p.add_argument('--version',action='version',version='gpuq system 2026.12.25.1')
    p.add_argument('--fixture',action='store_true',help=argparse.SUPPRESS)
    sub = p.add_subparsers(dest='op',required=True)
    for op, helptext in [('status','JSON admission, jobs, physical cards and blockers'),
                         ('ledger','last 50 requests'),('verify','verify actual membership inside a job, no token')]:
        sub.add_parser(op,help=helptext).add_argument('--json',action='store_true',help='JSON is the default')
    sub.add_parser('cancel',help='cancel a waiting request by exact ID, never a running job').add_argument('id')
    rec = sub.add_parser('recover',help='clear a transient safety HOLD and restart the monitor (root helper)')
    rec.add_argument('--dry-run',action='store_true',help='report the verdict, change nothing')
    rec.add_argument('--json',action='store_true',help='JSON result')
    sub.add_parser('hyper',help='full fans while the queue is long: status, off, on or auto (gpuq hyper --help)')
    for op,helptext in [('run','queue once, execute and release on cgroup drain'),
                        ('check','hardware preflight only, no reservation'),
                        ('await-free','wait then release immediately, no reservation'),
                        ('explain','read-only queue and preflight for selected cards, no reservation')]:
        s = sub.add_parser(op,help=helptext,description=helptext)
        group = s.add_mutually_exclusive_group()
        group.add_argument('--cards', default='0,1,2',help='physical IDs e.g. 0,2 (default all three), or any: '
                           'the one card with the shortest queue, so single-card tests run side by side')
        group.add_argument('--exclusive',action='store_true',help='whole rig')
        if op=='explain':
            continue
        s.add_argument('--wait',type=int,default=30,help='queue seconds, 0 fails fast, default 30, -1 = 3600, max 86400. Ignored for check')
        s.add_argument('--max-sec',type=int,default=600,help='graceful stop after 1..1800 seconds, default 600 (21600 for campaigns)')
        s.add_argument('--loads',type=int,default=1,help='declared model loads 1..4 (16 for campaigns)')
        s.add_argument('--campaign',action='store_true',help='requires prior clearance and --reason')
        s.add_argument('--desc',default='',help='one plain sentence: what this run tests and why. Shown to the user and '
                       'all agents in gpuq status and the web page, at most 256 characters, omit secrets')
        for field in ('reason','purpose','session'):
            s.add_argument('--'+field,default='',help='short label, omit secrets')
        if op in ('run','await-free'):
            s.add_argument('--quiet',action='store_true',help='suppress wait updates on stderr')
        if op=='run':
            s.add_argument('--power-cap',action=PowerCap,default=argparse.SUPPRESS,
                           metavar='W',help='assigned cards only, 160..200 W, restore policy on drain')
            s.add_argument('--stop-on-disconnect',action='store_true',
                           help='request SIGINT for the foreground process group if the harness disconnects')
            s.add_argument('--file',help='one bash -ec script, no command argument')
            s.add_argument('command',nargs=argparse.REMAINDER)
    if sys.argv[1:2]==['hyper']:
        # Fan mode only: no broker, no cards. The program checks its own arguments.
        if not os.path.exists(HYPER):
            sys.exit('gpuq: hyper mode is not installed')
        os.execv('/usr/bin/python3',['/usr/bin/python3','-I',HYPER,'agent',*sys.argv[2:]])
    args = vars(p.parse_args())
    fixture = args.pop('fixture')
    as_json = args.pop('json',None)
    op = args['op']
    if op=='recover':
        import subprocess
        cmd=['sudo','-n','/usr/local/sbin/gpuq-hold-recover']
        if args.pop('dry_run',False): cmd.append('--dry-run')
        if as_json: cmd.append('--json')
        try:
            return subprocess.call(cmd)
        except FileNotFoundError:
            sys.exit('gpuq: sudo unavailable; run: sudo /usr/local/sbin/gpuq-hold-recover')
    if op in ('run','await-free'):
        args['progress'] = not args.pop('quiet')
    cmd = args.pop('command',[])
    if cmd[:1]==['--']:
        cmd = cmd[1:]
    attached = args.pop('stop_on_disconnect', False)
    path = args.pop('file',None)
    if path:
        if cmd:
            p.error('give either --file or command')
        with open(path) as f:
            cmd = ['/bin/bash','-ec',f.read()]
    if op=='run' and not cmd:
        p.error('missing command after --')
    desc = ' '.join(args.pop('desc','').split())
    if desc:
        if args.get('session'):
            p.error('give either --desc or --session')
        if len(desc)>256:
            p.error('--desc must be at most 256 characters')
        args['session'] = desc
    elif op=='run' and not fixture:
        if os.path.exists(REQUIRE_DESC):
            p.error('--desc is required: one plain sentence saying what this run tests and why')
        print('gpuq: please add --desc "what this run tests and why"; it will become required',file=sys.stderr,flush=True)
    address = '/run/gpuq-fixture/control' if fixture else '/run/gpuq/control'
    if op=='run' and args['wait'] and not fixture:
        intake()
    if args.get('cards')=='any' and not args.get('exclusive'):
        with socket.socket(socket.AF_UNIX) as s:
            s.settimeout(30)
            s.connect(address)
            s.sendall(b'{"op":"status"}\n')
            with s.makefile('rb') as f:
                args['cards'] = least_queued(json.loads(f.readline(1048576))['jobs'])
        print('gpuq: chose card '+args['cards'],file=sys.stderr,flush=True)
    if op=='explain':
        args.update(op='status')
    with socket.socket(socket.AF_UNIX) as s:
        s.settimeout(30)
        s.connect(address)
        data = json.dumps(args).encode()+b'\n'
        if len(data)>8192:
            p.error('request metadata too large')
        s.sendall(data)
        if op in ('run','await-free') and not args['progress']:
            wait = args['wait']
            s.settimeout(30+(3600 if wait==-1 else min(86400,max(0,wait))))
        with s.makefile('rb') as f:
            while True:
                line = f.readline(1048576)
                if not line:
                    sys.exit('gpuq: disconnected; check gpuq status before retrying')
                reply = json.loads(line)
                if 'error' in reply:
                    sys.exit('gpuq: '+reply['error'])
                if 'waiting' in reply:
                    print('gpuq: '+json.dumps(reply),file=sys.stderr,flush=True)
                    continue
                if 'ready' in reply:
                    if op!='run':
                        sys.exit('invalid handshake')
                    launch = [cmd,os.getcwd(),dict(os.environ)]
                    if attached:
                        launch.append(True)
                    packet = json.dumps(launch).encode()
                    if len(packet)>4194304:
                        sys.exit('gpuq: command and environment exceed 4 MiB')
                    socket.send_fds(s,[b'F'],[0,1,2])
                    s.sendall(len(packet).to_bytes(4,'big')+packet)
                    s.settimeout(None)
                elif 'exit' in reply:
                    return reply['exit']
                elif op=='explain':
                    ids = args['cards'].split(',')
                    if len(set(ids))!=len(ids) or set(ids)-{'0','1','2'}:
                        p.error('expected distinct physical IDs from 0,1,2')
                    wanted = sorted(map(int,ids))
                    reply.update(requested=wanted,grants_ownership=False)
                    reply['blocked_by'] = [r['id'] for r in reply['jobs'] if set(wanted).intersection(r['cards'])]
                    if reply['mode'] not in ('managed','cpu-fixture'):
                        result,rc = 'admission_closed',2
                    elif reply['blocked_by']:
                        result,rc = 'queue_conflict',3
                    else:
                        with socket.socket(socket.AF_UNIX) as probe:
                            probe.settimeout(30)
                            probe.connect(address)
                            args.update(op='check',max_sec=600,wait=0,loads=1)
                            probe.sendall(json.dumps(args).encode()+b'\n')
                            with probe.makefile('rb') as stream:
                                check = json.loads(stream.readline(1048576))
                        if 'error' in check:
                            result,rc = 'preflight_failed',4
                            reply['detail'] = check['error']
                        elif check.get('blocked_by'):
                            result,rc = 'queue_conflict',3
                            reply['blocked_by'] = check['blocked_by']
                        elif check.get('cards')==wanted:
                            result,rc = 'preflight_passed',0
                        else:
                            raise ValueError('invalid preflight reply')
                    print(json.dumps(dict(described(reply),result=result),indent=2))
                    return rc
                else:
                    print(json.dumps(described(reply), indent=2))
                    return 0


if __name__=='__main__':
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit('gpuq: interrupted; granted work can survive. Check gpuq status before retrying.')
    except (OSError,ValueError,KeyError) as e:
        sys.exit('gpuq: '+str(e)+'; check systemctl status gpuq gpuq-safety and gpuq status before retrying')
