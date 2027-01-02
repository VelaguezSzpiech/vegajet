from pathlib import Path
p=Path('tools/m5n/nano.py')
s=p.read_text()
def mod(f,t):
 global s
 assert s.count(f)==1,f
 s=s.replace(f,t)
mod('FAST_PROFILES = ("fast", "fast-turbo")','FAST_PROFILES = ("fast", "fast-turbo", "fast-turbo-max")')
mod('def models(profile, lanes, independent, room):','''def checked_scale(v):
    if type(v) not in (int, float) or not 0 <= v <= 1:
        raise ValueError("concise_scale must be a number in [0,1]")
    return float(v)


def request_scale(q, profile, default):
    """The alias selects a resident adapter. Never switch target weights."""
    alias = profile + "-concise" if profile else None
    requested = q.get("nano_profile", profile)
    if requested not in (profile, alias):
        raise ValueError("the requested Nano profile differs from the running server")
    model = q.get("model")
    named = model in ("mistral-5-nano-concise", "nano-" + str(alias))
    if isinstance(model, str) and model.startswith("nano-") and model.endswith("-concise") and not named:
        raise ValueError("the concise model alias differs from the running server")
    concise = bool(alias and requested == alias) or named
    if default is None and (concise or "concise_scale" in q):
        raise ValueError("this engine has no resident concise adapter")
    v = q.get("concise_scale", .85 if concise else default)
    return 0.0 if default is None else checked_scale(v)


def models(profile, lanes, independent, room, concise=None):''')
mod('    return {"object": "list", "data": [model]}','''    if concise is not None:
        model["concise"] = {"alias": profile+"-concise", "default_scale": checked_scale(concise),
                            "scale": .85, "think_only": True, "fingerprint": "5cce50507472f7c6"}
    return {"object": "list", "data": [model]}''')
mod('    def run(self, ids, max_new):','''    def run(self, ids, max_new, concise_scale=0):
        scale = checked_scale(concise_scale)''')
mod('                request={"id": n, "ids": ids, "max_new": max_new}', '''                request={"id": n, "ids": ids, "max_new": max_new}
                if scale:
                    request["concise_scale"] = scale''')
mod('models(a.profile, a.lanes, a.independent, engine.room)', 'models(a.profile, a.lanes, a.independent, engine.room, a.concise_scale)')
mod('''                if "nano_profile" in q and q["nano_profile"] != a.profile:
                    raise ValueError("the requested Nano profile differs from the running server")''',
'''                scale = request_scale(q, a.profile, a.concise_scale)''')
mod('r = engine.run(ids, max(1, min(int(want), room)))','r = engine.run(ids, max(1, min(int(want), room)), scale)')
mod('            finish = "stop" if out[-1] == tok.eos else "length"', '''            if a.concise_scale is not None:
                base["concise_scale"] = scale
            finish = "stop" if out[-1] == tok.eos else "length"''')
mod('    v.add_argument("--engine",', '''    v.add_argument("--concise-scale", type=float, help="resident rdsm adapter, scale 0..1 during thinking")
    v.add_argument("--engine",''')
mod('        if not a.depth and not a.independent:', '''        if a.concise_scale is not None and (not a.independent or not a.profile or not 0 <= a.concise_scale <= 1):
            p.error("the concise adapter needs independent lanes and a scale in [0,1]")
        if not a.depth and not a.independent:''')
p.write_text(s)
