# SPDX-License-Identifier: AGPL-3.0-only
import contextlib
import io
from pathlib import Path
import tempfile
import torch
from ram_t1_compare import compare

with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    identity = ([11,22],[],None,1)
    (root/'ids').write_text('11\n22\n')
    rows = [f'{t} {l} 0 1 2 3 4 5\n' for t in range(2) for l in range(40)]
    (root/'trace').write_text(''.join(rows))
    hc = torch.randn(2,40,4,5120)
    x = torch.randn(2,40,5120)
    x.numpy().tofile(root/'ffn.f32')
    logits = torch.randn(2,129280)
    for i in range(40):
        torch.save(dict(identity=identity,x=x[:,i].clone(),h=hc[:,i].clone(),ids=torch.arange(6).repeat(2,1)),root/f'l{i:02}.pt')
    torch.save(dict(identity=identity,logits=logits),root/'l40.pt')
    logits.numpy().tofile(root/'logits.f32')
    hc.numpy().tofile(root/'hc.f32')
    with contextlib.redirect_stdout(io.StringIO()):
        compare(root,root,.001)
    class Router:
        identity = []
        def read(self,name):
            return torch.zeros(384) if name.endswith('.bias') else torch.zeros(384,5120)
    noise = [root/str(i) for i in range(3)]
    for i,d in enumerate(noise):
        d.mkdir()
        for l in range(41):
            f = f'l{l:02}.pt'
            state = torch.load(root/f,weights_only=True)
            state['identity'] += ('relative-normal-1e-6',i)
            if l==20:
                state['x'] *= 1+.01*i
            torch.save(state,d/f)
    def noisy(dirs,good):
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                compare(root,root,.001,dirs,Router())
            assert good
        except ValueError:
            assert not good
    perturbed = x.clone()
    perturbed[:,20] *= 1.01
    perturbed.numpy().tofile(root/'ffn.f32')
    noisy(noise,True)
    noisy(noise[:2]+[noise[0]],False)
    (root/'trace').write_text(''.join(rows).replace('0 20 0 1','0 20 9 1'))
    noisy(noise,False)
    (root/'trace').write_text(''.join(rows))
    perturbed[:,20] *= 2
    perturbed.numpy().tofile(root/'ffn.f32')
    noisy(noise,False)
    x.numpy().tofile(root/'ffn.f32')
    (logits*1.1).numpy().tofile(root/'logits.f32')  # wrong head, same argmax
    noisy(noise,False)
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            compare(root,root,.001)
        raise AssertionError('head error missed')
    except ValueError:
        pass
    logits.numpy().tofile(root/'logits.f32')
    for bad in ('hc','ids','ffn'):
        if bad=='hc':
            hc[1,31].mul_(2)
            hc.numpy().tofile(root/'hc.f32')
        elif bad=='ffn':
            (root/'hc.f32').unlink()
            x[1,17].mul_(2)
            x.numpy().tofile(root/'ffn.f32')
        else:
            rows[29]='0 29 1 2 3 4 5 6\n'
            (root/'trace').write_text(''.join(rows))
        text = io.StringIO()
        try:
            with contextlib.redirect_stdout(text):
                compare(root,root,.001)
            raise AssertionError('failed to detect error')
        except ValueError:
            assert ('(31, 1)' if bad=='hc' else '(17, 1)' if bad=='ffn' else '(29, 0)') in text.getvalue()
print('PASS HC and expert divergence localization')
