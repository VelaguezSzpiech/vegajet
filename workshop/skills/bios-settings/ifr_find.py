#!/usr/bin/env python3
"""Find setup questions in IFRExtractor-RS text dumps and print VarStore, offset, size and enum.

  ifr_find.py IFR_DIR 'regex on the prompt' [more regexes ...]

Prints one block per matching OneOf/Numeric/CheckBox, with the VarStore name/GUID/size
resolved from the same dump, the enclosing form title, and every option value.
Run with python3 -I: the dumps are derived from a downloaded image.
"""
import glob, os, re, sys

Q = re.compile(r'^\S+\s+(OneOf|Numeric|CheckBox) Prompt: "([^"]*)"')
VS = re.compile(r'VarStore(?:Efi)? .*?Guid: ([0-9A-F-]+), VarStoreId: (0x[0-9A-F]+).*?Size: (0x[0-9A-F]+), Name: "([^"]+)"')
FLD = re.compile(r'QuestionId: (0x[0-9A-F]+), VarStoreId: (0x[0-9A-F]+), VarOffset: (0x[0-9A-F]+), Flags: 0x[0-9A-F]+, Size: (\d+), Min: (0x[0-9A-F]+), Max: (0x[0-9A-F]+)')
OPT = re.compile(r'OneOfOption Option: "([^"]*)" Value: (\d+)(.*)')


def main():
    d, pats = sys.argv[1], [re.compile(p, re.I) for p in sys.argv[2:]]
    for f in sorted(glob.glob(os.path.join(d, '*.ifr.txt'))):
        lines = open(f, encoding='utf-8', errors='replace').read().split('\n')
        stores = {m.group(2): m.groups() for m in map(VS.search, lines) if m}
        form = ''
        i = 0
        while i < len(lines):
            ln = lines[i]
            fm = re.search(r'Form FormId: (0x[0-9A-F]+), Title: "([^"]*)"', ln)
            if fm:
                form = f'{fm.group(2)} ({fm.group(1)})'
            m = Q.match(ln)
            if m and any(p.search(m.group(2)) for p in pats):
                j = i                       # help text may span lines; the field list follows it
                while j < len(lines) and not FLD.search(lines[j]):
                    j += 1
                fl = FLD.search(lines[j]).groups() if j < len(lines) else None
                print(f'{os.path.basename(f).split(".efi")[0]} line {i + 1}  form: {form}')
                print(f'  {m.group(1)} "{m.group(2)}"')
                if fl:
                    g = stores.get(fl[1])
                    vs = f'{g[3]} {g[0]} size {g[2]}' if g else f'VarStoreId {fl[1]} (not defined in this dump)'
                    print(f'  VarStore {vs} | offset {fl[2]} | {fl[3]} bit | min {fl[4]} max {fl[5]} | QuestionId {fl[0]}')
                depth, k = 0, j + 1         # options until the End that closes this question
                while k < len(lines):
                    t = lines[k].split(None, 1)[1].strip() if len(lines[k].split(None, 1)) > 1 else ''
                    o = OPT.search(t)
                    if o:
                        print(f'    {int(o.group(2)):>10} (0x{int(o.group(2)):X}) = "{o.group(1)}"{o.group(3).split("{")[0].rstrip()}')
                    elif t.startswith('Default '):
                        print(f'    {t.split("{")[0].strip()}')
                    elif t.startswith(('SuppressIf', 'GrayOutIf', 'DisableIf')):
                        depth += 1
                    elif t.startswith('End'):
                        if depth == 0:
                            break
                        depth -= 1
                    k += 1
                print()
            i += 1


if __name__ == '__main__':
    main()
