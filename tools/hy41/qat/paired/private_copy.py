#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Make a separate offline, owner-drainable Q07 stage. Never exchange or activate."""
import argparse
import os
from pathlib import Path
import re
import shutil

from teacher import ARCHIVE,ROOT,ROLES,check_pack,release,require


def prepare(role,pin,output):
    require(output.resolve()==output and not os.path.lexists(output) and
            output.is_relative_to(ROOT) and not output.is_relative_to(ARCHIVE) and
            output.parent.is_dir() and output.parent.stat().st_uid==os.getuid() and
            not output.parent.stat().st_mode&0o077 and
            re.fullmatch(r"stage-"+role+r"-[a-z0-9.-]{1,48}",output.name),
            "fresh owner-only Q07 stage required")
    archive=ARCHIVE/release(role)
    check_pack(archive,role,pin)
    shutil.copytree(archive,output,symlinks=True,copy_function=shutil.copy2)
    require(not output.is_symlink() and output.resolve()==output,"unexpected stage link")
    output.chmod(0o700)
    check_pack(output,role,pin,acquisition=True)
    check_pack(archive,role,pin)
    for p in archive.rglob("*"):
        require(not p.samefile(output/p.relative_to(archive)),"stage aliases archive")
    return output


if __name__=="__main__":
    os.umask(0o077)
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument("--role",choices=ROLES,required=True)
    p.add_argument("--pin",required=True)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    print("Private stage only",prepare(a.role,a.pin,a.out),a.pin)
