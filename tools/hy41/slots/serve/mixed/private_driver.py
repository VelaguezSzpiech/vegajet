#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Run only known CPU synthetic drivers from the private scratch tree."""
import hashlib
import os
from pathlib import Path

ROOT = Path(os.environ['DEV_BULK']).resolve() / 'builds/hy41/cert-1229-1229/slots/serve/mixed'
PINS = {
    (128, 1): 'e6cc642bbc103a34a1760a13f5d518b15a66e145c2c1e9480782840373909c17',
    (256, 1): '8f39f773ada8849aaba6a41557fba5d9e9b5ffef7b31d623f2ac729db7265f4c',
    (512, 1): '612f9d1ffa5ff5353e70f1fa509828b96b577fa3c88c8781d1df85e35f50d7cd',
    (128, 8): '210fc8d01c1a5ac84e9ea0059fd5bdfc9e6bc70a3763d6d549b1027b4501bb5f',
    (256, 8): '0a333716a42bffededb7814a6388230dcf7f520df6e839ffb9ef5a66918221e9',
    (512, 8): '9a730ac106c19662ae7af5e6fee9fea2c7bb281f94309092112d63409148c16d',
    (128, 32): '5d51f92f94dab9cd8c6d25d5006534c297db37fe2eb22a1cd7a347e280465811',
    (256, 32): '67bd18916ab9d4c8c06d4f7a90cbe90843e4a32ac226221c2018ed53fa547e8d',
    (512, 32): 'eb0d3858ceecffefc742af3991aa3ce4cd67f7c8e3268b4be2ebb3215f25e802',
}

def candidate(exe, rows, passes):
    want = ROOT/f'drv-{rows}-{passes}-v1/check-driver'
    if (exe != want or exe.resolve() != want or (rows, passes) not in PINS or
            exe.with_name('policy').read_bytes() != f'{rows} {passes}\n'.encode() or
            hashlib.sha256(exe.read_bytes()).hexdigest() != PINS[rows, passes]):
        raise ValueError('not the expected CPU fixture')
    return exe, rows, passes
