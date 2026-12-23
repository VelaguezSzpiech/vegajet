"""Shared DS41 paths. Keep mutable state and private artifacts outside the checkout."""
import os
from pathlib import Path
import re


def location(key, default):
    path = Path(os.environ.get(key) or default).expanduser()
    if not path.is_absolute():
        raise ValueError(f'{key} must be absolute')
    return path


REPO = location('VJ_REPO_ROOT', Path(__file__).resolve().parents[2])
SWARM = location('VJ_SWARM_ROOT', Path.home()/'.local/state/vegajet-ds41')
MODELS = location('VJ_MODEL_ROOT', SWARM/'packs')
SOURCE = location('VJ_SOURCE_DIR', MODELS/'source')
ENGRAM = location('VJ_ENGRAM_DIR', MODELS/'engram')
RUN = location('VJ_GUARD_DIR', SWARM/'run')
WORK = SWARM/'mri'
STAGE3 = location('VJ_STAGE3_WORK', SWARM/'stage3')
ARMOR = REPO/'tools/mri/pre_gpu_armor.sh'
MASK = SWARM/'model.fitq_t3_6248_pinned.vjscore'
# Configuration, never a wildcard exemption for engine tuning variables.
CONFIG = {'VJ_REPO_ROOT', 'VJ_SWARM_ROOT', 'VJ_MODEL_ROOT', 'VJ_SOURCE_DIR',
          'VJ_ENGRAM_DIR', 'VJ_GUARD_DIR', 'VJ_CARD_BDFS', 'VJ_STAGE3_WORK', 'VJ_STAGE3_PYTHON'}


def cards():
    ids = os.environ.get('VJ_CARD_BDFS', '').lower().split(',')
    if (len(ids) != 3 or len(set(ids)) != 3 or
            not all(re.fullmatch(r'[0-9a-f]{4}:[0-9a-f]{2}:[01][0-9a-f]\.[0-7]', b) for b in ids)):
        raise ValueError('set VJ_CARD_BDFS to three distinct comma-separated PCI domain:bus:slot.function IDs')
    return tuple(ids)
