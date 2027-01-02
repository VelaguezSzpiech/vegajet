# SPDX-License-Identifier: AGPL-3.0-only
"""Exact timed builds accepted by the private campaign readers. No launch privileges."""
from pathlib import Path
from canary import sha
from compare import require
from transcript import Q08_ARCHIVES, Q08_NUM
import numeric

ADAPTER='fb25f511e821be307d4d2616fb5333f8810968aec1eb9184001d7c594a729f19'
SERVER='1dcfc80be3db0e0c8262dc251c6fb0e897921c22cef4107eb02508134f7b3856'
GUARD='90393b72611897e59093a703a0a6ffbac1215770c7cf3d10a85cb7f127ce0299'
SPLIT='bc3ca9b5bd623522b35c07eb82b2b74c0895cf77c0470fc9643ee2183537c3b9'
PAIRED='ab376b29fca20cce8a942d1e4f31c9333776b542d29122d92f1f68efbe30c9d6'
SPLIT_CLI='d846fc1134bf92eee704013ca7a91f4dc50d1c6fc3da5a320cf9461eb201dde0'
ARM='d5b6b2f3808754feca21fb40aa0dc57030a6b501f46aa569d459b614764a8bb6'
ASSETS='a90fa360bef547964a5bc814b8f01cd33d00505ecb7950414d5e8f9bbdae716a'
TIMED_PACKS={
    '1b549b9ef1877014a855568728276865d6fba61fcadf7521ca8116de3e54bd0c':
        dict(host='359194607dddc838155ca68489a94198923047abff3c5775fe2ff59d7c563098',
             runtime='b4444cdffbf0aebf612ae749e378421fa2460061fd4ba6a81c73e0fb73cc23c3',
             archive='live6k-readonly',marked_prefill=False,adapter=ADAPTER,assets=ASSETS),
    'e2b64913521430f286501386b6aa31747745b330ab6db526705e2e84219bfd74':
        dict(host='3a97076bda2e09e5084ac3e74cc146e9038b8f4972a2a7a5c8af5a5362aba046',
             runtime='b066ea2681bea92a9422790294bdc3cc8cbce632253101a7e4ce57b8010633b8',
             archive='raw/boot1511/channels2-a/cancel',marked_prefill=True,adapter=ADAPTER,assets=ASSETS),
}
UNSPLIT=frozenset(TIMED_PACKS)
OLD_SPLIT={
    '2f7a9017b5b26dfb117b6d9707e6b701917a676feb23c6610f8140c189f62346':
        dict(host='3a97076bda2e09e5084ac3e74cc146e9038b8f4972a2a7a5c8af5a5362aba046',
             runtime='96235b4b48b0c8efeae584d59d5ebf44d7d7cfed20b6350cee6175655513f628',
             archive='raw/boot1511/channels3-a/cancel',marked_prefill=True,adapter=ADAPTER,assets=ASSETS),
    '75a1b4fbe87a56dbaa7023ac9aecbb6c75ec55194ebe943b6bb817a9f3634f74':
        dict(host='359194607dddc838155ca68489a94198923047abff3c5775fe2ff59d7c563098',
             runtime='ae8a73623b90ededa18c2626b52243bfeb806c6d241891ea72b33bc434ca9456',
             archive='live6l-readonly',marked_prefill=False,adapter=ADAPTER,assets=ASSETS),
}
TIMED_PACKS.update(OLD_SPLIT)
EARLY_NUM={
    '05698e2d99e4f63a0f6e7e67b36e9058d3fcf4f900c42131d33afd1b03b91d78':
        dict(host='359194607dddc838155ca68489a94198923047abff3c5775fe2ff59d7c563098',
             runtime='b407b483f0842363caef64b33545bc43b25118e2a3ba202a4bca86e769b251bd',
             archive='tools/boot1511/num1-a/baseline',marked_prefill=False,adapter=ADAPTER,assets=ASSETS),
    '6133ae28d11032ece59d8726d3b24adb154ca7066cb4c140b4191bbd2768125d':
        dict(host='3a97076bda2e09e5084ac3e74cc146e9038b8f4972a2a7a5c8af5a5362aba046',
             runtime='04bc3660b2dd14d12e66b3f8b5b5e347de3f7883a991fd30ed608f697ea41c2b',
             archive='tools/boot1511/num1-a/cancel',marked_prefill=True,adapter=ADAPTER,assets=ASSETS),
}
TIMED_PACKS.update(EARLY_NUM)
ARCHIVED=frozenset(TIMED_PACKS)
SPLIT_PACKS={
    '33a994aa1301012249f5ae65c1efca5c43a785c6622e52cf68905bcd0eedfea1':
        dict(host='359194607dddc838155ca68489a94198923047abff3c5775fe2ff59d7c563098',
             runtime='4bc7a8493b15c69da373de9574e4175e8205f0b19f2437fb40358a09cc2002d0',
             archive='tools/boot1511/num3-a/baseline',marked_prefill=False,adapter=ADAPTER,assets=ASSETS),
    'e87958e59cc0ed527e4507eb914f8e1c968a391b9a776a01c0f20370ab0d2bf7':
        dict(host='3a97076bda2e09e5084ac3e74cc146e9038b8f4972a2a7a5c8af5a5362aba046',
             runtime='3d9067f1d888b1ec9b52fef8ec2ca92b6f7d5dc5306caee9412041bc5b3d79cd',
             archive='tools/boot1511/num3-a/cancel',marked_prefill=True,adapter=ADAPTER,assets=ASSETS),
}
RAS_NUM='d6f15984b240019dfa5300b7af6e8593879ed376c61d75a98711fa350ef5bbc9'
SPLIT_PACKS[RAS_NUM]=dict(
    SPLIT_PACKS['e87958e59cc0ed527e4507eb914f8e1c968a391b9a776a01c0f20370ab0d2bf7'],
    archive='ras-builds/num7r-a')
TIMED_PACKS.update(SPLIT_PACKS)
NUMERIC=frozenset((*EARLY_NUM,*SPLIT_PACKS))

# The exact-byte reader carries alternative weights for a separate solve-rate
# experiment. Neither the raw sibling nor this variant can run T03.
Q08_READER='2775571fe153d6856721fc410d02dda0b43d62afe95de48e6b5442fc6df4a4d8'
Q08_SIZES='631a7a03da7aa95f5c52cb35510777f78391984e136c0c413001b7f52bc8939f'
QUALITY_PACKS={
    Q08_NUM:dict(host='359194607dddc838155ca68489a94198923047abff3c5775fe2ff59d7c563098',
             runtime='222110b2c6c760244ff41f390eab571f2f7a7831f397c04125f14193c5037e3f',
             archive=Q08_ARCHIVES[Q08_NUM],marked_prefill=False,
             adapter='59a369d628cbd8ea91bec6ff7fe589de2e212bd1a053c30c78e94c7663469af5',
             assets='68c14e1d05ea30d4e84a8571d5b51c0a319a4ac9f039f6e5d9d3b78a27673b10'),
}


def checked(pin,pack,*,marked=False,archived=False,quality=None):
    """Check selected files before the shared owner verifies the complete stage."""
    if quality is not None:
        require(quality=='Q08' and pin==Q08_NUM and not archived,'wrong alternative-weight release')
        p=QUALITY_PACKS[pin]
    else:
        require(pin in TIMED_PACKS,'unknown or untimed release')
        require(pin in SPLIT_PACKS or archived,'earlier tool parser or guard is historical only')
        p=TIMED_PACKS[pin]
    require(not marked or p['marked_prefill'],'audited cancellation trace capability required')
    build=Path('build/engines/hy41')
    guard=GUARD if pin in UNSPLIT else SPLIT if pin in ARCHIVED else PAIRED
    keys={'live.sha256':pin,'server.py':SERVER,'assets.json':p['assets'],build/'guarded.py':guard,
          build/'arm.txt':ARM,build/'hy41_flash':p['host'],build/'hy41_serve.py':p['adapter'],
          build/'runtime.sha256':p['runtime']}
    if quality is not None:
        keys.update({build/'overlay.so':Q08_READER,build/'models.size':Q08_SIZES})
    keys[build/'hy41_text.py']=numeric.HARDENED if pin in NUMERIC or quality is not None else numeric.BASE
    if pin in (RAS_NUM,Q08_NUM):
        keys['telemetry.py']='6f13fdd91c986aa8096576080fc4bb3093b622a8daa35480f57327c28a294973'
    if pin not in UNSPLIT:
        keys['vegajet-run']=SPLIT_CLI
    require(all(sha(pack/file)==expected for file,expected in keys.items()) and
            (pack/build/'diagnostic').read_text().strip()=='1','different release files')
    return p
