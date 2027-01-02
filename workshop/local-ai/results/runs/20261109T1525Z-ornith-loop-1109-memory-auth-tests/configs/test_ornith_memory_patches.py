#!/usr/bin/env python3
"""Bounded CPU regression for unapplied Ornith memory patches.

Run only after CPU-sensitive inference finishes:
    python3 scripts/test_ornith_memory_patches.py -v

Compiles tiny extracted functions in a temporary directory. No engine, GPU, model,
benchmark, network or candidate-source mutation. Copy tests validate byte geometry
with checked host memcpy stubs; they do not validate GPU attention or numerics.
"""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path(os.environ.get('ORNITH_MEMORY_TEST_SOURCE', ROOT / 'engines/strata-ornith-iq-candidate'))
REL = Path('src/qwen35/q36_engine.cu')
GIB = 1 << 30


def function(text, signature):
    start = text.index(signature)
    brace = text.index('{', start)
    depth = 1
    end = brace + 1
    while depth:
        depth += (text[end] == '{') - (text[end] == '}')
        end += 1
    return text[start:end]


def patched_copy(temp, patch):
    directory = temp / patch.stem
    target = directory / REL
    target.parent.mkdir(parents=True)
    shutil.copyfile(SOURCE / REL, target)
    result = subprocess.run(['patch', '--batch', '--forward', '-p1', '-d', str(directory)],
                            input=patch.read_text(), capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(f'Patch no longer applies to current source: {patch}\n{result.stdout}\n{result.stderr}')
    return target.read_text()


def compile_fixture(temp, name, text):
    source = temp / (name + '.cpp')
    binary = temp / name
    source.write_text(text)
    result = subprocess.run([os.environ.get('CXX', 'g++'), '-std=c++17', '-O0', '-Wall', '-Wextra',
                             str(source), '-o', str(binary)], capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(f'Fixture compilation failed: {name}\n{result.stderr}')
    return binary


CGROUP_PREFIX = r'''
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unistd.h>
static unsigned long long physical;
static const char *cg_v2, *cg_v1;
static long test_sysconf(int name) {
    if (name == _SC_PHYS_PAGES) return physical / 4096;
    if (name == _SC_PAGESIZE) return 4096;
    return -1;
}
#define sysconf test_sysconf
'''
CGROUP_MAIN = r'''
int main(int argc, char** argv) {
    if(argc != 5) return 2;
    physical = std::strtoull(argv[1], nullptr, 10);
    const size_t host = std::strtoull(argv[2], nullptr, 10);
    cg_v2 = argv[3]; cg_v1 = argv[4];
    std::printf("%zu %d\n", ram_bytes(), want_pack(host) ? 1 : 0);
}
'''

COPY_PREFIX = r'''
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
using __half = uint16_t;
constexpr int cudaMemcpyDeviceToDevice = 0;
struct Buffer {
    std::vector<uint8_t> bytes;
    size_t size;
    Buffer(size_t n, uint8_t fill): bytes(n+128, 0xa5),size(n) {
        std::fill(bytes.begin()+64,bytes.begin()+64+n,fill);
    }
    uint8_t* data() { return bytes.data()+64; }
    void guard() {
        for(size_t i=0;i<64;++i)
            if(bytes[i]!=0xa5 || bytes[64+size+i]!=0xa5) throw std::runtime_error("redzone changed");
    }
};
static std::vector<std::unique_ptr<Buffer>> buffers;
static size_t calls = 0;
static uint8_t* alloc(size_t n,uint8_t fill) {
    buffers.emplace_back(new Buffer(n,fill)); return buffers.back()->data();
}
static void bounds(const void* pointer,size_t size) {
    const uintptr_t p = reinterpret_cast<uintptr_t>(pointer);
    for(auto& b:buffers) {
        const uintptr_t begin=reinterpret_cast<uintptr_t>(b->data());
        if(p>=begin && p-begin<=b->size && size<=b->size-(p-begin)) return;
    }
    throw std::runtime_error("copy bounds exceeded");
}
static int cudaMemcpyAsync(void* dst,const void* src,size_t n,int,int) {
    bounds(dst,n);bounds(src,n);++calls;std::memcpy(dst,src,n);return 0;
}
static int cudaMemcpy2DAsync(void* dst,size_t dpitch,const void* src,size_t spitch,
                            size_t width,size_t height,int,int) {
    if(width>dpitch || width>spitch) throw std::runtime_error("copy width exceeds pitch");
    for(size_t r=0;r<height;++r) {
        auto* d=static_cast<uint8_t*>(dst)+r*dpitch;
        const auto* s=static_cast<const uint8_t*>(src)+r*spitch;
        bounds(d,width);bounds(s,width);++calls;std::memcpy(d,s,width);
    }
    return 0;
}
static int cudaStreamSynchronize(int) { return 0; }
#define CK(expr) do { if((expr)!=0) throw std::runtime_error("mock CUDA failure"); } while(0)
struct Geometry { int head_dim=256,n_head_kv=2,n_embd=3072,ssm_conv_channels=8,
                       ssm_d_conv=4,ssm_v_heads=2,ssm_state_size=4; };
struct Model { Geometry g; };
struct Engine {
    struct Sess {
        std::vector<float*> conv,S;
        std::vector<__half*> kc,vc;
        float* hlast=nullptr;
        int64_t pos=0; int32_t rdelta=0;
        std::vector<int> live,imgs;
    };
    Model model;Model* m=&model;
    std::vector<Sess> sess=std::vector<Sess>(2);
    int cur=1,ctx=257,st=0; int64_t pos=0;
    void load_cur() { pos=sess[cur].pos; }
'''
COPY_MAIN = r'''
};
static void require(bool value,const char* text) { if(!value) throw std::runtime_error(text); }
int main(int argc,char** argv) {
 try {
    if(argc!=2) return 2;
    const std::string mode=argv[1];
    Engine e;
    const auto& g=e.m->g;
    const size_t row=(size_t)e.ctx*g.head_dim*sizeof(__half);
    const size_t layer=row*g.n_head_kv;
    for(int s=0;s<2;++s) {
        auto& x=e.sess[s];const uint8_t fill=s?0xcc:0x37;
        x.conv.resize(14);x.S.resize(14);x.kc.resize(14);x.vc.resize(14);
        // One recurrent layer plus 13 attention layers, including the model MTP block.
        x.conv[0]=(float*)alloc(g.ssm_conv_channels*(g.ssm_d_conv-1)*sizeof(float),fill);
        x.S[0]=(float*)alloc(g.ssm_v_heads*g.ssm_state_size*g.ssm_state_size*sizeof(float),fill);
        for(int l=1;l<14;++l) {
            x.kc[l]=(__half*)alloc(layer,fill);x.vc[l]=(__half*)alloc(layer,fill);
        }
        x.hlast=(float*)alloc(g.n_embd*sizeof(float),fill);
    }
    auto& a=e.sess[0];auto& b=e.sess[1];
    a.pos=mode=="zero"?0:256;a.rdelta=7;a.live={1,2,3};a.imgs={4};
    if(mode=="self") {
        e.copy_session(0,0);require(calls==0,"self copy unexpectedly moved bytes");
    } else {
        e.copy_session(0,1);
        for(int l=1;l<14;++l) for(int v=0;v<2;++v) {
            const auto* data=reinterpret_cast<const uint8_t*>(v?b.vc[l]:b.kc[l]);
            for(int head=0;head<g.n_head_kv;++head) for(size_t i=0;i<row;++i) {
                const uint8_t want=i<(size_t)a.pos*g.head_dim*sizeof(__half)?0x37:0xcc;
                require(data[head*row+i]==want,"head pitch/width or untouched suffix incorrect");
            }
        }
        require(std::memcmp(a.conv[0],b.conv[0],g.ssm_conv_channels*(g.ssm_d_conv-1)*sizeof(float))==0,"recurrent conv changed");
        require(std::memcmp(a.S[0],b.S[0],g.ssm_v_heads*g.ssm_state_size*g.ssm_state_size*sizeof(float))==0,"recurrent state changed");
        require(std::memcmp(a.hlast,b.hlast,g.n_embd*sizeof(float))==0,"hidden state changed");
        require(b.pos==a.pos && b.rdelta==a.rdelta && b.live==a.live && b.imgs==a.imgs,"session metadata changed");
    }
    for(auto& buffer:buffers) buffer->guard();
    std::puts("COPY GEOMETRY PASS (host checked memcpy stubs only)");return 0;
 } catch(const std::exception& ex) { std::fprintf(stderr,"%s\n",ex.what());return 1; }
}
'''


class MemoryPatchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory(prefix='ornith-memory-patches-')
        cls.directory = Path(cls.temp.name)
        original = (SOURCE / REL).read_text()
        cgroup = patched_copy(cls.directory, ROOT / 'scripts/ornith_cgroup_policy.patch')
        fp16 = patched_copy(cls.directory, ROOT / 'scripts/ornith_fp16_candidate.patch')
        def cgroup_fixture(text):
            ram = function(text, 'size_t ram_bytes()')
            ram = ram.replace('"/sys/fs/cgroup/memory.max"', 'cg_v2')
            ram = ram.replace('"/sys/fs/cgroup/memory/memory.limit_in_bytes"', 'cg_v1')
            return CGROUP_PREFIX + ram + '\n' + function(text, 'bool want_pack(size_t host)') + CGROUP_MAIN
        cls.cgroup = compile_fixture(cls.directory, 'cgroup', cgroup_fixture(cgroup))
        cls.old_cgroup = compile_fixture(cls.directory, 'cgroup-negative-control', cgroup_fixture(original))
        cls.copy = compile_fixture(cls.directory, 'copy', COPY_PREFIX + function(fp16, 'void copy_session(int src, int dst)') + COPY_MAIN)
        cls.old_copy = compile_fixture(cls.directory, 'copy-negative-control', COPY_PREFIX + function(original, 'void copy_session(int src, int dst)') + COPY_MAIN)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def policy(self, v2=None, v1=None, physical=64*GIB, host=45_000_000_000, override=None, binary=None):
        case = Path(tempfile.mkdtemp(dir=self.directory))
        paths = [case / 'v2', case / 'v1']
        for path, value in zip(paths, (v2, v1)):
            if value is not None: path.write_text(str(value))
        env = dict(os.environ)
        env.pop('STRATA_Q36_PACK', None)
        if override is not None: env['STRATA_Q36_PACK'] = override
        result = subprocess.run([str(binary or self.cgroup), str(physical), str(host), *map(str, paths)],
                                env=env, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        return tuple(map(int, result.stdout.split()))

    def test_cgroup_limits_and_unlimited_fallback(self):
        for v2, v1, expected in [(44*GIB,None,(44*GIB,1)), ('max',None,(64*GIB,0)),
            (None,None,(64*GIB,0)), ('broken',None,(64*GIB,0)), (0,None,(64*GIB,0)),
            (128*GIB,None,(64*GIB,0)), (None,44*GIB,(44*GIB,1)),
            (None,9223372036854771712,(64*GIB,0)), (44*GIB,32*GIB,(32*GIB,1))]:
            with self.subTest(v2=v2,v1=v1): self.assertEqual(self.policy(v2,v1),expected)
        self.assertEqual(self.policy(44*GIB,physical=0),(44*GIB,1))

    def test_threshold_and_explicit_policy(self):
        limit = 44*GIB
        self.assertEqual(self.policy(limit,host=limit//4*3),(limit,0))
        self.assertEqual(self.policy(limit,host=limit//4*3+1),(limit,1))
        self.assertEqual(self.policy(limit,override='0'),(limit,0))
        self.assertEqual(self.policy(limit,host=1,override='1'),(limit,1))

    def test_cgroup_negative_control_exposes_original_bug(self):
        self.assertEqual(self.policy(44*GIB,binary=self.old_cgroup),(64*GIB,0))
        self.assertEqual(self.policy(44*GIB),(44*GIB,1))

    def test_fp16_copy_geometry(self):
        for mode in ('normal','zero','self'):
            with self.subTest(mode=mode):
                result = subprocess.run([str(self.copy),mode],capture_output=True,text=True)
                self.assertEqual(result.returncode,0,result.stderr)

    def test_copy_negative_control_detects_fp32_width_on_half_storage(self):
        result = subprocess.run([str(self.old_copy),'normal'],capture_output=True,text=True)
        self.assertEqual(result.returncode,1)
        self.assertIn('copy bounds exceeded',result.stderr)


if __name__ == '__main__':
    unittest.main()
