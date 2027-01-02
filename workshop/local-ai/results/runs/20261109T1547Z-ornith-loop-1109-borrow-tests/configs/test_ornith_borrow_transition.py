#!/usr/bin/env python3
"""CPU-only borrowed-slot transition test. Run after timing work finishes.

Extracts the real normal/cancel tails of Engine::process from original and patched
source into tiny host fixtures. Stubs require slot buffers before rebalance. This
checks transition order, not HIP events, GPU numerics or memory-copy correctness.
"""
from pathlib import Path
import subprocess
import tempfile
import unittest
from test_ornith_memory_patches import ROOT, SOURCE, REL, patched_copy, compile_fixture, function

PREFIX = r'''
#include <cstdio>
#include <stdexcept>
#include <string>
struct Model { bool hybrid=true; };
struct Fixture {
    Model model;Model* m=&model;
    bool borrowed=true, buffers_present=false;
    int restores=0,swaps=0,hybrid_swaps_after_prompt=2048;
    void restore_staging() {
        if(!borrowed) return;
        ++restores;borrowed=false;buffers_present=true;
    }
    void rebalance(int) {
        if(!buffers_present) throw std::runtime_error("rebalance on lent null slot buffers");
        ++swaps;
    }
    int transition(bool cancel) {
        const int i=4096,T=4096,n=12288;
        auto on_chunk=[&](int) { return !cancel; };
'''
SUFFIX = r'''
        return n;
    }
};
int main(int argc,char** argv) {
 try {
    if(argc!=2) return 2;
    const std::string mode=argv[1];Fixture f;
    if(mode=="nonhybrid") { f.m->hybrid=false;f.borrowed=false; }
    if(mode=="notborrowed") { f.borrowed=false;f.buffers_present=true; }
    const bool cancel=mode=="cancel";
    const int result=f.transition(cancel);
    if(result!=(cancel?8192:12288)) throw std::runtime_error("wrong processed token count");
    const int want_swaps=f.m->hybrid?1:0;
    const int want_restores=(mode=="normal"||mode=="cancel")?1:0;
    if(f.swaps!=want_swaps || f.restores!=want_restores)
        throw std::runtime_error("unexpected restore/rebalance count");
    std::puts("BORROW TRANSITION PASS (host order stub only)");return 0;
 } catch(const std::exception& ex) { std::fprintf(stderr,"%s\n",ex.what());return 1; }
}
'''


def fixture_source(text):
    marker = 'if (!on_chunk(i + T))'
    cancel = function(text, marker)
    after = text.index(marker) + len(cancel)
    normal_start = text.index('if (m->hybrid)', after)
    normal_end = text.index('return n;', normal_start)
    normal = text[normal_start:normal_end]
    return PREFIX + cancel + '\n' + normal + SUFFIX


class BorrowTransitionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory(prefix='ornith-borrow-transition-')
        directory = Path(cls.temp.name)
        original = (SOURCE / REL).read_text()
        patched = patched_copy(directory, ROOT / 'scripts/ornith_borrow_transition.patch')
        cls.fixed = compile_fixture(directory, 'borrow-fixed', fixture_source(patched))
        cls.original = compile_fixture(directory, 'borrow-original-negative', fixture_source(original))

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_borrowed_end_and_cancel_restore_before_swaps(self):
        for mode in ('normal','cancel','nonhybrid','notborrowed'):
            with self.subTest(mode=mode):
                result = subprocess.run([str(self.fixed),mode],capture_output=True,text=True)
                self.assertEqual(result.returncode,0,result.stderr)

    def test_original_negative_control_exposes_null_slot_swaps(self):
        for mode in ('normal','cancel'):
            with self.subTest(mode=mode):
                result = subprocess.run([str(self.original),mode],capture_output=True,text=True)
                self.assertEqual(result.returncode,1)
                self.assertIn('rebalance on lent null slot buffers',result.stderr)


if __name__ == '__main__':
    unittest.main()
