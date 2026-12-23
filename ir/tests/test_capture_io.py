import os
import struct
import tempfile
import unittest
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import capture_io as io

MAGIC = b'VJCAP\0\0\1'
def blob(data=b'abcd', *, opcode=9, dtype=1, output=0, flags=0, declared=None):
    n = len(data) if declared is None else declared
    record = struct.pack('<8IQ', 0, 3, 0, 7, output, opcode, dtype, flags, n) + data
    return MAGIC + struct.pack('<IIQ', 1, 1, len(data)) + record

class BridgeTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = os.path.join(self.tmp.name, 'capture')
    def write(self, data):
        with open(self.path, 'wb') as f: f.write(data)
        return self.path
    def test_roundtrip(self):
        p = self.write(blob())
        self.assertEqual(io.load_pair(p, p, [(0,3,0,7,0,9,1,4)]).status, 'equal')
    def test_both_omit_expected_record(self):
        p = self.write(blob())
        manifest = [(0,3,0,7,0,9,1,4), (0,3,0,7,1,9,0,4)]
        self.assertEqual(io.load_pair(p, p, manifest).status, 'misaligned')
    def test_corruption(self):
        good=blob()
        cases=[b'', b'X'+good[1:], good[:-1], good+b'x', blob(dtype=2), blob(opcode=77), blob(flags=2), blob(declared=0), blob(data=b'abc',output=1,dtype=0), blob(flags=1), MAGIC+struct.pack('<IIQ',1,4097,0), MAGIC+struct.pack('<IIQ',1,0,io.MAX_BYTES+1)]
        for data in cases:
            with self.subTest(case=cases.index(data)):
                with self.assertRaises(ValueError): io.load(self.write(data))
    def test_manifest_extent_and_opcode(self):
        p = self.write(blob())
        for m in [[(0,3,0,7,0,9,1,5)], [(0,3,0,7,0,1,1,4)]]:
            self.assertEqual(io.load_pair(p,p,m).status,'misaligned')
    def test_mask_and_first_bit(self):
        a=self.write(blob()); b=os.path.join(self.tmp.name,'b')
        with open(b,'wb') as f: f.write(blob(b'abkd'))
        r=io.load_pair(a,b,[(0,3,0,7,0,9,1,4)])
        self.assertEqual((r.status,r.key,r.byte,r.bit,r.detail),('different',(0,3,0,7,0),2,3,'data'))
    def test_mask_mismatch(self):
        def masked(mask):
            record=struct.pack('<8IQ',0,3,0,7,0,9,1,1,4)+b'abcd'+mask
            return MAGIC+struct.pack('<IIQ',1,1,8)+record
        a=self.write(masked(b'\xff'*4)); b=os.path.join(self.tmp.name,'b')
        with open(b,'wb') as f: f.write(masked(b'\xff\xfe\xff\xff'))
        r=io.load_pair(a,b,[(0,3,0,7,0,9,1,4)])
        self.assertEqual((r.status,r.byte,r.bit,r.detail),('different',1,0,'mask'))
    def test_sparse_limit(self):
        with open(self.path,'wb') as f: f.truncate(io._MAX_FILE+1)
        with self.assertRaises(ValueError): io.load(self.path)
    def test_real_cpp_bridge(self):
        root=os.environ.get('D01_CPP_BRIDGE')
        if not root: self.skipTest('set D01_CPP_BRIDGE to C++ fixture directory')
        m=[(0,3,0,7,0,9,1,40),(0,3,0,7,1,9,0,8)]
        a=os.path.join(root,'ref'); b=os.path.join(root,'inj')
        self.assertEqual(io.load_pair(a,a,m).status,'equal')
        r=io.load_pair(a,b,m)
        self.assertEqual((r.status,r.key,r.byte,r.bit,r.detail),('different',(0,3,0,7,0),5,3,'data'))
        quant = [(0,3,0,7,i,16,dtype,n) for i,(dtype,n) in enumerate([(1,40),(0,8),(0,160)])]
        r = io.load_pair(os.path.join(root,'quant'), os.path.join(root,'quant_changed'), quant)
        self.assertEqual((r.status,r.key,r.byte,r.bit,r.detail),('different',(0,3,0,7,2),159,7,'data'))

if __name__ == '__main__': unittest.main()
