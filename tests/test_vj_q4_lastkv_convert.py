# SPDX-License-Identifier: AGPL-3.0-only
from pathlib import Path
import json
import os
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tools.q4.lastkv import convert as c


def mk_gguf(path,entries,block_count=41,tag=c.TAG):
    g=c.gg
    kv=[("general.architecture",8,g._pack_str("qwen4exp")),("general.name",8,g._pack_str(tag)),
        ("qwen4exp.block_count",4,struct.pack("<I",block_count))]
    with path.open("wb") as f:
        f.write(b"GGUF"+struct.pack("<IQQ",3,len(entries),len(kv)))
        for k,t,v in kv: f.write(g._pack_str(k)+struct.pack("<I",t)+v)
        offset=0
        for n,dims,ty,raw in entries:
            f.write(g._pack_str(n)+struct.pack("<I",len(dims))+struct.pack(f"<{len(dims)}Q",*dims)+struct.pack("<IQ",ty,offset))
            offset=g.align_up(offset+len(raw),32)
        for n,dims,ty,raw in entries:
            f.write(bytes(-f.tell()%32)+raw)


class Converted(unittest.TestCase):
    def test_all_shapes_and_fusions(self):
        exp=c.expected()
        self.assertEqual(len(exp),912)
        self.assertEqual(exp["blk.0.attn_qkv_gate.weight"],[2048,12288])
        self.assertEqual(exp["blk.0.ssm_beta_alpha.weight"],[2048,64])
        self.assertEqual(exp["blk.40.nextn.eh_proj.weight"],[4096,2048])
        self.assertEqual(exp[c.PLE],[128,160003584])
        self.assertEqual(exp["blk.3.indexer.k_proj.weight"], [2048,128])
        self.assertNotIn("blk.0.indexer.k_proj.weight",exp)
        for n,k in [("blk.0.ffn_up_exps.weight",12),("blk.0.ffn_down_exps.weight",13),
                    ("blk.0.ssm_out.weight",8),("blk.3.indexer.q_proj.weight",30)]:
            self.assertEqual(c.wanted(n,exp[n]),k)

    def test_split_stream_and_verify_noncopy_float(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);src=root/"in";ple=root/"ple";gpu=root/"gpu"
            entries=[("blk.3.indexer.q_proj.weight",[2,2],0,struct.pack("<4f",1.,-.5,3.,4.)),
                     ("blk.0.ffn_gate_inp.weight",[2,2],30,struct.pack("<4H",0x3f80,0xbf80,0x4000,0x4040)),
                     (c.PLE,[32,1],8,bytes(range(34)))]
            mk_gguf(src,entries)
            h=c.gg.parse_gguf_header(src)
            fake={n:dims for n,dims,_,_ in entries}
            with patch.object(c,"expected",return_value=fake):
                tab=c.validate(h,True)
            c.transcribe(src,gpu,h,[v for k,v in tab.items() if k!=c.PLE]);c.transcribe(src,ple,h,[tab[c.PLE]])
            gh=c.gg.parse_gguf_header(gpu);ph=c.gg.parse_gguf_header(ple)
            self.assertEqual(c.gg.read_tensor_payload(ple,ph,c.PLE),bytes(range(34)))
            self.assertEqual([x.ggml_type for x in gh.tensors],[30,0])
            self.assertEqual(c.gg.read_tensor_payload(gpu,gh,entries[0][0]),struct.pack("<4H",0x3f80,0xbf00,0x4040,0x4080))
            self.assertEqual(struct.unpack("<4f",c.gg.read_tensor_payload(gpu,gh,entries[1][0])),(1,-1,2,3))
            with self.assertRaises(FileExistsError): c.transcribe(src,ple,h,[tab[c.PLE]])

    def test_fails_closed_on_shape_quant_or_substitution(self):
        with tempfile.TemporaryDirectory() as d:
            src=Path(d)/"tiny"
            name="blk.0.ffn_down_exps.weight"
            for wanted,typ,tag in [([512,1,1],14,c.TAG),([256,1,1],8,c.TAG),([256,1,1],13,"stock")]:
                mk_gguf(src,[(name,[256,1,1],typ,bytes(c.gg.tensor_nbytes([256,1,1],typ)))],tag=tag)
                with patch.object(c,"expected",return_value={name:wanted}),self.assertRaises(ValueError):
                    c.validate(c.gg.parse_gguf_header(src),True)

    def test_plan_needs_no_model_checkout_or_output(self):
        with tempfile.TemporaryDirectory() as d:
            folder=Path(d)/"does-not-exist"
            v=json.loads(subprocess.check_output([sys.executable,"-B","-m","tools.q4.lastkv.convert",
                "--checkpoint",str(folder),"--llama",str(folder),"--out",str(folder)],cwd=ROOT))
            self.assertFalse(folder.exists());self.assertEqual(v["loader_tensor_count"],912)
            self.assertFalse(v["runtime_qualified"])


if __name__=="__main__":unittest.main()
