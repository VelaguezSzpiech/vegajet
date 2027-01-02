#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Exercise only the CPU index parser and audit boundary. Never publish."""
from copy import deepcopy
import json
from pathlib import Path
import unittest

import bridge
from test_teacher import scratch


class Index(unittest.TestCase):
    @staticmethod
    def matrix():
        out={}
        for i,k in enumerate(bridge.roster()):
            out[k]=[[str(bridge.B/f"fixture-{i}-{j}"),f"{i*3+j:064x}"] for j in range(3)]
        return out

    def test_exact_pilot(self):
        matrix=self.matrix()
        self.assertEqual(bridge.index(bridge.encoded(matrix)),matrix)
        a,b,*_=matrix
        for change in (
                lambda x:x.pop(a),
                lambda x:x.update({"q07-heldout-packaging-parse":x.pop(a)}),
                lambda x:x[a].pop(),
                lambda x:x[a].append(["wrong","wrong"]),
                lambda x:x[a][0].__setitem__(0,x[b][2][0]),
                lambda x:x[a][0].__setitem__(1,x[b][1][1]),
                lambda x:x[a][0].__setitem__(0,"/tmp/uncontrolled"),
                lambda x:x[a][0].__setitem__(1,"recomputed"),
                lambda x:x[a][0].__setitem__(0,str(bridge.B)+"/../"+bridge.B.name+"/other")):
            trial=deepcopy(matrix)
            change(trial)
            with self.assertRaises(ValueError):
                bridge.index(bridge.encoded(trial))
        with self.assertRaises(ValueError):
            bridge.index(("{"+json.dumps(a)+":null,"+json.dumps(matrix)[1:]).encode())

    def test_external_review_binding(self):
        subject=bridge.digest(bridge.encoded(self.matrix()))
        with scratch() as temp:
            path=Path(temp)/"SYNTHETIC_TEST_ONLY"
            good=f"synthetic protocol input\nsubject {subject}\nVERDICT: PASS\n"
            path.write_text(good)
            pin=bridge.sha(path)
            bridge.audit(path,pin,subject)
            with self.assertRaises(ValueError):
                bridge.audit(path,pin,"0"*64)
            for bad in (good+"amended",good.replace("PASS","FAIL"),"VERDICT: PASS\n",
                        "VERDICT: FAIL\n"+good,good.replace(subject,"0"+subject)):
                path.write_text(bad)
                with self.assertRaises(ValueError):
                    bridge.audit(path,pin,subject)
                with self.assertRaises(ValueError):
                    bridge.audit(path,bridge.sha(path),subject)

    def test_incomplete_receipts_never_publish(self):
        with scratch() as temp:
            path=Path(temp)/"SYNTHETIC_TEST_ONLY"
            path.write_bytes(bridge.encoded(self.matrix()))
            with self.assertRaises((ValueError,FileNotFoundError)):
                bridge.review(path,bridge.sha(path))


if __name__=="__main__":
    unittest.main()
