"""Synthetic checks of sharding, prefix comparison and the teacher cost ceiling."""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
import v04_scale_teacher as t


class TeacherTests(unittest.TestCase):
    def test_only_new_rows_partitioned_once(self):
        spans=[t.bounds(i) for i in range(t.PARTS)]
        self.assertEqual(spans[0][0],0)
        self.assertEqual(spans[-1][1],694050)
        self.assertTrue(all(a[1]==b[0] for a,b in zip(spans,spans[1:])))
        self.assertLessEqual(max(b-a for a,b in spans)-min(b-a for a,b in spans),1)
        self.assertEqual(t.ADDED+99150,793200)
        for bad in (-1,64):
            with self.assertRaises(ValueError):
                t.bounds(bad)

    def test_probe_errors_and_source_mismatch(self):
        lo,hi=t.bounds(1)
        n=hi-lo
        h=dict(source={"teacher":"foo"},part=1,range=[lo,hi],computed=n,vocab=32,dtype="float32",residues=n*200,
               attempt=1,probes=[0,n//2,n-1],max_abs=[0.,0.001,0.0001])
        t.validate_header(h,1,h["source"])
        for bad in ({"max_abs":[0.,float("nan"),0.]},{"max_abs":[0.,0.0011,0.]},{"computed":n-1},
                    {"source":{"teacher":"different"}},{"probes":[0,0,0]},{"residues":n*514}):
            with self.assertRaises(ValueError):
                t.validate_header(dict(h,**bad),1,h["source"])

    def test_attempts_are_cumulative(self):
        old=dict(part=2,attempt=1,status="failed",start=5,end=105.5,script=t.sha(t.__file__))
        self.assertEqual(t.allowance([old],2),t.LIMIT-101)
        for status in ("passed","running"):
            with self.assertRaises(ValueError):
                t.allowance([dict(old,status=status)],2)
        with self.assertRaises(ValueError):
            t.allowance([old],3)
        self.assertLess(t.PARTS*t.LIMIT/3600+43.49,70.4)

    def test_new_order_preserves_all_offsets(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("Requires the project environment")
        with patch.object(t,"bounds",return_value=(1,4)):
            new=np.array([1,3,5,9],dtype=np.int64)
            lengths=np.arange(10)+50
            rows,endpoints,pin=t.part_info(1,new,lengths)
            self.assertEqual(list(rows),[3,5,9])
            self.assertEqual(list(endpoints),[0,53,108,167])
            self.assertNotEqual(pin,t.part_info(1,new,lengths+1)[2])

    def test_cache_excludes_old_rows_padding_and_eos(self):
        try:
            import numpy as np
            import torch
        except ImportError:
            self.skipTest("Requires project numpy and torch")
        from tempfile import TemporaryDirectory
        from types import SimpleNamespace
        def dummy(x,**kwargs):
            return SimpleNamespace(logits=x.unsqueeze(-1).float().expand(-1,-1,32))
        rows=[[3]+[5+i]*n+[4] for i,n in enumerate((51,53,50,62,55))]
        ids=np.array(sum(rows,[]),dtype=np.int32)
        off=np.cumsum([0]+list(map(len,rows)))
        new=np.array([0,2,4])
        with TemporaryDirectory() as d,patch.multiple(t,create=True,DIR=Path(d),SOURCE={"test":"fp32"},
                NEW=new,OFF=off,IDS=ids,LENGTHS=np.diff(off)-2),patch.object(t,"bounds",return_value=(0,3)), \
                patch.object(torch.Tensor,"cuda",lambda self:self):
            t.calculate(0,dummy,1,"synthetic")
            h=t.check_part(0,t.SOURCE)
            self.assertEqual(h["residues"],156)
            self.assertEqual(h["max_abs"],[0.,0.,0.])
            data=np.load(t.DIR/t.tag(0)/"values.npy",allow_pickle=False)
            self.assertEqual(data.shape,(156,32))
            self.assertEqual(list(data[:,0]),sum([rows[i][:-2] for i in new],[]))
