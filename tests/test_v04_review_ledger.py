"""Synthetic concurrent lease, retry and paired-curve checks. No shared device access."""
import io
import json
from pathlib import Path
import sys
import unittest
from concurrent.futures import ThreadPoolExecutor
from tempfile import TemporaryDirectory
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
import v04_review_ledger as li
import v04_scale_curve as curve


class LeaseTests(unittest.TestCase):
    def setUp(self):
        self.tmp=TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.plan=li.capacity.build()
        self.names={k:"test-"+k for k in self.plan["slots"]}
        self.ledger=li.Ledger(self.tmp.name,self.plan,self.names,"decision")
        self.role="B-k2-s42/eval-k1"

    def summary(self):
        return li.summarize(self.ledger.snapshot()["history"],self.plan,self.names,150)

    def test_missing_panel_is_fail_closed(self):
        with patch.object(li.review,"PANEL",Path(self.tmp.name)/"missing"):
            with self.assertRaisesRegex(ValueError,"not frozen"):
                li.admitted()
        self.assertFalse(self.ledger.path.exists())

    def test_concurrent_publish(self):
        keys=[k for k in li.capacity.reservations(self.plan) if k.endswith("/train")]
        with ThreadPoolExecutor(max_workers=10) as pool:
            pending=list(pool.map(lambda x:self.ledger.begin(x[1],x[0],"gpu"+str(x[0]),"key"),enumerate(keys)))
            list(pool.map(self.ledger.finish,pending))
        state=self.ledger.snapshot()["history"]
        self.assertEqual(set(state),set(keys))
        self.assertEqual(self.summary()["passed"],10)
        with self.assertRaises(ValueError):
            self.ledger.begin(keys[0],0,"gpu0","key")

    def test_interrupted_role(self):
        with patch.object(li.time,"time",side_effect=[100,111,120,129]):
            first=self.ledger.begin(self.role,0,"gpu0","key")
            self.ledger.finish(first,"synthetic interruption")
            second=self.ledger.begin(self.role,1,"gpu1","key")
            self.assertEqual(second["allowed_seconds"],289)
            self.ledger.finish(second)
        out=self.summary()
        self.assertEqual(out["passed"],1)
        self.assertEqual(out["attempts"],2)
        self.assertAlmostEqual(out["gpu_hours"],20/3600)
        self.assertFalse(out["problems"])

    def test_overlap_and_stale_owner(self):
        lease=self.ledger.begin(self.role,0,"gpu","key")
        with self.assertRaises(ValueError):
            self.ledger.begin("A-k4-s42/eval-k1",0,"gpu","other")
        with self.assertRaises(ValueError):
            self.ledger.finish(dict(lease,pid=1))
        self.assertEqual(self.ledger.snapshot()["history"][self.role][0],lease)
        self.ledger.finish(lease)

    def test_overrun_charged_and_cannot_retry(self):
        with patch.object(li.time,"time",side_effect=[100,404]):
            lease=self.ledger.begin(self.role,0,"gpu","key")
            self.assertEqual(self.ledger.finish(lease)["status"],"failed")
        self.assertAlmostEqual(self.summary()["gpu_hours"],304/3600)
        self.assertIn([self.role,"lease expired"],self.summary()["problems"])
        with self.assertRaises(ValueError):
            self.ledger.begin(self.role,0,"gpu","key")

    def test_identity_change(self):
        lease=self.ledger.begin(self.role,0,"gpu","key")
        self.ledger.finish(lease,"error")
        with self.assertRaises(ValueError):
            self.ledger.begin(self.role,1,"gpu1","other")
        self.ledger.pin="changed"
        with self.assertRaises(ValueError):
            self.ledger.snapshot()


class CurveTests(unittest.TestCase):
    def test_normalization_and_incomplete_line(self):
        j=dict(full=True,k=2,kd=True,sequences=99150)
        def row(n,res,ce):
            return dict(global_step=n,epoch=1,next_sample=32*n,residue_tokens=res,sequences=32,
                        target_tokens=res+32,k_train=2,loss_sum=(res+32)*ce,training_nll=ce,
                        residue_kl_sum=res/2,objective_mean=.5*ce+1,sample_sha256="a"*64,
                        learning_rate=curve.train.protocol.lr(n,1e-4),backbone_lr=curve.train.protocol.lr(n,1e-5))
        first,second=row(1,1600,2),row(2,3200,3)
        def stream(r,line_end=b"\n"):
            return io.BytesIO(json.dumps(first).encode()+b"\n"+json.dumps(r).encode()+line_end)
        actual=curve.interval(stream(second),0,2,j)
        self.assertAlmostEqual(actual["train_nll_including_eos"],(1632*2+3232*3)/4864)
        for x in (stream(second,b""),stream(dict(second,objective_mean=0)),stream(dict(second,global_step=3))):
            with self.assertRaises(ValueError):
                curve.interval(x,0,2,j)

    def test_complete_pairs_only(self):
        panel=curve.train.admission()
        v={n:2.+.2*j["kd"]-.1*(j["pool"]=="expanded") for n,j in panel["jobs"].items()}
        c=curve.contrast(v)
        self.assertAlmostEqual(c["A_base_kd_minus_ce"],.2)
        self.assertAlmostEqual(c["B_kd_expanded_minus_base"],-.1)
        v.popitem()
        with self.assertRaises(ValueError):
            curve.contrast(v)
