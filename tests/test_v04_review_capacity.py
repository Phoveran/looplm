"""Budget accounting tests use synthetic attempts only and never acquire a GPU."""
from itertools import product
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
import v04_review_capacity as c


class ReviewCapacityTests(unittest.TestCase):
    def setUp(self):
        self.plan=c.build()
        self.ledger=c.reservations(self.plan)

    def test_workload(self):
        self.assertEqual(self.plan["new_training_runs"],10)
        self.assertEqual(self.plan["new_validation_scores"],100)
        self.assertEqual(self.plan["extra_single_evaluations"],6)
        self.assertAlmostEqual(self.plan["estimate_gpu_hours"],63.926895420074466)
        self.assertEqual(self.plan["review_limit_s"],88*3600)
        self.assertLessEqual(sum(self.ledger.values()),88*3600)
        for code in ("A-k4-s42","B-k2-s42"):
            self.assertEqual([n for n in self.ledger if n.startswith(code+"/")],[code+"/eval-k1"])

    def test_all_outcomes_have_same_resource_envelope(self):
        panel,values=c.review.inputs()
        for a,b in product(*[[n for n in panel["jobs"] if n.startswith(r+"-")] for r in "AB"]):
            scores={name:[dict(step=step,sequences=2479,residues=619581,
                               residue_nll=2.31 if name in (a,b) else 2.32)
                          for step in c.review.train.GRID] for name in panel["jobs"]}
            decision=c.review.expand(panel,values,scores)
            decision.update(script=c.PROTOCOL,basis=c.review.BASIS_PIN,review_gpu_hour_limit=88,
                            blind_reserved=24,validation_steps=c.review.train.GRID)
            slots=c.bind(self.plan,decision)
            self.assertEqual(len(slots),12)
            self.assertIn(a[:-3],slots["A-k4-s42"])
            self.assertIn(b[:-3],slots["B-k2-s42"])
            decision["jobs"].popitem()
            with self.assertRaises(ValueError):
                c.bind(self.plan,decision)

    def test_parallel_commitments_do_not_exceed_cap(self):
        for order in (list(self.ledger),list(reversed(self.ledger))):
            history={}
            for key in order:
                limit=c.available_seconds(self.plan,key,history)
                self.assertGreaterEqual(limit,self.ledger[key])
                history[key]=[dict(attempt=1,allowed_seconds=limit,status="running",start=0)]
            self.assertLessEqual(sum(r[0]["allowed_seconds"] for r in history.values()),88*3600)
            with self.assertRaises(ValueError):
                c.available_seconds(self.plan,order[-1],history)

    def test_spare_is_released_and_retry_is_charged(self):
        task="A-k4-s43/train"
        one="B-k1-s44/train"
        before=c.available_seconds(self.plan,task,{})
        passed=dict(attempt=1,start=10,end=110,status="passed",allowed_seconds=self.ledger[one])
        self.assertEqual(c.available_seconds(self.plan,task,{one:[passed]}),41400)
        failed=dict(passed,status="failed",allowed_seconds=self.ledger[task])
        self.assertEqual(c.available_seconds(self.plan,task,{task:[failed]}),before-100)
        with self.assertRaises(ValueError):
            c.available_seconds(self.plan,one,{one:[passed]})

    def test_validation_retry_and_invalid_attempts(self):
        key="A-k4-s42/eval-k1"
        row=dict(attempt=1,start=1,end=80.2,status="failed",allowed_seconds=300)
        self.assertEqual(c.available_seconds(self.plan,key,{key:[row]}),220)
        for bad in (dict(row,end=302),dict(row,end=0),dict(row,status="running"),
                    dict(row,allowed_seconds=301),dict(row,attempt=2)):
            with self.assertRaises(ValueError):
                c.available_seconds(self.plan,key,{key:[bad]})
        with self.assertRaises(ValueError):
            c.available_seconds(self.plan,"A-k4-s42/train",{})
