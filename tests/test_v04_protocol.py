"""Metadata-only tests for v04's matched-compute data comparison."""
from collections import Counter
from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
import v04_scale_protocol as p


class DataProtocolTests(unittest.TestCase):
    def setUp(self):
        self.b=p.read(p.ROOT/p.SCALE/"budget.json")
        self.spec=p.read(p.ROOT/p.OUT/"screen/budget.json")
        self.selected=p.read(p.ROOT/p.OUT/"screen/final-audit.json")
        self.jobs=p.design(self.b,self.spec,self.selected)

    def test_base_and_expanded_identical_batches(self):
        for size in (99150,793200):
            counts=Counter()
            samples=0
            previous=0
            for step in range(1,24801):
                epoch,lo,hi=p.positions(step,size)
                self.assertEqual(lo,previous%size)
                self.assertEqual((epoch-1)*size+lo,samples)
                counts[hi-lo]+=1
                previous=hi
                samples+=hi-lo
                if step%2480==0:
                    self.assertEqual(samples,step//2480*79320)
            self.assertEqual(counts,{32:24760,22:40})
            self.assertEqual(samples,793200)

    def test_wrong_grid_or_budget(self):
        for key,bad in (("chosen_multiple",4),("validation_steps",[24800]),("target_exposure",200000000)):
            with self.assertRaises(ValueError):
                p.design(dict(self.b,**{key:bad}),self.spec,self.selected)
        altered=deepcopy(self.selected)
        altered["stages_ab"]["A"]="frozen-kd-w2-k2"
        with self.assertRaises(ValueError):
            p.design(self.b,self.spec,altered)

    def test_learning_rate_and_step_bounds(self):
        self.assertEqual(p.lr(1240,1e-4),1e-4)
        self.assertEqual(p.lr(1241,1e-4),1e-4)
        self.assertGreater(p.lr(24800,1e-4),0)
        for step in (0,24801):
            with self.assertRaises(ValueError):
                p.positions(step,99150)

    def test_ties_and_incomplete_scores(self):
        scores={k:[dict(step=s,residue_nll=2.3,training_nll=s,sequences=2479,residues=619581)
                   for s in reversed(p.STEP_GRID)] for k in self.jobs}
        self.assertEqual(p.winners(self.jobs,scores),dict(A="A-base-ce-s42",B="B-base-kd-s42"))
        self.assertEqual(p.gate_scores(scores["A-base-ce-s42"])["step"],2480)
        scores["A-expanded-kd-s42"][0]["residue_nll"]=2.2
        self.assertEqual(p.winners(self.jobs,scores)["A"],"A-expanded-kd-s42")
        scores["B-base-kd-s42"].pop()
        with self.assertRaises(ValueError):
            p.winners(self.jobs,scores)

    def test_bad_scores(self):
        rows=[dict(step=s,residue_nll=2.3,sequences=2479,residues=619581) for s in p.STEP_GRID]
        for change in ({"residue_nll":float("nan")},{"residues":0},{"step":24800}):
            with self.assertRaises(ValueError):
                p.gate_scores([dict(rows[0],**change)]+rows[1:])
