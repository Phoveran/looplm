"""Synthetic fixtures for common-step checks and distinct same-weight replay."""
from copy import deepcopy
import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
import v04_review_grid as grid


class ReviewGridTests(unittest.TestCase):
    def setUp(self):
        src,basis=grid.review.inputs()
        scores={k:[dict(step=s,sequences=2479,residues=619581,residue_nll=2.4)
                   for s in grid.train.GRID] for k in src["jobs"]}
        self.panel=grid.review.expand(src,basis,scores)
        self.loop=dict(step=2480,k=4,w=2,residue_nll=2.3,ppl=math.exp(2.3),sequences=2479,
                       residues=619581,run_key="loop",checkpoint="loop.pt")
        self.single=dict(self.loop,k=1,residue_nll=2.31,ppl=math.exp(2.31),run_key="single",checkpoint="single.pt")

    def test_all_ten_role_receipts_and_reuse(self):
        roles=grid.eligible(self.panel,{},2480)
        self.assertEqual(len(roles),10)
        self.assertNotIn("A-k4-s42/val-02480",roles)
        self.assertNotIn("B-k2-s42/val-02480",roles)
        history={r:[dict(status="passed")] for r in roles}
        self.assertEqual(grid.eligible(self.panel,history,2480),[])
        history[roles[-1]].append(dict(status="failed"))
        self.assertEqual(grid.eligible(self.panel,history,2480),[roles[-1]])
        self.assertEqual(grid.eligible(self.panel,history,0),["A-k4-s42/eval-k1","B-k2-s42/eval-k1"])

    def test_different_step_weight_and_population_rejected(self):
        row=grid.compare(self.loop,self.single,4,2480,False)
        self.assertAlmostEqual(row["loop_minus_single"],-.01)
        for bad in (dict(step=4960),dict(k=2),dict(run_key="loop"),dict(checkpoint="loop.pt"),
                    dict(residues=619580),dict(ppl=12)):
            with self.assertRaises(ValueError):
                grid.compare(self.loop,dict(self.single,**bad),4,2480,False)

    def test_replay_requires_the_same_selected_source(self):
        single=dict(self.single,source=deepcopy(self.loop),split="validation")
        self.assertAlmostEqual(grid.compare(self.loop,single,4,2480,True)["loop_minus_single"],-.01)
        single["source"]["step"]=4960
        with self.assertRaises(ValueError):
            grid.compare(self.loop,single,4,2480,True)

    def test_repeated_roles_rejected(self):
        self.panel["pairs"][0]=deepcopy(self.panel["pairs"][1])
        with self.assertRaises(ValueError):
            grid.eligible(self.panel,{},2480)
