"""Synthetic comparisons for the admission gate. Never open the blind set or run a model."""
from copy import deepcopy
from itertools import product
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
import v04_review_protocol as review
from v04_review_basis import check_basis,publish_once


class ReviewProtocolTests(unittest.TestCase):
    def setUp(self):
        self.panel,self.init=review.inputs()
        self.jobs=self.panel["jobs"]
        self.scores={n:[dict(step=s,sequences=2479,residues=619581,residue_nll=2.4)
                        for s in review.train.GRID] for n in self.jobs}

    def test_all_eight_winner_combinations(self):
        options=[[n for n in self.jobs if n.startswith(route+"-")] for route in ("A","B")]
        self.assertEqual([len(x) for x in options],[4,2])
        for a,b in product(*options):
            scores=deepcopy(self.scores)
            for n in (a,b):
                scores[n][4]["residue_nll"]=2.21
            plan=review.expand(self.panel,self.init,scores)
            self.assertEqual(plan["winners"],{"A":a,"B":b})
            self.assertEqual(len(plan["jobs"]),10)
            self.assertEqual(len(plan["pairs"]),6)
            self.assertEqual(len(plan["reused"]),2)
            specs=dict(plan["jobs"])
            for name,r in plan["reused"].items():
                self.assertEqual(r["spec"]["seed"],42)
                self.assertEqual(r["best"]["step"],12400)
                self.assertEqual(r["final"]["step"],24800)
                specs[name]=r["spec"]
            for pair in plan["pairs"]:
                one,many=specs[pair["single"]],specs[pair["loop"]]
                self.assertEqual(one,dict(many,k=1))
                self.assertEqual(pair["same_weight_eval"],[1,many["k"]])
                self.assertEqual(one["initial_adapter"],self.init[str(one["seed"])]["initial_adapter"])
                self.assertEqual(many["k"],4 if pair["route"]=="A" else 2)

    def test_ties_and_early_selection(self):
        x=review.expand(self.panel,self.init,self.scores)
        self.assertEqual(x["winners"],dict(A="A-base-ce-s42",B="B-base-kd-s42"))
        self.assertTrue(all(r["best"]["step"]==2480 for r in x["reused"].values()))
        self.scores["B-expanded-kd-s42"].pop()
        with self.assertRaises(ValueError):
            review.expand(self.panel,self.init,self.scores)

    def test_reject_missing_or_duplicate_seed(self):
        for field in ("initial_adapter","sampler","initial_base"):
            values=deepcopy(self.init)
            values["44"][field]="changed" if field=="initial_base" else values["43"][field]
            with self.assertRaises(ValueError):
                check_basis(self.panel,values)
        self.init["43"]["sampler"]["base"]["grid"][3]["total_seen"]+=1
        with self.assertRaises(ValueError):
            check_basis(self.panel,self.init)

    def test_no_active_or_partial_trajectories(self):
        rows={n:dict(active=[],steps=24800,checkpoints=10,validations=10,sequences=793200,
                     residues=review.train.TOTAL[j["pool"]]) for n,j in self.jobs.items()}
        counts=dict(scale_data_trained=6,scale_data_selected=6,scale_data_validations=60,scale_data_steps=148800,
                    scale_data_checkpoints=60,scale_data_sequences=6*793200,
                    scale_data_residues=3*(200025424+199683814))
        winners=dict(A="A-base-ce-s42",B="B-base-kd-s42")
        review.complete(counts,rows,[],winners,self.jobs)
        for k in counts:
            bad=dict(counts)
            bad[k]-=1
            with self.assertRaises(ValueError):
                review.complete(bad,rows,[],winners,self.jobs)
        with self.assertRaises(ValueError):
            review.complete(counts,rows,["failed"],winners,self.jobs)
        rows[winners["B"]]["active"]=["val-24800"]
        with self.assertRaises(ValueError):
            review.complete(counts,rows,[],winners,self.jobs)

    def test_immutable_evidence(self):
        with TemporaryDirectory() as folder:
            f=Path(folder)/"test.json"
            publish_once(f,{"a":1})
            publish_once(f,{"a":1})
            with self.assertRaises(ValueError):
                publish_once(f,{"a":2})
            self.assertEqual(review.read(f),{"a":1})
