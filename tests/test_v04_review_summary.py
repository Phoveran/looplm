"""Validation-only fixtures for seed matching, reuse, selection and NLL direction."""
from copy import deepcopy
import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
import v04_review_summary as summary


class ReviewSummaryTests(unittest.TestCase):
    def setUp(self):
        self.ref=summary.references()
        panel,values=summary.review.inputs()
        scores={n:[dict(step=s,residue_nll=2.4,sequences=2479,residues=619581)
                   for s in summary.train.GRID] for n in panel["jobs"]}
        self.panel=summary.review.expand(panel,values,scores)
        self.choices,self.same={},{}
        self.specs={**self.panel["jobs"],**{n:v["spec"] for n,v in self.panel["reused"].items()}}
        for name,j in self.specs.items():
            best=2.20+.01*(j["seed"]-42)+.02*(j["k"]==1)
            def result(s,nll):
                return dict(run_key=name,k=j["k"],w=2,sequences=2479,residues=619581,step=s,residue_nll=nll)
            first=result(2480,best)
            self.choices[name]=dict(best=first,final=result(24800,best+.1),
                                    curve=[best,best]+[best+.1]*8,run_key=name)
            if j["k"]>1:
                self.same[name]=dict(source=deepcopy(first),run_key=name,k=1,w=2,split="validation",
                    residue_nll=best-.01,ppl=math.exp(best-.01),loop_minus_single=.01,sequences=2479,residues=619581)

    def pairs(self):
        return summary.paired_rows(self.panel,self.choices,self.same,self.ref)

    def test_correct_directions_and_average_before_ppl(self):
        rows=self.pairs()
        groups=summary.aggregate(rows,self.ref)
        for g in groups.values():
            self.assertAlmostEqual(g["loop_minus_same_weight_k1"],.01)
            self.assertAlmostEqual(g["loop_minus_trained_k1"],-.02)
            self.assertAlmostEqual(g["loop_best"]["residue_nll"],2.21)
            self.assertAlmostEqual(g["loop_final"]["residue_nll"],2.31)
            self.assertAlmostEqual(g["loop_best"]["ppl"],math.exp(2.21))
            self.assertEqual(g["loop_lowest_validation_seeds"],[42])
            self.assertAlmostEqual(g["loop_minus_v03"],2.21-self.ref["v03_loop_k2"])

    def test_missing_or_switched_pair(self):
        original=deepcopy(self.panel)
        self.panel["pairs"].pop()
        with self.assertRaises(ValueError):
            self.pairs()
        self.panel=original
        a,b=self.panel["pairs"][:2]
        a["single"],b["single"]=b["single"],a["single"]
        with self.assertRaisesRegex(ValueError,"Unmatched"):
            self.pairs()

    def test_same_weight_does_not_accept_reselected_best(self):
        key=next(iter(self.same))
        self.same[key]["source"]["step"]=4960
        with self.assertRaisesRegex(ValueError,"same-checkpoint"):
            self.pairs()

    def test_best_tie_must_be_earliest(self):
        key=self.panel["pairs"][0]["single"]
        self.choices[key]["best"]["step"]=4960
        with self.assertRaisesRegex(ValueError,"Invalid selected"):
            self.pairs()

    def test_denominator_guard_and_tied_seeds(self):
        ref=dict(self.ref,small=self.ref["medium"])
        self.assertIsNone(summary.metrics(2.2,ref)["gap_fraction"])
        pairs=self.pairs()
        pairs["A"][43]["loop_best"]=pairs["A"][42]["loop_best"]
        self.assertEqual(summary.aggregate(pairs,self.ref)["A"]["loop_lowest_validation_seeds"],[42,43])
        pairs["A"].pop(44)
        with self.assertRaises(ValueError):
            summary.aggregate(pairs,self.ref)

    def test_completed_trajectories_and_no_double_count(self):
        rows={}
        for n,j in self.specs.items():
            reused=n in self.panel["reused"]
            rows[n]=dict(active=[],ready=[],reused=reused,same_weight=j["k"]>1,steps=0 if reused else 24800,
                         validations=0 if reused else 10,checkpoints=0 if reused else 10)
        counts=dict(review_steps=248000,review_validations=100,review_checkpoints=100,review_trained=10,
                    review_selected=10,review_same_weight=6,review_sequences=7932000,
                    review_residues=sum(summary.train.TOTAL[j["pool"]] for j in self.panel["jobs"].values()))
        summary.complete(counts,rows,[],61.,self.panel)
        for key in counts:
            with self.assertRaises(ValueError):
                summary.complete(dict(counts,**{key:counts[key]-1}),rows,[],61.,self.panel)
        for errors,hours in [([],88.01),(["missing"],61.)]:
            with self.assertRaises(ValueError):
                summary.complete(counts,rows,errors,hours,self.panel)
        name=next(iter(self.panel["reused"]))
        rows[name]["steps"]=24800
        with self.assertRaises(ValueError):
            summary.complete(counts,rows,[],61.,self.panel)
