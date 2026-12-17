"""Exercise review accounting on synthetic receipts without allocating accelerators."""
import json
import math
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

SCRIPTS=Path(__file__).resolve().parents[1]/"scripts"
sys.path.insert(0,str(SCRIPTS))
import v04_review_audit as audit

worker=audit.worker
train=audit.train
review=audit.review
ledger=audit.ledger
compare=runpy.run_path(str(SCRIPTS/"check-v04-hourly.py"))["compare"]


class ReviewAuditTests(unittest.TestCase):
    def setUp(self):
        tmp=TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        for obj,attr,value in [(worker,"RUNS",self.root/"runs"),(review,"PANEL",self.root/"panel.json"),
                                (ledger,"DIR",self.root)]:
            p=patch.object(obj,attr,value)
            p.start()
            self.addCleanup(p.stop)
        src,basis=review.inputs()
        scores={name:[dict(step=s,sequences=2479,residues=619581,residue_nll=2.4,k=j["k"],w=2)
                      for s in train.GRID] for name,j in src["jobs"].items()}
        self.panel=review.expand(src,basis,scores)
        names={}
        for group in (self.panel["jobs"],self.panel["reused"]):
            for n,v in group.items():
                j=v.get("spec",v)
                names[ledger.capacity.slot(j["route"],j["k"],j["seed"])]=n
        self.book=ledger.Ledger(self.root,ledger.capacity.build(),names,"test-panel")
        self.history={}

    def prepare(self,code):
        name=self.book.names[code]
        j=self.panel["jobs"].get(name) or self.panel["reused"][name]["spec"]
        identity=worker.ident(name,j,self.book.pin)
        folder=worker.RUNS/name
        folder.mkdir(parents=True,exist_ok=True)
        train.publish(folder/"identity.json",identity)
        return folder,identity["run_key"]

    def lease(self,code,action,key,status="passed",start=100.):
        role=code+"/"+action
        r=dict(role=role,name=self.book.names[code],attempt=1,run_key=key,uuid="dev-"+role,
               host="synthetic",pid=1,index=0,status=status,start=start,
               allowed_seconds=1000 if action=="train" else 300)
        if status!="running":
            r.update(end=start+36,gpu_hours=.01)
        self.history[role]=[r]

    def inspect(self,now=150):
        return audit.inspect(self.book,self.panel,self.history,now)

    def test_without_panel_never_reports_artificial_work(self):
        self.assertEqual(audit.collect(150,True),({},{},[],0.))
        (self.root/"lease-history.json").write_text("{}")
        with self.assertRaisesRegex(ValueError,"without a frozen"):
            audit.collect(150)

    def test_ready_roles_do_not_count_as_work(self):
        counts,rows,errors,hours=self.inspect()
        self.assertEqual((sum(counts.values()),errors,hours),(0,[],0.))
        self.assertEqual(sum(v["ready"]==["train"] for v in rows.values()),10)
        self.assertEqual(sum(v["ready"]==["eval-k1"] for v in rows.values()),2)
        self.assertEqual(sum(v["validations"] for v in rows.values()),0)

    def test_reused_pair_counts_only_one_extra_score(self):
        code="A-k4-s42"
        folder,key=self.prepare(code)
        best=self.panel["reused"][self.book.names[code]]["best"]
        r=dict(k=1,w=2,run_key=key,source=best,split="validation",residue_nll=2.5,ppl=math.exp(2.5),
               loop_minus_single=-.1,sequences=2479,residues=619581)
        train.publish(folder/"eval-k1.json",r)
        with self.assertRaisesRegex(ValueError,"Unaccounted"):
            self.inspect()
        self.lease(code,"eval-k1",key)
        counts,rows,errors,hours=self.inspect()
        self.assertEqual((sum(counts.values()),counts["review_same_weight"],errors,hours),(1,1,[],.01))
        self.assertEqual(rows[self.book.names[code]]["loop_minus_single"],-.1)
        for changed in (dict(k=2),dict(split="test"),dict(loop_minus_single=.1),dict(source=dict(best,step=4960))):
            train.publish(folder/"eval-k1.json",dict(r,**changed))
            with self.assertRaisesRegex(ValueError,"same-checkpoint"):
                self.inspect()

    def test_stale_lease_failed_and_partial_step_do_not_inflate_counts(self):
        code="A-k4-s43"
        folder,key=self.prepare(code)
        self.lease(code,"train",key,"running")
        r=dict(global_step=1,epoch=1,next_sample=32,sequences=32,k_train=4,learning_rate=train.protocol.lr(1,1e-4),
               backbone_lr=0,target_tokens=3232,residue_tokens=3200,sample_sha256="a"*64,training_nll=2.,
               loss_sum=6464,finished_at=121)
        (folder/"steps.jsonl").write_text(json.dumps(r)+"\n"+'{"global')
        counts,rows,errors,hours=self.inspect(422)
        self.assertEqual((counts["review_steps"],counts["review_sequences"],counts["review_residues"]),(1,32,3200))
        self.assertIn([self.book.names[code],"no review step for 300s"],errors)
        self.assertAlmostEqual(hours,322/3600)
        self.lease(code,"train",key,"failed")
        self.assertIn([code+"/train","last attempt failed"],self.inspect()[2])

    def test_same_seed_checks_both_depths(self):
        for k in (1,4):
            code=f"A-k{k}-s43"
            folder,key=self.prepare(code)
            self.lease(code,"train",key,"running")
            r=dict(global_step=1,epoch=1,next_sample=32,sequences=32,k_train=k,learning_rate=train.protocol.lr(1,1e-4),
                   backbone_lr=0,target_tokens=3232,residue_tokens=3200,sample_sha256=str(k)*64,training_nll=2.,
                   loss_sum=6464,finished_at=121)
            (folder/"steps.jsonl").write_text(json.dumps(r)+"\n")
        with self.assertRaisesRegex(ValueError,"Unmatched sequence order"):
            self.inspect()

    def test_validation_requires_matching_checkpoint_and_lease(self):
        code="A-k4-s43"
        folder,key=self.prepare(code)
        self.lease(code,"train",key,"running")
        ck=train.snapshot(folder,2480)
        ck.write_bytes(b"test")
        score=dict(run_key=key,step=2480,k=4,w=2,checkpoint=str(ck),sha256=audit.sha(ck),
                   budget_sha256=train.protocol.BUDGET,protocol=train.SOURCE["protocol"],residues=619581,
                   sequences=2479,residue_nll=2.4,ppl=math.exp(2.4),training_nll=2.45)
        val=train.score_path(folder,2480)
        train.publish(val,score)
        j=self.panel["jobs"][self.book.names[code]]
        audit.check_score(score,j,key,ck,2480,True)
        ck.write_bytes(b"other")
        with self.assertRaises(ValueError):
            audit.check_score(score,j,key,ck,2480,True)
        def fake_rows(path,*args):
            if path==folder:
                return dict(steps=2480,sequences=79320,residues=20000000),[]
            return dict(steps=0,sequences=0,residues=0),[]
        with patch.object(audit.audit,"log_rows",side_effect=fake_rows):
            with self.assertRaisesRegex(ValueError,"Unaccounted"):
                self.inspect()
            self.lease(code,"val-02480",key)
            self.assertEqual(self.inspect()[0]["review_validations"],1)
            val.unlink()
            with self.assertRaisesRegex(ValueError,"Missing result"):
                self.inspect()

    def test_stalled_one_while_another_advances(self):
        prev=dict(observed_at="before",counts={"review_steps":12},gpu_hours=1.,failure_receipts=[],
                  review_runs={"A":{"steps":6,"active":["train"]},"B":{"steps":6,"active":["train"]}})
        new=dict(prev,counts={"review_steps":15},review_runs=dict(prev["review_runs"],B={"steps":9,"active":["train"]}))
        outcome=compare(prev,new)
        self.assertEqual(outcome["state"],"advanced")
        self.assertTrue(outcome["diagnose"])
        self.assertEqual(outcome["unchanged_training_jobs"],["review/A"])
