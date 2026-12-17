"""Regression checks for six-arm accounting and validation-only selection."""
import hashlib
import json
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory
import unittest

SCRIPTS=Path(__file__).resolve().parents[1]/"scripts"
sys.path.insert(0,str(SCRIPTS))
import v04_scale_training_audit as audit
import v04_scale_train as run
compare=runpy.run_path(str(SCRIPTS/"check-v04-hourly.py"))["compare"]


class ScaleRunTests(unittest.TestCase):
    def test_admission_and_total_budget(self):
        b=run.admission()
        jobs=b["jobs"]
        self.assertEqual(len({run.ident(n,j)["run_key"] for n,j in jobs.items()}),6)
        self.assertEqual(sum(j["steps"] for j in jobs.values()),148800)
        self.assertEqual(len(run.GRID),10)
        self.assertEqual(audit.RUNNER,run.sha(run.__file__))
        hours=run.read(run.teacher.MARK)["gpu_hours"]
        self.assertLessEqual(hours+6*(run.QUOTA["train"]+10*run.QUOTA["validation"])/3600,88)

    def test_joint_index(self):
        obj=run.JointTeacher.__new__(run.JointTeacher)
        obj.old,obj.prior=[1,-1,0],["first","second"]
        obj.which,obj.starts,obj.lengths=[-1,0,-1],[0,1,0],[1,2,1]
        obj.values=[list("abcd")]
        self.assertEqual([obj[i] for i in range(3)],["second",["b","c"],"first"])
        obj.which[1]=-1
        with self.assertRaises(ValueError):
            obj[1]

    def test_arm_specific_stall(self):
        prev=dict(counts={"scale_data_steps":7},observed_at="prior",gpu_hours=1,failure_receipts=[],
                  scale_runs={"A":{"active":["train"],"steps":3},"B":{"active":["train"],"steps":4}})
        current=dict(prev,counts={"scale_data_steps":10},scale_runs=dict(prev["scale_runs"],B={"active":["train"],"steps":7}))
        result=compare(prev,current)
        self.assertEqual(result["state"],"advanced")
        self.assertTrue(result["diagnose"])
        self.assertEqual(result["unchanged_training_jobs"],["scale/A"])

    def test_common_prefix(self):
        seen={}
        audit.check_common(seen,"base",[("a",1),("b",2)])
        audit.check_common(seen,"expanded",[("c",1)])
        audit.check_common(seen,"base",[("a",1)])
        for seq in [[("a",2)],[("b",1)]]:
            with self.assertRaises(ValueError):
                audit.check_common(seen,"base",seq)

    def test_attempts_and_double_claim(self):
        identity=dict(run_key="key",name="A")
        r=dict(identity,role="train",start=100,end=136,gpu_hours=.01,status="failed",attempt=1,
               uuid="gpu",allowed_seconds=41400)
        live=dict(identity,role="train",start=140,status="running",attempt=2,uuid="gpu",allowed_seconds=41364)
        with TemporaryDirectory() as d:
            f=Path(d)
            (f/"train.001.attempt.json").write_text(json.dumps(r))
            (f/"train.002.attempt.json").write_text(json.dumps(live))
            owners=set()
            h,active,_,errors=audit.leases(f,identity,212,owners)
            self.assertAlmostEqual(h,.03)
            self.assertEqual((active,errors),(["train"],[]))
            with self.assertRaises(ValueError):
                audit.leases(f,identity,212,owners)
            with self.assertRaises(ValueError):
                run.remaining([dict(r,status="passed")],"train",identity)
            self.assertEqual(run.remaining([r],"train",identity),41364)

    def test_partial_log_and_loss(self):
        j=dict(sequences=99150,k=4,kd=False,full=False)
        r=dict(global_step=1,epoch=1,next_sample=32,sequences=32,k_train=4,learning_rate=run.protocol.lr(1,1e-4),
               backbone_lr=0,target_tokens=3232,residue_tokens=3200,sample_sha256="a"*64,training_nll=2.,
               loss_sum=6464,finished_at=1)
        with TemporaryDirectory() as d:
            f=Path(d)/"steps.jsonl"
            f.write_text(json.dumps(r)+"\n"+'{"global')
            info,rows=audit.log_rows(f.parent,j,run.protocol,2)
            self.assertEqual((info["steps"],rows),(1,[("a"*64,3200)]))
            f.write_text(json.dumps(dict(r,loss_sum=6400))+"\n")
            with self.assertRaises(ValueError):
                audit.log_rows(f.parent,j,run.protocol,2)

    def test_sampler_rejects_changed_target_and_order(self):
        try:
            import numpy as np
            import torch
        except ImportError:
            self.skipTest("CPU torch/numpy required")
        j=dict(sequences=99150,k=2,kd=True,full=True)
        batch=next(run.protocol.order_stream(99150,42))
        lengths=np.full(99150,100)
        r=dict(global_step=1,epoch=1,next_sample=32,sequences=32,k_train=2,learning_rate=run.protocol.lr(1,1e-4),
               backbone_lr=run.protocol.lr(1,1e-5),target_tokens=3232,residue_tokens=3200,
               sample_sha256=hashlib.sha256(batch[-1].numpy().tobytes()).hexdigest(),training_nll=2.,residue_kl_sum=1.)
        run.verify_step(j,r,batch,lengths)
        for delta in (dict(residue_tokens=3100),dict(sample_sha256="0"*64),dict(backbone_lr=0.),dict(target_tokens=3200)):
            with self.assertRaises(ValueError):
                run.verify_step(j,dict(r,**delta),batch,lengths)
