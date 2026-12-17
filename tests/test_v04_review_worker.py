"""CPU-only review dispatch tests. All output and lease histories are temporary."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
import v04_review_worker as worker

ledger=worker.ledger
review=worker.review
train=worker.train


class ReviewWorkerTests(unittest.TestCase):
    def setUp(self):
        tmp=TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        src,basis=review.inputs()
        scores={n:[dict(step=s,sequences=2479,residues=619581,residue_nll=2.4)
                   for s in train.GRID] for n in src["jobs"]}
        self.panel=review.expand(src,basis,scores)
        self.plan=ledger.capacity.build()
        names={ledger.capacity.slot(j["route"],j["k"],j["seed"]):n
               for group in [self.panel["jobs"],self.panel["reused"]] for n,r in group.items()
               for j in (r.get("spec",r),)}
        self.book=ledger.Ledger(self.root,self.plan,names,"frozen")
        self.fresh=names["A-k4-s43"]
        self.reused=names["B-k2-s42"]
        self.single=names["B-k1-s42"]

    def test_no_panel_no_files_or_device(self):
        with patch.object(review,"PANEL",self.root/"absent"),patch.object(worker,"RUNS",self.root/"jobs"), \
             patch.object(train,"preload") as load,patch.object(worker,"on_device") as gpu:
            with self.assertRaisesRegex(ValueError,"not frozen"):
                worker.execute(self.fresh)
            load.assert_not_called()
            gpu.assert_not_called()
            self.assertEqual(list(self.root.iterdir()),[])

    def test_exactly_116_allowed_roles(self):
        allowed=set()
        for name in self.book.names.values():
            for step in [0]+train.GRID:
                for single in (True,False):
                    try:
                        _,role=worker.role_for(self.book,self.panel,name,step,single)
                    except ValueError:
                        continue
                    self.assertNotIn(role,allowed)
                    allowed.add(role)
        self.assertEqual(allowed,set(ledger.capacity.reservations(self.plan)))
        for name,s,k1 in [(self.single,0,True),(self.reused,0,False),(self.reused,2480,False),
                          (self.fresh,1,False),("../missing",0,False)]:
            with self.assertRaises(ValueError):
                worker.role_for(self.book,self.panel,name,s,k1)

    def test_identity_depends_on_selection_and_seed(self):
        j=self.panel["jobs"][self.fresh]
        key=worker.ident(self.fresh,j,"first")["run_key"]
        self.assertNotEqual(key,worker.ident(self.fresh,j,"second")["run_key"])
        self.assertNotEqual(key,worker.ident(self.fresh,dict(j,seed=44),"first")["run_key"])

    def test_dispatch_and_restore_after_interruption(self):
        original=train.dispatch
        def interrupted(folder,j,identity,loaded,index):
            self.assertIs(train.dispatch,worker.dispatch)
            train.dispatch(folder,self.fresh,2480,index)
            raise RuntimeError("interrupted")
        with patch.object(train,"train",side_effect=interrupted),patch.object(worker.subprocess,"Popen") as pop:
            with self.assertRaisesRegex(RuntimeError,"interrupted"):
                worker.train_one(self.root,None,None,None,6)
            args=pop.call_args.args[0]
            self.assertEqual(Path(args[2]).resolve(),Path(worker.__file__).resolve())
            self.assertEqual(args[3:],[self.fresh,"--validate","2480","--preferred","2","--wait"])
            self.assertTrue(pop.call_args.kwargs["close_fds"])
            train.score_path(self.root,2480).touch()
            worker.dispatch(self.root,self.fresh,2480,6)
            pop.assert_called_once()
        self.assertIs(train.dispatch,original)

    def test_cannot_pair_before_all_leases_pass(self):
        with self.assertRaisesRegex(ValueError,"Incomplete source leases"):
            worker.selected(self.book,self.panel,self.fresh,self.panel["jobs"][self.fresh],dict(run_key="new"))

    def test_paired_reuse_binds_exact_weights_and_does_not_change_source(self):
        item=self.panel["reused"][self.reused]
        j=item["spec"]
        src=self.root/item["source"]
        src.mkdir()
        for path in ("trained.json","identity.json"):
            train.publish(src/path,dict(run_key="original"))
        for s in train.GRID:
            file=train.snapshot(src,s)
            file.write_bytes(str(s).encode())
            row=dict(step=s,checkpoint=str(file),sha256=worker.sha(file),k=j["k"],w=j["w"],
                     run_key="original",sequences=2479,residues=619581,residue_nll=2.1 if s==4960 else 2.4)
            train.publish(train.score_path(src,s),row)
        best=worker.read(train.score_path(src,4960))
        item["best"]=best
        train.publish(src/"chosen.json",dict(run_key="original",best=best))
        def hashes():
            return {p.name:worker.sha(p) for p in src.iterdir()}
        with patch.object(train,"RUNS",self.root):
            before=hashes()
            self.assertEqual(worker.selected(self.book,self.panel,self.reused,j,{}),best)
            self.assertEqual(before,hashes())
            train.snapshot(src,4960).write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError,"Changed loop selection"):
                worker.selected(self.book,self.panel,self.reused,j,{})

    def test_completed_lease_does_not_reacquire_a_device(self):
        decision=self.root/"panel.json"
        train.publish(decision,self.panel)
        self.book.pin=worker.sha(decision)
        j=self.panel["jobs"][self.fresh]
        key=worker.ident(self.fresh,j,self.book.pin)["run_key"]
        folder=self.root/self.fresh
        folder.mkdir()
        train.publish(folder/"trained.json",dict(run_key=key))
        with patch.object(ledger,"admitted",return_value=self.book),patch.object(review,"PANEL",decision), \
             patch.object(worker,"RUNS",self.root),patch.object(worker,"on_device") as gpu:
            with self.assertRaisesRegex(ValueError,"no matching successful lease"):
                worker.execute(self.fresh)
            lease=self.book.begin("A-k4-s43/train",0,"synthetic",key)
            self.book.finish(lease)
            worker.execute(self.fresh)
            gpu.assert_not_called()
            self.assertEqual(len(self.book.snapshot()["history"]["A-k4-s43/train"]),1)
