"""Synthetic handoff checks. All workers and device observations are mocked."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
import v04_review_queue as q


class HandoffTests(unittest.TestCase):
    def setUp(self):
        tmp=TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root=Path(tmp.name)
        for obj,key,val in [(q,"QUEUE",root/"queue"),(q.train,"RUNS",root/"compare"),
                            (q.worker,"RUNS",root/"new"),(q.review,"PANEL",root/"panel.json")]:
            p=patch.object(obj,key,val)
            p.start()
            self.addCleanup(p.stop)
        self.plan=q.check_plan()
        self.jobs={f"job-{i}":{} for i in range(6)}
        self.panel={"jobs":self.jobs}

    def ready(self):
        for name in self.jobs:
            d=q.train.RUNS/name
            d.mkdir(parents=True)
            for f in ("trained.json","chosen.json"):
                (d/f).write_text("{}")
            for step in q.train.GRID:
                q.train.snapshot(d,step).touch()
                q.train.score_path(d,step).touch()
            for role in ["train"]+[f"val-{s:05d}" for s in q.train.GRID]:
                q.train.publish(d/(role+".001.attempt.json"),dict(role=role,status="passed"))

    def test_incomplete_never_starts_or_selects(self):
        with patch.object(q.review,"freeze") as freeze,patch.object(q,"launch") as launch:
            self.assertFalse(q.maybe_freeze(self.panel,{}))
            self.ready()
            score=q.train.score_path(q.train.RUNS/"job-5",24800)
            score.unlink()
            self.assertFalse(q.maybe_freeze(self.panel,{}))
            score.touch()
            q.train.publish(score.parent/"val-24800.002.attempt.json",dict(role="val-24800",status="running"))
            self.assertFalse(q.maybe_freeze(self.panel,{}))
            freeze.assert_not_called()
            launch.assert_not_called()
            self.assertFalse(q.review.PANEL.exists())

    def test_failed_deep_audit_never_publishes(self):
        self.ready()
        with patch.object(q.review,"freeze",side_effect=ValueError("synthetic hash mismatch")):
            with self.assertRaisesRegex(ValueError,"hash mismatch"):
                q.maybe_freeze(self.panel,{})
        self.assertFalse(q.review.PANEL.exists())

    def test_only_one_audit_and_immutable_publication(self):
        self.ready()
        with patch.object(q.review,"freeze",return_value={"result":"synthetic"}) as freeze:
            with q.train.screen.claim(q.QUEUE/"freeze.lock"):
                self.assertFalse(q.maybe_freeze(self.panel,{}))
            self.assertTrue(q.maybe_freeze(self.panel,{}))
            self.assertTrue(q.maybe_freeze(self.panel,{}))
            freeze.assert_called_once()
            self.assertEqual(q.read(q.review.PANEL),{"result":"synthetic"})

    def test_ten_fresh_trainings_two_reused_and_four_later_pairs(self):
        first=[role for h in q.SLOTS for role in q.next_actions(h,self.plan,{},set())]
        self.assertEqual(len(first),len(set(first)))
        self.assertEqual(sum(k.endswith("/train") for k in first),10)
        self.assertEqual({k for k in first if k.endswith("/eval-k1")},{"A-k4-s42/eval-k1","B-k2-s42/eval-k1"})
        all_roles=q.ledger.capacity.reservations(self.plan)
        history={k:[{"status":"passed"}] for k in all_roles if not k.endswith("/eval-k1")}
        later=[r for h in q.SLOTS for r in q.next_actions(h,self.plan,history,set(first))]
        self.assertEqual(len(later),4)
        self.assertEqual(set(first+later),{k for k in all_roles if "/val-" not in k})
        history["A-k4-s43/val-24800"][-1]["status"]="running"
        self.assertNotIn("A-k4-s43/eval-k1",q.next_actions("dgx3",self.plan,history,first))

    def test_never_requeues_failed_running_or_started_roles(self):
        roles=q.next_actions("dgx4",self.plan,{},set())
        history={roles[0]:[{"status":"failed"}],roles[1]:[{"status":"running"}]}
        self.assertEqual(q.next_actions("dgx4",self.plan,history,{roles[2]}),[])

    def test_worker_target_and_device_wait(self):
        book=SimpleNamespace(plan=self.plan,names={"A-k4-s42":"synthetic"})
        with patch.object(q.subprocess,"Popen") as spawn:
            q.launch(book,"A-k4-s42/eval-k1",3,"dgx6")
            args=spawn.call_args.args[0]
            self.assertEqual(args[3:],["synthetic","--preferred","3","--wait","--eval-k1"])
            self.assertTrue(spawn.call_args.kwargs["close_fds"])
            with self.assertRaises(ValueError):
                q.launch(book,"A-k4-s42/train",3,"dgx6")
            with self.assertRaises(ValueError):
                q.launch(book,"A-k4-s42/eval-k1",3,"dgx4")
            spawn.assert_called_once()

    def test_waiting_is_cpu_only(self):
        with patch.object(q.time,"sleep",side_effect=TimeoutError("stop test")), \
             patch.object(q,"launch") as launch,patch.object(q.ledger,"admitted") as admit, \
             patch.dict(q.train.screen.QUEUE,{"idle_devices":lambda:self.fail("unexpected device query")}):
            with self.assertRaisesRegex(TimeoutError,"stop test"):
                q.watch("dgx3")
            self.assertEqual(q.read(q.QUEUE/"dgx3.json")["state"],"waiting-for-comparison")
            launch.assert_not_called()
            admit.assert_not_called()
            self.assertFalse(q.worker.RUNS.exists())
