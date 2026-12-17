"""No model execution or device access. Test the approved exception and independent reservations."""
from copy import deepcopy
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
import v04_review_recover as recovery

incident = recovery.incident


class ExceptionTests(unittest.TestCase):
    def setUp(self):
        self.plan = recovery.ledger.capacity.build()
        self.receipt = incident.read(incident.path())
        self.history = {incident.ROLE: self.receipt["original_attempts"]}
        self.role = "A-k4-s43/val-04960"

    def test_exact_receipt_only(self):
        self.assertEqual(incident.evidence(self.history), self.receipt)
        for field, value in [("end", 1), ("attempt", 2), ("host", "other"), ("status", "passed")]:
            h = deepcopy(self.history)
            h[incident.ROLE][0][field] = value
            with self.assertRaises(ValueError):
                incident.evidence(h)
        with self.assertRaises(ValueError):
            incident.evidence({})

    def test_shards_and_never_retry(self):
        book = SimpleNamespace(plan=self.plan)
        roles = [role for host in recovery.HOSTS for role in recovery.tasks(book, host)]
        self.assertEqual(len(roles), 106)
        self.assertEqual(len(set(roles)), 106)
        self.assertFalse(any(r.endswith("/train") for r in roles))
        self.assertFalse(recovery.pending(book, incident.ROLE, {}))
        for state in ("running", "failed", "passed"):
            self.assertFalse(recovery.pending(book, self.role, {self.role:[dict(status=state)]}))

    def test_budget_never_clips_overrun_or_applies_it_twice(self):
        h = self.history
        with patch.object(incident, "recognized", return_value=True):
            for rejected in (incident.ROLE, "A-k4-s43/train"):
                with self.assertRaises(ValueError):
                    incident.allowance(self.plan, rejected, h)
            # All reservations together leave fewer seconds than the excess.
            self.assertEqual(incident.allowance(self.plan, self.role, h), 0)
            for n in (1,2,3,4):
                role = f"B-k1-s43/val-{2480*n:05d}"
                h[role] = [dict(attempt=1,status="passed",allowed_seconds=300,start=0,end=40)]
                expected = self.plan["review_limit_s"] - sum(recovery.ledger.capacity.reservations(self.plan).values())
                expected += 300 + 260*n - (h[incident.ROLE][0]["gpu_hours"]*3600 - 300)
                self.assertEqual(incident.allowance(self.plan,self.role,h), max(0,min(300,int(expected))))
            with self.assertRaises(ValueError):
                incident.allowance(self.plan, role, h)
            h[role][0].update(status="failed",end=305)
            with self.assertRaises(ValueError):
                incident.allowance(self.plan,self.role,h)

    def test_requires_registration(self):
        with patch.object(incident, "recognized", return_value=False):
            with self.assertRaises(ValueError):
                incident.allowance(self.plan, self.role, self.history)
