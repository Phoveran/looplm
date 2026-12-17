"""Stage 2 admission, early-checkpoint selection inputs and route tie rules."""
from pathlib import Path
import json
import runpy
import unittest

ROOT = Path(__file__).resolve().parents[1]
select = runpy.run_path(str(ROOT/"scripts/report-v04-screen.py"))["select"]
budget = json.loads((ROOT/"runs/improve-v04/screen/budget.json").read_bytes())
quota = runpy.run_path(str(ROOT/"scripts/v04_screen.py"))["quotas"]


class ScreenTests(unittest.TestCase):
    def setUp(self):
        self.rows = {n:dict(r,complete=True,best=dict(residue_nll=2.3)) for n,r in budget["jobs"].items()}

    def test_no_early_selection(self):
        self.rows["full-kd-w2-k1"]["complete"] = False
        self.assertIsNone(select(self.rows))

    def test_separate_routes(self):
        self.rows["frozen-kd-w6-k2"]["best"]["residue_nll"] = 2.2
        self.rows["full-kd-w2-k4"]["best"]["residue_nll"] = 2.1
        self.rows["full-kd-w2-k1"]["best"]["residue_nll"] = 2.0
        result = select(self.rows)
        self.assertEqual(result["A"],"frozen-kd-w6-k2")
        self.assertEqual(result["B"],"full-kd-w2-k4")

    def test_ties(self):
        for r in self.rows.values():
            r["validation_seconds"] = 3
        result = select(self.rows)
        self.assertEqual(result["A"],"frozen-kd-w2-k2")
        self.assertEqual(result["B"],"frozen-kd-w2-k2")
        self.assertEqual(result["strongest_full_loop"],"full-ce-w2-k2")

    def test_cap_and_grid(self):
        total = 0
        for name,job in budget["jobs"].items():
            if name not in budget["reused"]:
                train,validation = quota(job)
                self.assertGreater(train,6200*job["step_seconds"])
                self.assertGreater(validation,job["validation_seconds"])
                total += train+10*validation
        self.assertLessEqual(total,48*3600)
        self.assertEqual(budget["validation_steps"],list(range(620,6201,620)))


if __name__=="__main__":
    unittest.main()
