"""Regression checks for the prespecified stage gates and checkpoint selection."""
import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "improve-v03.py"
SPEC = importlib.util.spec_from_file_location("improve_v03_decisions", SCRIPT)
controller = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(controller)

CE1, CE2 = ("original-ce-core-" + name for name in ("fixed1", "fixed2"))
KD1, KD2 = ("original-kd-core-" + name for name in ("fixed1", "fixed2"))


class StageGates(unittest.TestCase):
    def setUp(self):
        self.tmp = self.enter_temp()
        self.scores = {(CE1, seed): 2.3145 for seed in controller.SEEDS}
        self.scores.update({(CE2, seed): 2.3143 for seed in controller.SEEDS})
        self.stages = []
        self.requests = []
        self.decisions = {}
        self.lock = Mock()
        self.patch("OUT", self.tmp)
        self.patch("digest", lambda _: controller.PROTOCOL)
        self.patch("checked_digest", lambda path, fingerprint: None)
        self.patch("expanded_admitted", lambda: (self.tmp / "data/expanded.accepted.json").is_file())
        self.patch("request", lambda family, seeds: self.requests.append((family, tuple(seeds))))
        self.patch("chosen", self.chosen)
        self.patch("set_stage", lambda stage, **fields: self.stages.append(stage))
        self.patch("decision", lambda name, data: self.decisions.update({name: data}))
        self.patch("family_config", lambda _: ("config.yaml", {}))
        self.patch("lock_selection", self.lock)

    def enter_temp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        return Path(temp.name)

    def patch(self, name, value):
        item = patch.object(controller, name, value)
        item.start()
        self.addCleanup(item.stop)

    def chosen(self, family, seed):
        if (family, seed) in self.scores:
            return {"validation_residue_nll": self.scores[family, seed]}

    def ready(self, name, data=None):
        controller.save(self.tmp / name, data or {"passed": True})

    def first_stage_ready(self):
        self.ready("preflight.json", {"passed": True, "cache_sha256": "fixture"})
        self.ready("cache/original/cache.json")

    def test_no_training_before_preflight_and_no_selection_with_incomplete_pilots(self):
        controller.advance()
        self.assertEqual(self.stages[-1], "teacher_cache_and_preflight")
        self.assertFalse(self.requests)
        self.first_stage_ready()
        self.scores[KD1, 42] = 2.30
        controller.advance()
        self.assertEqual(self.requests, [(KD1, (42,)), (KD2, (42,))])
        self.assertFalse(self.decisions)
        self.lock.assert_not_called()

    def test_one_improving_distillation_arm_promotes_both_complete_seed_sets(self):
        self.first_stage_ready()
        self.scores.update({(KD1, 42): 2.30, (KD2, 42): 2.32})
        controller.advance()
        self.assertIn((KD1, controller.SEEDS), self.requests)
        self.assertIn((KD2, controller.SEEDS), self.requests)
        self.assertTrue(self.decisions["distillation-pilot"]["promote_both"])
        self.assertEqual(self.stages[-1], "distillation_repeat")
        self.lock.assert_not_called()

    def test_failed_pilots_use_ce_and_still_require_expansion_and_wide_gate(self):
        self.first_stage_ready()
        self.scores.update({(KD1, 42): self.scores[CE1, 42], (KD2, 42): 2.35})
        controller.advance()
        self.assertFalse(self.decisions["distillation-pilot"]["promote_both"])
        self.assertEqual(self.decisions["original-winner"]["winner"], CE2)
        self.assertEqual(self.stages[-1], "expanded_data_audit")
        self.ready("data/expanded/freeze.json")
        controller.advance()
        self.assertEqual(self.stages[-1], "expanded_data_audit")
        self.ready("data/expanded.accepted.json")
        controller.advance()
        self.assertEqual(self.stages[-1], "expanded_seed42")
        self.scores["expanded-ce-core-fixed2", 42] = 2.33
        controller.advance()
        self.assertEqual(self.stages[-1], "wide_seed42")
        self.assertTrue(self.decisions["wide-gate"]["triggered"])
        self.scores["original-ce-wide-fixed2", 42] = 2.33
        controller.advance()
        self.lock.assert_called_once_with(CE2, CE1, CE2)

    def test_successful_expanded_double_needs_matched_single_then_skips_wide(self):
        self.first_stage_ready()
        for seed in controller.SEEDS:
            self.scores[KD1, seed] = 2.310
            self.scores[KD2, seed] = 2.308
        self.ready("data/expanded/freeze.json")
        self.ready("data/expanded.accepted.json")
        controller.advance()
        self.assertEqual(self.stages[-1], "expanded_teacher_cache")
        self.ready("cache/expanded/cache.json")
        new_double = "expanded-kd-core-fixed2"
        new_single = "expanded-kd-core-fixed1"
        for seed in controller.SEEDS:
            self.scores[new_double, seed] = 2.290
        controller.advance()
        self.assertEqual(self.stages[-1], "expanded_repeat")
        self.assertIn((new_single, controller.SEEDS), self.requests)
        self.lock.assert_not_called()
        for seed in controller.SEEDS:
            self.scores[new_single, seed] = 2.289
        controller.advance()
        self.lock.assert_called_once_with(new_single, new_single, new_double)
        self.assertFalse(self.decisions["wide-gate"]["triggered"])

    def test_family_ties_choose_shallower_depth(self):
        for seed in controller.SEEDS:
            self.scores[KD2, seed] = self.scores[KD1, seed] = 2.30
        self.assertEqual(controller.best_full([KD2, KD1]), KD1)
