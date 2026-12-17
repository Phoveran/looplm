"""Hourly counts must distinguish a proposal from an audited and independently accepted freeze."""
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
import sys
import unittest
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
import v04_scale_accept as independent
import v04_scale_rounds as rounds

collect=runpy.run_path(str(Path(__file__).resolve().parents[1]/"scripts/check-v04-hourly.py"))["collect_rounds"]


class RoundMonitorTests(unittest.TestCase):
    def test_full_chain_and_changed_decision(self):
        with TemporaryDirectory() as tmp:
            work=Path(tmp)
            frozen=work/"expanded"
            acceptance=work/"accept.json"
            with patch.object(rounds,"WORK",work),patch.object(rounds,"FROZEN",frozen),patch.object(independent,"RECEIPT",acceptance):
                previous=rounds.check.PANEL
                panel,area=rounds.paths(0)
                panel.mkdir()
                area.mkdir()
                put=rounds.align.put
                put(panel/"proposal.json",{})
                self.assertEqual(collect(work,36)[0]["scale_rounds_reviewed"],0)
                result=dict(round=0,proposal=rounds.sha(panel/"proposal.json"),script=independent.BUILDER,
                            no_model_scoring=True,audited_shards={j[0]:{} for j in rounds.check.jobs()},
                            action="clean",direct=[],rejected=[])
                put(area/"decision.json",result)
                with self.assertRaises(ValueError):
                    collect(work,35)
                self.assertEqual(collect(work,36)[0]["scale_frozen_rows"],0)
                frozen.mkdir()
                put(frozen/"audit.json",dict(decisions=[rounds.sha(area/"decision.json")],verified_new_cross_hits=0))
                counts=dict(sequences=793200)
                put(frozen/"freeze.json",dict(counts=counts,builder_sha256=independent.BUILDER,
                                              audit_sha256=rounds.sha(frozen/"audit.json")))
                self.assertEqual(collect(work,36)[0]["scale_independently_accepted"],0)
                put(acceptance,dict(status="accepted",freeze_sha256=rounds.sha(frozen/"freeze.json"),
                                    verifier=rounds.sha(independent.__file__),counts=counts,new_cross_hits=0,
                                    exact_overlaps=0,no_model_scoring=True))
                self.assertEqual(collect(work,36)[0]["scale_independently_accepted"],1)
                put(area/"decision.json",dict(result,direct=["changed"]))
                with self.assertRaises(ValueError):
                    collect(work,36)
                self.assertEqual(previous,rounds.check.PANEL)

if __name__=="__main__":
    unittest.main()
