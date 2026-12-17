"""Task progress counts are separate from runtime and diagnostic activity."""
from pathlib import Path
import json
import runpy
from tempfile import TemporaryDirectory
import unittest


monitor = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/check-v04-hourly.py"))
compare = monitor["compare"]


class HourlyMonitorTests(unittest.TestCase):
    def setUp(self):
        self.last = dict(observed_at="prior", counts={"done": 3}, gpu_hours=1, failure_receipts=[])

    def check(self, expected, diagnose, **changes):
        result = compare(self.last, dict(self.last, **changes))
        self.assertEqual(result["state"], expected)
        self.assertEqual(result["diagnose"], diagnose)

    def test_first_inspection(self):
        self.assertTrue(compare(None, self.last)["diagnose"])

    def test_teacher_leases_include_failed_once_and_exclude_waiters(self):
        lease=monitor["teacher_leases"]
        a=dict(part=0,attempt=1,status="failed",start=100,end=136,gpu_hours=.01,allowed_seconds=720)
        b=dict(part=0,attempt=2,status="running",start=150,uuid="one",host="h",pid=4,allowed_seconds=684)
        hours,active,errors=lease([a,b],222,64,720)
        self.assertAlmostEqual(hours,.03)
        self.assertEqual(list(active),["0"])
        self.assertFalse(errors)
        self.assertEqual(lease([],222,64,720),(0.,{},[]))
        with self.assertRaises(ValueError):
            lease([a,a],222,64,720)
        with self.assertRaises(ValueError):
            lease([b,dict(b,part=1)],222,64,720)
        self.assertTrue(lease([b],1000,64,720)[2])

    def test_teacher_stall_when_other_jobs_advance(self):
        prior=dict(self.last,counts={"scale_packed":1,"scale_teacher_parts":11})
        current=dict(prior,counts=dict(prior["counts"],done=3))
        self.assertEqual(compare(prior,current)["inspect_supplement"],["teacher_parts"])
        current["counts"]["scale_teacher_parts"]=12
        self.assertFalse(compare(prior,current)["diagnose"])

    def test_stalled_incremental_search_despite_advancing_verification(self):
        previous = dict(self.last,counts={"scale_supplement_sampled":480000,"scale_supplement_checked":96,
                                         "scale_supplement_shards":6})
        current = dict(previous,counts=dict(previous["counts"],scale_supplement_checked=192))
        self.assertEqual(compare(previous,current)["inspect_supplement"],["shards"])
        current["counts"]["scale_supplement_audited"]=1
        self.assertFalse(compare(previous,current)["diagnose"])

    def test_supplemental_scan_stall(self):
        previous = dict(self.last,counts={"scale_supplement_read":1000000})
        current = dict(previous,counts=dict(previous["counts"],done=1))
        self.assertEqual(compare(previous,current)["inspect_supplement"],["read"])
        current["counts"]["scale_supplement_read"]=2000000
        self.assertFalse(compare(previous,current)["diagnose"])

    def test_clock_is_not_work(self):
        self.check("unchanged", True, observed_at="later")

    def test_resource_use_is_not_work(self):
        self.check("unchanged", True, gpu_hours=2.5)

    def test_rep_lookup_stalls_while_alignments_advance(self):
        previous = dict(self.last, counts=dict(scale_sampled=1600000,scale_novel_checked=96,scale_prealign_shards=1))
        current = dict(previous,counts=dict(previous["counts"],scale_prealign_shards=3))
        result = compare(previous,current)
        self.assertEqual(result["state"],"advanced")
        self.assertTrue(result["inspect_representative_lookup"])
        self.assertTrue(result["diagnose"])
        current["counts"]["scale_representatives_complete"] = 1
        self.assertFalse(compare(previous,current)["inspect_representative_lookup"])

    def test_long_alignment_prompts_inspection_even_with_other_progress(self):
        previous = dict(self.last,active_prealign={"one":{"host":"a","pid":42,"started":1}})
        current = dict(previous,counts={"done":4})
        result = compare(previous,current)
        self.assertEqual(result["inspect_long_running_shards"],["one"])
        self.assertTrue(result["diagnose"])
        self.assertFalse(compare(previous,dict(current,active_prealign={}))["diagnose"])

    def test_partial_step_progress(self):
        self.check("advanced", False, counts={"done": 3, "extra/units": 12})

    def test_failure_even_when_others_advance(self):
        self.check("advanced", True, counts={"done": 4}, failure_receipts=[["failed", 1]])

    def test_missing_receipt(self):
        self.check("regression", True, counts={})

    def test_waiting_recheck_is_not_an_accepted_panel(self):
        previous = dict(self.last, active_recheck={"self-00":{"host":"dgx6","pid":75,"started":1}})
        current = dict(previous,counts={"done":4})
        status = compare(previous,current)
        self.assertEqual(status["inspect_long_running_shards"],["recheck/self-00"])
        self.assertTrue(status["diagnose"])
        self.assertFalse(compare(previous,dict(current,active_recheck={}))["diagnose"])

    def test_unfinished_scan_counts_only_whole_progress_lines(self):
        with TemporaryDirectory() as folder:
            work = Path(folder)
            (work/"sample.log").write_text("Read 8,000,000 records in 42s\nRead 1,000,000 records in 9s\n"
                                           "Read 9,000,000 records in ")
            result = monitor["collect_scale"](work, {})
            self.assertEqual(result["scale_source_records"], 8000000)
            self.assertEqual(result["scale_sampled"], 0)
            self.assertEqual(result["scale_novel_checked"], 0)

    def test_candidate_and_representative_counts_are_distinct(self):
        with TemporaryDirectory() as folder:
            work = Path(folder)
            sample = work/"candidates"
            sample.mkdir()
            for name in ("candidates.tsv", "candidates.fasta"):
                (sample/name).touch()
            plan = dict(seed=42, source_sha256="p", sample_code_sha256="c", pool_target=1600000)
            receipt = dict(release="2026_04", records_read=125724408, seed=42, compressed_sha256="p",
                           code_sha256="c", target=1600000, bins=[{"selected":1600000}], output_sha256={})
            (sample/"summary.json").write_text(json.dumps(receipt))
            progress = dict(batches=1, total_batches=14375, processed=96, verified_including_old=208884,
                            novel_status={"verified":90, "fragment":6})
            path = work/"representatives-progress.json"
            path.write_text(json.dumps(progress))
            result = monitor["collect_scale"](work, plan)
            self.assertEqual(result["scale_sampled"], 1600000)
            self.assertEqual(result["scale_novel_checked"], 96)
            self.assertEqual(result["scale_novel_verified"], 90)
            self.assertEqual(result["scale_representatives_complete"], 0)
            path.write_text(json.dumps(dict(progress, processed=95)))
            with self.assertRaises(ValueError):
                monitor["collect_scale"](work, plan)
            (sample/"summary.json").write_text(json.dumps(dict(receipt, release="other")))
            with self.assertRaises(ValueError):
                monitor["collect_scale"](work, plan)

    def test_accounting_reset(self):
        self.check("regression", True, gpu_hours=0)

    def test_stalled_individual_even_when_others_progress(self):
        case = dict(observed_at="prior",counts={"formal_steps":12},gpu_hours=1,
                    screen={"a":{"active":["train"],"steps":3}},failure_receipts=[])
        result = compare(case,dict(case,counts={"formal_steps":14}))
        self.assertEqual(result["state"],"advanced")
        self.assertTrue(result["diagnose"])
        self.assertEqual(result["unchanged_training_jobs"],["a"])

    def test_live_completion_and_partial_line(self):
        with TemporaryDirectory() as folder:
            run = Path(folder)/"runs"/"job"
            run.mkdir(parents=True)
            spec = dict(jobs={"job":{},"old":{}},reused={"old":{}},steps=6200,validation_steps=[620])
            receipt = dict(name="job",start=10,status="running",uuid="one",role="train",
                           host="local",index=0,pid=1,allowed_seconds=3600)
            (run/"train.1.attempt.json").write_text(json.dumps(receipt))
            line = dict(global_step=1,training_nll=2.1,finished_at=31)
            (run/"steps.jsonl").write_text(json.dumps(line)+"\n"+'{"partial":')
            counts,rows,fail,hours = monitor["collect_screen"](Path(folder),spec,30)
            self.assertEqual(counts["formal_steps"],1)
            self.assertEqual(counts["reused_controls"],1)
            self.assertEqual(rows["job"]["last_step_age_s"],0)
            self.assertEqual(fail,[])
            self.assertAlmostEqual(hours,20/3600)
            self.assertTrue(monitor["collect_screen"](Path(folder),spec,500)[2])

    def test_incomplete_validation_cannot_be_counted(self):
        with TemporaryDirectory() as folder:
            run = Path(folder)/"runs"/"job"
            run.mkdir(parents=True)
            (run/"validation-00620.json").write_text('{"step":620}')
            spec = dict(jobs={"job":{}},reused={},steps=6200,validation_steps=[620])
            with self.assertRaises(ValueError):
                monitor["collect_screen"](Path(folder),spec,30)

if __name__ == "__main__":
    unittest.main()
