import csv
import gzip
import hashlib
import json
import random
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "sample-uniref.py"


def entry(acc, sequence, rep=None):
    header = f">UniRef90_{acc} hypothetical n=1 Tax=Synthetic TaxID=12345 RepID={rep or acc + '_TEST'}\n"
    return (header + "\n".join(sequence[i:i + 60] for i in range(0, len(sequence), 60)) + "\n").encode()


class SamplerTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.rows = [entry(f"P{i:05}", "A" * length) for length, offset in [(50, 0), (151, 100), (512, 200)]
                     for i in range(offset, offset + 20)]
        self.rows.extend([
            entry("Q00001", "A" * 49), entry("Q00002", "A" * 513),
            entry("Q00003", "X" * 100), entry("UPI0000001", "A" * 100),
        ])
        self.note = self.root / "release_note"
        self.note.write_text("Release: 2026_04, 04-Nov-2026\n")

    def run_sample(self, rows, name, target=10, seed=42, check=True, digest=None):
        source = self.root / (name + ".gz")
        with gzip.open(source, "wb") as archive:
            archive.writelines(rows)
        out = self.root / name
        result = subprocess.run(
            [sys.executable, str(SCRIPT), "--fasta", str(source), "--out", str(out), "--target", str(target),
             "--seed", str(seed), "--release-note", str(self.note),
             "--expected-sha256", digest or hashlib.sha256(source.read_bytes()).hexdigest()],
            capture_output=True, text=True, check=check,
        )
        return out, result

    def test_shuffling_preserves_draw_and_proportional_quotas(self):
        original, _ = self.run_sample(self.rows, "original")
        shuffled = list(self.rows)
        random.Random(37).shuffle(shuffled)
        reordered, _ = self.run_sample(shuffled, "reordered")
        different, _ = self.run_sample(shuffled, "different", seed=43)
        for path in ["candidates.fasta", "candidates.tsv"]:
            self.assertEqual((original / path).read_bytes(), (reordered / path).read_bytes())
            self.assertNotEqual((original / path).read_bytes(), (different / path).read_bytes())
        summary = json.loads((original / "summary.json").read_text())
        self.assertEqual([b["quota"] for b in summary["bins"]], [3, 4, 3])
        self.assertEqual([b["eligible"] for b in summary["bins"]], [20, 20, 20])
        self.assertEqual(summary["excluded"], {
            "out_of_length_range": 2, "nonstandard_residue": 1, "no_candidate_uniprotkb_accession": 1,
        })
        with (original / "candidates.tsv").open() as handle:
            selected = list(csv.DictReader(handle, delimiter="\t"))
        for length_bin, offset, quota in [("50-150", 0, 3), ("151-300", 100, 4), ("301-512", 200, 3)]:
            cluster_ids = [f"UniRef90_P{i:05}" for i in range(offset, offset + 20)]
            expected = sorted(cluster_ids, key=lambda c: hashlib.sha256(b"uniref90-candidates-v1\x0042\x00" + c.encode()).digest())[:quota]
            self.assertEqual([r["cluster"] for r in selected if r["length_bin"] == length_bin], expected)

    def test_integrity_failure_does_not_publish(self):
        out, result = self.run_sample(self.rows, "invalid", check=False, digest="0" * 64)
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(out.exists())

    def test_short_bin_reports_actual_selected(self):
        out, _ = self.run_sample(self.rows[:1], "short")
        summary = json.loads((out / "summary.json").read_text())
        self.assertEqual([b["selected"] for b in summary["bins"]], [1, 0, 0])


if __name__ == "__main__":
    unittest.main()
