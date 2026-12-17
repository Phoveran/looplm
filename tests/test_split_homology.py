"""Dependency-free tests for homology split and audit logic."""

import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "split-homology.py"
spec = importlib.util.spec_from_file_location("split_homology", SCRIPT)
homology = importlib.util.module_from_spec(spec)
spec.loader.exec_module(homology)


class HomologyTests(unittest.TestCase):
    def test_inclusive_thresholds_with_exact_counts(self):
        self.assertTrue(homology.qualifies(24, 80, 1, 80, 100, 21, 100, 100))
        self.assertFalse(homology.qualifies(23, 80, 1, 80, 100, 21, 100, 100))
        self.assertFalse(homology.qualifies(24, 80, 2, 80, 100, 21, 100, 100))
        self.assertFalse(homology.qualifies(24, 80, 1, 80, 100, 22, 100, 100))

    def test_deterministic_roughly_proportional_nonempty_splits(self):
        entries = [f"id{i}" for i in range(100)]
        def split(ids):
            components = homology.Components(ids)
            components.merge("id0", "id10")
            components.merge("id20", "id10")
            return homology.partition(components, 42)
        assignments = split(entries)
        self.assertEqual(assignments, split(reversed(entries)))
        self.assertEqual(assignments["id0"], assignments["id20"])
        self.assertEqual([list(assignments.values()).count(s) for s in homology.SPLIT_WEIGHTS], [80, 10, 10])
        self.assertEqual(set(homology.partition(homology.Components("abc"), 42).values()),
                         set(homology.SPLIT_WEIGHTS))
        with self.assertRaisesRegex(ValueError, "three independent"):
            homology.partition(homology.Components("ab"), 42)

    def test_cross_split_hit_causes_merge_and_second_clean_audit(self):
        entries = {f"seq{i}": "A" * 50 for i in range(10)}
        initial = homology.partition(homology.Components(entries), 17)
        a = next(key for key in initial if initial[key] == "train")
        b = next(key for key in initial if initial[key] == "test")
        calls = []
        def search(tag, queries, targets):
            calls.append(tag)
            # Simulate a missed edge in all-vs-all and a hit in the reverse search.
            if tag != "all" and b in queries and a in targets:
                yield b, a, (30, 50, 1, 50, 50, 1, 50, 50)
        edges = []
        components, split, rounds = homology.verified_partition(
            entries, search, 17, lambda *edge: edges.append(edge)
        )
        self.assertEqual(components.root(a), components.root(b))
        self.assertEqual(split[a], split[b])
        self.assertEqual(len(edges), 1)
        self.assertEqual(rounds, [{"directed_cross_hits": 1, "new_merges": 1},
                                  {"directed_cross_hits": 0, "new_merges": 0}])
        self.assertEqual(len(calls), 13)  # initial search plus six directions per round

    def test_fixture_manifest_keeps_aliases_ids_and_hashes(self):
        from argparse import Namespace
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            fasta = folder / "input.fa"
            fasta.write_text(">ID|one desc\n" + "A" * 50 + "\n>zcopy\n" + "a" * 50 +
                             "\n>two\n" + "C" * 60 + "\n>three\n" + "D" * 70 + "\n")
            args = Namespace(fasta=fasta, output=folder / "result", mmseqs="fixture",
                             threads=1, max_seqs=0, seed=42)
            with patch.object(homology.shutil, "which", return_value="fixture"), \
                 patch.object(homology.subprocess, "check_output", return_value="fixture\n"), \
                 patch.object(homology.Search, "hits", return_value=()):
                homology.run(args)
            with (args.output / "manifest.tsv").open() as stream:
                rows = list(csv.DictReader(stream, delimiter="\t"))
            self.assertEqual(len(rows), 3)
            self.assertEqual({row["split"] for row in rows}, set(homology.SPLIT_WEIGHTS))
            record = next(row for row in rows if row["accession"] == "ID|one")
            self.assertEqual(record["sha256"], hashlib.sha256(b"A" * 50).hexdigest())
            self.assertIn("zcopy\tID|one", (args.output / "aliases.tsv").read_text())
            audit = json.loads((args.output / "audit.json").read_text())
            self.assertEqual(audit["duplicates"], 1)
            self.assertEqual(audit["input_sha256"], hashlib.sha256(fasta.read_bytes()).hexdigest())

if __name__ == "__main__":
    unittest.main()
