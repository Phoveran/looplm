import hashlib
import json
import runpy
import tempfile
import unittest
from pathlib import Path


verify = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/verify-candidates.py"))
audit = verify["audit"]


class ReplayTests(unittest.TestCase):
    def test_cache_miss_never_fetches_or_writes(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "example.tsv"
            with self.assertRaisesRegex(ValueError, "Offline verification failed"):
                audit["fetch"](None, "/test", {}, path, True)
            self.assertEqual(list(path.parent.iterdir()), [])

    def test_cache_must_match_every_field(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "example.tsv"
            path.write_bytes(b"sample")
            proof = {"release": audit["RELEASE"], "url": audit["BASE"] + "/test?key=a",
                     "params": {"key": "a"}, "sha256": hashlib.sha256(b"sample").hexdigest()}
            for field in [None, "release", "url", "params", "sha256"]:
                with self.subTest(field=field):
                    contents = proof if field is None else {**proof, field: "wrong"}
                    path.with_suffix(".json").write_text(json.dumps(contents))
                    def read():
                        return audit["fetch"](None, "/test", {"key": "a"}, path, True)
                    if field is None:
                        self.assertEqual(read(), "sample")
                    else:
                        with self.assertRaisesRegex(ValueError, "Offline verification failed"):
                            read()
                    self.assertEqual(path.read_bytes(), b"sample")

    def test_complete_ids_only(self):
        def label(lineage, own="123"):
            return verify["domain"]({"Taxonomic lineage (Ids)": lineage, "Organism (ID)": own})
        self.assertEqual(label("12 (clade), 2759 (domain)"), "Eukaryota")
        self.assertEqual(label("12 (clade)"), "outside_three_or_unknown")
        self.assertEqual(label("", "2157"), "Archaea")
        with self.assertRaises(ValueError):
            label("2 (domain), 2759 (domain)")
