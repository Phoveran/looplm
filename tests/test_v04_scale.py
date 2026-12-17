"""Offline tests for inventory checks, complete target coverage, and atomic shard receipts."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
import v04_scale_inventory as inventory
import v04_scale_prealign as align


class ScaleTests(unittest.TestCase):
    def test_all_queries_once_and_all_targets_each_time(self):
        a,b = range(1582613), range(44705)
        for direction,n in align.SHARDS:
            queries = b if direction == "from-protected" else a
            targets = b if direction == "to-protected" else a
            covered = 0
            for i in range(n):
                q,t = align.partition(direction,i,n,a,b)
                self.assertEqual(q,queries[i::n])
                self.assertIs(t,targets)
                covered += len(q)
            self.assertEqual(covered,len(queries))
        self.assertEqual(len({job[0] for job in align.jobs()}),76)

    def test_identity_exclusions_and_frozen_train(self):
        entry = dict(cluster="UniRef90_X",candidate_accession="X",length="3",sequence_sha256=inventory.digest("AAA"))
        hashes = {entry["sequence_sha256"]}
        for ids,seqs,expected in [(set(),set(),""),({"X"},set(),"id"),(set(),hashes,"hash"),
                                  ({"UniRef90_X"},hashes,"both")]:
            self.assertEqual(inventory.inspect_row(entry,"AAA",ids,seqs,{}),expected)
        with self.assertRaises(ValueError):
            inventory.inspect_row(entry,"AAA",{"X"},set(),{"UniRef90_X":"AAA"})
        with self.assertRaises(ValueError):
            inventory.inspect_row(entry,"AAC",set(),set(),{})

    def test_fasta_is_ordered_and_preserves_short_references(self):
        with tempfile.TemporaryDirectory() as root:
            p = Path(root)/"a.fa"
            p.write_text(">A\nAC\n>B\nCC\n")
            self.assertEqual(list(align.fasta(p,2)),["A","B"])
            p.write_text(">B\nAC\n>A\nCC\n")
            with self.assertRaises(ValueError):
                align.fasta(p,2)

    def test_edge_receipt_rejects_length_hash_or_query_count_mismatch(self):
        with tempfile.TemporaryDirectory() as root, patch.object(align,"WORK",Path(root)):
            job = next(align.jobs())
            tag,direction,i,n = job
            folder = Path(root)/tag
            folder.mkdir()
            data = folder/"edges.bin"
            data.write_bytes(align.PAIR.pack(0,1582613))
            q,t = align.partition(direction,i,n,range(1582613),range(44705))
            report = dict(query_count=len(q),target_count=len(t),search=tag,aligned_rows=3,qualifying_nonself_rows=1)
            rec = dict(format="u32le-pairs-v1",report=report,inventory=align.PIN,query_stride=[i,n],
                       edges_sha256=inventory.sha(data))
            align.put(folder/"done.json",rec)
            self.assertEqual(align.verify_receipt(job),rec)
            for content in (b"",align.PAIR.pack(1,1582613)):
                data.write_bytes(content)
                with self.assertRaises(ValueError):
                    align.verify_receipt(job)
            report["query_count"] -= 1
            align.put(folder/"done.json",rec)
            with self.assertRaises(ValueError):
                align.verify_receipt(job,False)

if __name__ == "__main__":
    unittest.main()
