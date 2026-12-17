"""Tests for the distinct search on the exact proposed panel, independent of the precomputed hits."""
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
import v04_scale_recheck as check


class RecheckTests(unittest.TestCase):
    def test_bidirectional_full_target_and_self_coverage(self):
        train=range(793200)
        refs={k:range(1000+i) for i,k in enumerate(check.LABELS)}
        count={}
        tags=set()
        for job in check.jobs():
            tag,label,direction,i,n=job
            tags.add(tag)
            q,t=check.sets(job,train,refs)
            expected=refs[label] if direction=="from" else train
            self.assertIs(t,refs[label] if direction=="to" else train)
            self.assertEqual(q,expected[i::n])
            count[label,direction]=count.get((label,direction),0)+len(q)
        self.assertEqual(len(tags),36)
        self.assertEqual(count[None,"self"],len(train))
        for label in refs:
            self.assertEqual(count[label,"to"],len(train))
            self.assertEqual(count[label,"from"],len(refs[label]))

    def test_distinguishes_prior_hits_and_new_members(self):
        class Search:
            def __init__(self):
                self.history=[]
            def hits(self,tag,q,t):
                self.history.append(dict(search=tag,qualifying_nonself_rows=2))
                if tag.startswith("from"):
                    yield "reference","old",None
                    yield "reference","new",None
                else:
                    yield "old","reference",None
                    yield "new","reference",None

        with TemporaryDirectory() as tmp, patch.multiple(check,create=True,TRAIN=["old","new"],
                REFS={"test":["reference"]},INDEX={"old":0,"new":1,"reference":2},
                FIXED={"old"},PANEL_ID="fake",SEARCH=Search(),SHARDS=Path(tmp)), \
                patch.object(check,"receipt",return_value=None), \
                patch.object(check.shutil,"disk_usage",return_value=type("Usage",(),{"free":1024**4})):
            for d in ("to","from"):
                job=(d+"-test-00","test",d,0,1)
                check.attempt(job,1)
                check.attempt(job,1)
                row=check.read(Path(tmp)/job[0]/"done.json")
                self.assertEqual(row["new_hits"],["new"])
                self.assertEqual(len(row["legacy"]),1)
                self.assertIn("old",row["legacy"][0])
                self.assertEqual((Path(tmp)/job[0]/"edges.bin").stat().st_size,16)
            self.assertEqual(len(check.SEARCH.history),2)


if __name__=="__main__":
    unittest.main()
