"""Round replay must detect indirect hits, wrong shards and old-pair misclassification."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
import v04_scale_rounds as r


class RoundTests(unittest.TestCase):
    def setUp(self):
        self.train=["old","u","v","w"]
        self.refs=["pilot0","pilot1","test0"]
        self.offsets={"pilot":{"pilot0":0,"pilot1":1},"test":{"test0":0}}
        self.fixed={"old"}
        self.known={("old","pilot0"),("pilot0","old")}
        self.lookup=[1,3,4,5]
        self.g=r.select.Graph([1]*7)

    def edges(self,pairs,d="to",label="pilot",i=0,stride=1):
        return r.check_endpoints(("tag",label,d,i,stride),pairs,self.train,self.refs,self.offsets,
                                 self.fixed,self.known,self.lookup,self.g)

    def test_reverse_reference_rank_uses_label_order_not_global_index(self):
        old,new=self.edges([(5,1)],"from","pilot",1,2)
        self.assertEqual(old,[])
        self.assertEqual(new,{"u"})
        self.assertEqual(self.g.blocked,{3})
        with self.assertRaises(ValueError):
            self.edges([(4,2)],"from","pilot",1,2)

    def test_old_pair_is_direction_and_source_specific(self):
        self.assertEqual(self.edges([(0,4)])[0],[("old","pilot0")])
        self.assertEqual(self.edges([(4,0)],"from")[0],[("pilot0","old")])
        with self.assertRaises(ValueError):
            self.edges([(0,5)])
        with self.assertRaises(ValueError):
            self.edges([(0,6)],label="test")

    def test_direct_indirect_and_immutable(self):
        self.edges([(0,4)])
        self.edges([(1,2),(2,0)],"self",None)
        self.assertEqual(r.affected(self.g,self.lookup,{1}),{3,4})
        self.assertEqual(self.g.clean({1})[0][5],[5])

    def test_private_index_remapping_and_transitive_link(self):
        self.g.merge(4,6)
        self.edges([(1,4)])
        self.edges([(1,2)],"self",None)
        self.assertEqual(r.affected(self.g,set(range(7)),{1}),{3,4,6})
        self.assertEqual(r.affected(self.g,self.lookup,{1}),{3,4})

    def test_wrong_label_range_self_and_shard(self):
        for pair,d,label,i,n in [((1,6),"to","pilot",0,1),((1,4),"to","pilot",0,2),
                                 ((4,4),"from","pilot",0,1),((0,0),"self",None,0,1),
                                 ((0,4),"self",None,0,1),((0,2),"self",None,1,2),
                                 ((-1,4),"to","pilot",0,1)]:
            with self.subTest(pair=pair):
                with self.assertRaises(ValueError):
                    self.edges([pair],d,label,i,n)

    def test_decisions_cannot_be_overwritten(self):
        with TemporaryDirectory() as tmp:
            file=Path(tmp)/"decision.json"
            r.record_once(file,{"action":"reselect"})
            r.record_once(file,{"action":"reselect"})
            with self.assertRaises(ValueError):
                r.record_once(file,{"action":"clean"})
            self.assertEqual(r.read(file)["action"],"reselect")

    def test_round_directories_do_not_collide(self):
        with TemporaryDirectory() as tmp,patch.object(r,"WORK",Path(tmp)):
            self.assertEqual(len(set(p for n in range(3) for p in r.paths(n))),6)
            with self.assertRaises(ValueError):
                r.paths(-1)

    def test_replacement_preserves_fixed_and_removes_full_component(self):
        x=object.__new__(r.Inventory)
        x.keys=["a","b","c","d","e","f"]
        x.graph=r.select.Graph([1]*6)
        x.cell=[("all",c) for c in "xxxyyx"]
        x.lengths=[100]*6
        x.fixed={0}
        x.inv={"cells":[{"domain":"all","length_bin":"x"},{"domain":"all","length_bin":"y"}]}
        x.goal={("all","x"):1,("all","y"):1}
        x.graph.merge(1,3)
        x.graph.deny(1)
        with patch.object(r,"TARGET",300):
            picked,_=x.choose()
        self.assertIn(0,picked)
        self.assertIn(4,picked)
        self.assertEqual(len(picked),3)
        self.assertTrue({1,3}.isdisjoint(picked))

if __name__=="__main__":
    unittest.main()
