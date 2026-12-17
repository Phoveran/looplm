"""Offline checks for component isolation, exact strata and matched residue counts."""
from collections import Counter
from pathlib import Path
import random
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
import v04_scale_select as select


class SelectionTests(unittest.TestCase):
    def test_unverified_bridge_is_ignored(self):
        g=select.Graph([1,1,0,1,1,1])
        for i,j in [(0,1),(1,2),(2,3),(3,4)]:
            g.merge(i,j)
        g.deny(0)
        g.deny(2)
        groups,denied=g.clean({0})
        self.assertEqual(groups,{3:[3,4],5:[5]})
        self.assertEqual(denied,{0})

    def test_historical_links_block_even_indirect_neighbors(self):
        g=select.Graph([1,1,1,1,0])
        idx={str(i):i for i in range(5)}
        select.incorporate(g,idx,{"val"},[("0","1"),("2","1"),("val","2"),("3","4"),("4","val")])
        groups,blocked=g.clean({0})
        self.assertEqual(set(groups),{3})
        self.assertEqual(blocked,{0})

    def test_graph_matches_independent_reachability(self):
        rng=random.Random(4304)
        for _ in range(20):
            valid=[rng.randrange(2) for i in range(50)]
            g=select.Graph(valid)
            reach={i:{i} for i in range(50) if valid[i]}
            for _ in range(100):
                a,b=rng.sample(range(50),2)
                g.merge(a,b)
                if valid[a] and valid[b]:
                    component=reach[a]|reach[b]
                    for i in component:
                        reach[i]=component
            for i in reach:
                self.assertEqual(g.root(i),min(reach[i]))

    def test_exact_whole_groups_and_order_invariance(self):
        groups={0:[0,1],2:[2,3],4:[4,5]}
        params=(list("abcdef"),list("ababab"),[100]*6,set(),{"a":2,"b":2},400,2)
        picked,total,_=select.choose(groups,*params)
        self.assertEqual(select.choose(dict(reversed(list(groups.items()))),*params)[0],picked)
        self.assertEqual(total,400)
        for members in groups.values():
            self.assertIn(len(set(members)&picked),(0,len(members)))

    def test_both_directions_of_residue_correction(self):
        groups={0:[0],1:[1]}
        for target,prefer in [(120,{1}),(60,{0})]:
            chosen,total,_=select.choose(groups,["a","b"],["x","x"],[60,120],set(),{"x":1},target,1)
            self.assertEqual((chosen,total),(prefer,target))

    def test_preserves_old_train_and_cannot_split_cluster(self):
        got,tot,_=select.choose({0:[1,2]},list("abc"),["x","x","y"],[55,60,70],{0},
                                Counter(x=1,y=1),185,1,{0})
        self.assertEqual(got,{1,2})
        self.assertEqual(tot,185)
        with self.assertRaisesRegex(ValueError,"Insufficient clean"):
            select.choose({0:[1,2]},list("abc"),["x","x","y"],[55,60,70],{0},
                          Counter(x=1,y=0),115,1,{0})

    def test_no_singleton_swap_through_a_mandatory_member(self):
        with self.assertRaisesRegex(ValueError,"Cannot achieve"):
            select.choose({0:[1],2:[2]},list("abc"),["x"]*3,[55,60,70],{0},{"x":1},120,0,{0})

    def test_cannot_accept_changed_search_settings(self):
        with self.assertRaisesRegex(ValueError,"Search flags"):
            select.audit.verify_flags({"target_count":10,"flags":["--max-seqs","1"]},40)

if __name__=="__main__":
    unittest.main()
