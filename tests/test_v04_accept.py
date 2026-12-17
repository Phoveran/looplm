"""Independent reconstruction must match reference connectivity under adversarial order and filtering."""
from pathlib import Path
import random
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
import v04_scale_accept as validate
from v04_scale_select import Graph


class IndependentTests(unittest.TestCase):
    def test_independent_graph_disagrees_on_root_but_not_component(self):
        f=validate.Forest([True]*6)
        g=Graph([True]*6)
        for i,j in [(5,4),(3,5),(0,3),(4,3),(2,1)]:
            f.join(i,j)
            g.merge(i,j)
        self.assertNotEqual(f.root(0),g.root(0))
        self.assertEqual({i for i in range(6) if f.root(i)==f.root(0)},{0,3,4,5})

    def test_unverified_vertex_does_not_connect_isolated_samples(self):
        f=validate.Forest([1,1,0,1,1])
        validate.independent_edges(f,dict(a=0,b=1,c=2,d=3,e=4),{"ref"},
                                   [("a","b"),("b","c"),("c","d"),("d","e"),("ref","a")])
        self.assertEqual(f.hits(set(range(5)),{0}),{1})

    def test_multiple_rounds_against_reference_bfs(self):
        rng=random.Random(43)
        for _ in range(15):
            valid=[rng.randrange(4)>0 for _ in range(120)]
            graph=validate.Forest(valid)
            adj={k:set() for k in range(120) if valid[k]}
            for _ in range(4):
                for _ in range(40):
                    i,j=rng.sample(range(120),2)
                    graph.join(i,j)
                    if valid[i] and valid[j]:
                        adj[i].add(j)
                        adj[j].add(i)
                graph.excluded.add(rng.randrange(120))
                visited=graph.excluded & adj.keys()
                work=list(visited)
                while work:
                    for neighbor in adj[work.pop()]:
                        if neighbor not in visited:
                            work.append(neighbor)
                            visited.add(neighbor)
                self.assertEqual(graph.hits(set(adj),{3,7,10}),visited-{3,7,10})


if __name__=="__main__":
    unittest.main()
