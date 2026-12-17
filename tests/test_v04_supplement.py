"""Supplemental checks use synthetic identifiers only."""
from pathlib import Path
from tempfile import TemporaryDirectory
from hashlib import sha256
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
import v04_scale_extend as sample
import v04_scale_extend_verify as verify
import v04_scale_extend_align as align
import v04_scale_extend_select as selection
import v04_scale_extend_rounds as review
import v04_scale_extend_accept as accept
from types import SimpleNamespace
from unittest.mock import patch
import json


class SupplementalTests(unittest.TestCase):
    def test_separate_immutable_output_paths(self):
        self.assertEqual(review.paths(0)[0],selection.PANEL)
        self.assertNotEqual(review.paths(0),review.base.paths(0))
        self.assertNotEqual(accept.RECEIPT,accept.prior.RECEIPT)
        self.assertEqual(review.FROZEN.parent,accept.RECEIPT.parent)
        self.assertEqual(review.sha(review.__file__),accept.BUILDER)
        self.assertEqual(review.sha(selection.__file__),review.SELECTOR)
        self.assertEqual(review.sha(align.__file__),selection.ENGINE)

    def test_proposal_requires_both_signed_sources(self):
        with TemporaryDirectory() as tmp,patch.object(review,"D",Path(tmp)/"extra"), \
                patch.object(review,"WORK",Path(tmp)),patch.object(selection,"PROOF",Path(tmp)/"proof"), \
                patch.object(align,"EXTRA",Path(tmp)/"pool"):
            folder=review.paths(0)[0]
            folder.mkdir(parents=True)
            for path in (review.WORK/"verification.json",review.D/"sample/summary.json",review.D/"verification.json",
                         align.EXTRA/"inventory.json",selection.PROOF,folder/"train.fasta",folder/"manifest.tsv"):
                path.parent.mkdir(parents=True,exist_ok=True)
                path.write_text(str(path))
            supp=dict(plan=verify.PLAN,sample=review.sha(review.D/"sample/summary.json"),
                      inventory=review.sha(align.EXTRA/"inventory.json"),preaudit=review.sha(selection.PROOF),
                      verification=review.sha(review.D/"verification.json"),selector=review.SELECTOR,builder=selection.BUILDER)
            info=dict(status="provisional_pending_final_search",seed=review.select.SEED,release="2026_04",
                      no_model_scoring=True,budget=review.BUDGET,inventory=review.align.PIN,preaudit=review.check.PROOF,
                      verification=review.sha(review.WORK/"verification.json"),script=review.SELECTOR,supplement=supp,
                      original=99150,added=694050,total=793200,residues=review.TARGET,exposure_target=review.TARGET,
                      outputs={p.name:review.sha(p) for p in folder.iterdir()})
            (folder/"proposal.json").write_text(json.dumps(info))
            self.assertEqual(review.inspect_proposal(0)[0],info)
            (review.D/"verification.json").write_text("changed supplement")
            with self.assertRaises(ValueError):
                review.inspect_proposal(0)

    def test_supplement_bridges_old_component_to_heldout(self):
        graph=selection.select.Graph(bytearray([1,1,1,0]))
        graph.merge(0,1)
        graph.deny(2)
        data=SimpleNamespace(seqs=dict.fromkeys(["b","d","f","g"],"AA"),
                             keys=["b","d","f","g"],graph=graph,fixed={1},
                             cell=[1,2,3,None],lengths=[2,2,2,0],taxids=[5,6,7,None])
        mapping=selection.add_vertices(data,{"a":"AA","c":"AA","e":"AA"},{"a":(4,2,8),"e":(5,2,9)})
        self.assertEqual(data.keys,list("abcdefg"))
        self.assertEqual(data.fixed,{3})
        self.assertEqual(data.cell,[4,1,None,2,5,3,None])
        selection.merge_shard(data.graph,mapping,("","new","old",0,1),[(4,0),(5,1),(5,2),(6,3)])
        selection.merge_shard(data.graph,mapping,("","refs","new",0,1),[(7,4)])
        groups,_=data.graph.clean(data.fixed)
        self.assertEqual(dict(groups),{4:[4]})
        self.assertEqual(data.graph.root(1),0)
        self.assertEqual(data.graph.root(3),0)
        self.assertNotEqual(data.graph.root(5),data.graph.root(3))

    def test_contiguous_priorities(self):
        heap=[]
        for rank in (80,12,9,30,10,50,6):
            sample.offer(heap,3,rank,(rank,))
        self.assertEqual([-v[0] for v in sorted(heap,reverse=True)],[6,9,10])

    def test_reproducible_lookup_order(self):
        for size in (1,5,25,51):
            self.assertEqual(list(verify.ordered(lambda x:x,iter(range(size)))),list(range(size)))

    def test_separate_old_new_partitions(self):
        di=align.domains(12,6,5)
        self.assertEqual(len(list(align.jobs())),58)
        pairs=[]
        for job in align.jobs():
            _,a,b,i,n=job
            for q in di[a][i::n]:
                for t in di[b]:
                    if q==t:
                        self.assertFalse(align.validate_pair(job,q,t,di))
                        continue
                    self.assertTrue(align.validate_pair(job,q,t,di))
                    pairs.append((q,t))
        self.assertCountEqual(pairs,[(q,t) for q in range(23) for t in range(23)
                                    if q!=t and (q in di["new"] or t in di["new"])])

    def test_wrong_shard_and_offset(self):
        di=align.domains(12,31,5)
        job=next(align.jobs())
        self.assertTrue(align.validate_pair(job,12,0,di))
        self.assertFalse(align.validate_pair(job,13,0,di))
        self.assertFalse(align.validate_pair(job,12,12,di))
        self.assertFalse(align.validate_pair(job,0,12,di))

    def test_rank_boundary_and_corruption(self):
        with TemporaryDirectory() as t:
            manifest=Path(t)/"extra.tsv"
            fasta=Path(t)/"extra.fasta"
            lines=["cluster\tcandidate_accession\tlength\tlength_bin\tpriority_sha256\tsequence_sha256"]
            seqs=[]
            for i,n in enumerate((300,301)):
                acc="P0000"+str(i)
                k="UniRef90_"+acc
                seq="A"*n
                seqs.extend([">"+k,seq])
                rank=sha256(b"uniref90-candidates-v1\0"+b"42\0"+k.encode()).hexdigest()
                lines.append("\t".join([k,acc,str(n),sample.BINS[i],rank,sha256(seq.encode()).hexdigest()]))
            manifest.write_text("\n".join(lines)+"\n")
            fasta.write_text("\n".join(seqs)+"\n")
            verify.validate_rows(manifest,fasta,dict.fromkeys(sample.BINS,"0"),1)
            with self.assertRaises(ValueError):
                verify.validate_rows(manifest,fasta,dict.fromkeys(sample.BINS,"f"*64),1)
            fasta.write_text(fasta.read_text()+"unexpected\n")
            with self.assertRaises(ValueError):
                verify.validate_rows(manifest,fasta,dict.fromkeys(sample.BINS,"0"),1)
