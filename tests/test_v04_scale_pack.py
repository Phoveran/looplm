"""Synthetic tests for admission, exact token position accounting and original-row reuse."""
import csv
import hashlib
import io
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
import v04_scale_pack as p


class PackTests(unittest.TestCase):
    def setUp(self):
        c=dict(sequences=793200,residue_tokens=p.protocol.TARGET,clusters=200000,
               targets_including_eos=p.protocol.TARGET+793200)
        self.a=dict(status="accepted",release="2026_04",verifier=p.VERIFIER,no_model_scoring=True,counts=c,
                    new_cross_hits=0,exact_overlaps=0,original=99150,added=694050,validation_sequences=2479,
                    strata=12,supplement={"proof":"abc"},rounds=[dict(proposal="yes",rejected=0,direct=0)])
        self.f=dict(counts=c,builder_sha256=p.acceptance.BUILDER,release="2026_04")
        self.aud=dict(no_model_scoring=True,verified_new_cross_hits=0,original=99150,added=694050,
                      budget=p.BUDGET,exposure_target=p.protocol.TARGET,supplement={"proof":"abc"},
                      decisions=["sha"],round=0,proposal="yes")

    def test_admission(self):
        self.assertEqual(p.check_counts(self.a,self.f,self.aud),p.protocol.TARGET)
        for delta in [dict(status="provisional"),dict(new_cross_hits=1),dict(strata=11),
                      dict(supplement={"proof":"changed"}),dict(exact_overlaps=1),dict(no_model_scoring=False)]:
            with self.assertRaises(ValueError):
                p.check_counts(dict(self.a,**delta),self.f,self.aud)

    def test_missing_receipt_stops_before_inputs(self):
        with TemporaryDirectory() as tmp,patch.object(p,"ADMISSION",Path(tmp)/"missing"), \
                patch.object(p,"metadata",return_value={}),patch.object(p,"read") as read:
            with self.assertRaisesRegex(ValueError,"Awaiting independent"):
                p.accepted()
            read.assert_not_called()

    def test_exposure_tolerance(self):
        c=self.a["counts"]
        for delta in (1000127,-1000127):
            n=p.protocol.TARGET+delta
            c.update(residue_tokens=n,targets_including_eos=n+793200)
            self.assertEqual(p.check_counts(self.a,self.f,self.aud),n)
        for delta in (1000128,-1000128):
            n=p.protocol.TARGET+delta
            c.update(residue_tokens=n,targets_including_eos=n+793200)
            with self.assertRaises(ValueError):
                p.check_counts(self.a,self.f,self.aud)

    def test_fastas_and_row_order(self):
        with TemporaryDirectory() as d:
            fa=Path(d)/"train.fasta"
            manifest=Path(d)/"manifest.tsv"
            s="A"*50
            fa.write_text(">b\n"+s+"\n")
            manifest.write_text("split\taccession\tlength\tsha256\ntrain\tb\t50\t"+hashlib.sha256(s.encode()).hexdigest()+"\n")
            self.assertEqual(list(p.pairs(fa,manifest)),[("b",s)])
            for content in (">a\n"+s+"\n",">b\n"+"C"*50+"\n",">b\n"+s+"\n>c\n"+s+"\n"):
                fa.write_text(content)
                with self.assertRaises(ValueError):
                    list(p.pairs(fa,manifest))

    def test_variable_length_prefixes_and_prior_map(self):
        class Tokenizer:
            def encode(self,s):
                return SimpleNamespace(ids=[3]+[5]*(len(s)-2)+[4])
        def fp(seq):
            return hashlib.sha256(bytes(seq)).hexdigest()
        old=[3,5,5,4]
        ids,offsets,indices=[0]*9,[0]*3,[0]*2
        def run(tokens):
            return p.encode_rows([("a","AAA"),("b","AA")],Tokenizer(),{"b":(0,fp(old),2)},tokens,[0,4],
                                 ids,offsets,indices,csv.writer(io.StringIO()),3,4,fp,lambda *args:None)
        self.assertEqual(run(old),(2,5,2))
        self.assertEqual(offsets,[0,5,9])
        self.assertEqual(indices,[-1,0])
        self.assertEqual(ids,[3,5,5,5,4]+old)
        with self.assertRaises(ValueError):
            run([3,5,6,4])
