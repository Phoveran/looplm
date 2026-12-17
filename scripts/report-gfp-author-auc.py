"""Use verified author GFP binary labels on their exact subset to compare official checkpoints."""
import csv
import gzip
import hashlib
import json
import runpy
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/"runs/eval-size-v02/fluorescence"
ranks = runpy.run_path(str(ROOT/"scripts/report-tape-fluorescence.py"))["ranks_for_counts"]


def auc(y, inverse, counts):
    positive = counts*y
    npos = positive.sum()
    nneg = counts.sum()-npos
    numerator = np.sum(positive*ranks(inverse,counts))-npos*(npos+1)/2
    return numerator/(npos*nneg)


def compute():
    labelpath = OUT/"author-binary/labels.tsv.gz"
    with gzip.open(labelpath,"rt") as f:
        rows = list(csv.DictReader(f,delimiter="\t"))
    names = ["progen2-small","progen2-medium"]
    ids = [r["sha256"] for r in rows]
    y = np.array([int(r["binary"]) for r in rows])
    assert len(ids)==len(set(ids))==25517 and set(y)=={0,1} and y.sum()==8506
    spearman = json.loads((OUT/"result.json").read_text())
    inv = []
    for name in names:
        by_id = {}
        for path in sorted((OUT/"shards").glob(name+"-*.json")):
            assert hashlib.sha256(path.read_bytes()).hexdigest() == spearman["shard_sha256"][path.name]
            by_id.update(json.loads(path.read_text())["scores"])
        scores = np.array([by_id[i] for i in ids])
        inv.append(np.unique(scores,return_inverse=True)[1])
        negative = np.sort(scores[y==0])
        positive = scores[y==1]
        pairs = (negative.searchsorted(positive,side="left")+negative.searchsorted(positive,side="right"))/2
        assert abs(pairs.mean()/len(negative) - auc(y,inv[-1],np.ones(len(y)))) < 1e-12
    points = [auc(y,inv_i,np.ones(len(y))) for inv_i in inv]
    rng = np.random.default_rng(42)
    draws = []
    for _ in range(2000):
        c = np.bincount(rng.integers(len(y),size=len(y)),minlength=len(y))
        small,medium = [auc(y,i,c) for i in inv]
        draws.append([small,medium,medium-small])
    interval=np.quantile(draws,[0.025,0.975],axis=0)
    result=dict(source="Zenodo 7877981 fitness_data/data/tape_fluor/test_binary.npy",
                label_table_sha256=hashlib.sha256(labelpath.read_bytes()).hexdigest(),
                protocol_sha256=spearman["protocol_sha256"],n=len(y),positive=int(y.sum()),negative=int(len(y)-y.sum()),
                draws=2000,seed=42,uncertainty="paired bootstrap on the identical assayed GFP sequences",
                metrics={key:dict(estimate=float(value),ci95=interval[:,i].tolist()) for i,(key,value) in enumerate(zip(
                    [*names,"medium_minus_small"],[*points,points[1]-points[0]]))})
    (OUT/"author-auc.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(result["metrics"])


if __name__=="__main__":
    compute()
