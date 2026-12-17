"""Prepare the fixed TAPE fluorescence split and compare two frozen model scores with assay ranks."""
import argparse
import gzip
import hashlib
import json
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs/eval-size-v02/fluorescence"
SOURCE = "https://s3.amazonaws.com/songlabdata/proteindata/data_raw_pytorch/fluorescence.tar.gz"
TEST = "fluorescence/fluorescence_test.json"
TEST_SHA = "54880bbf5007a2fcdcd4c512a595183a938b8f0ef03e4a254554b09aa865c7b4"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def prepare(archive):
    with tarfile.open(archive) as tar:
        raw = tar.extractfile(TEST).read()
    if sha(raw) != TEST_SHA:
        raise ValueError("Unexpected TAPE fluorescence test file")
    records = json.loads(raw)
    sequences = sorted({r["primary"] for r in records}, key=lambda s: sha(s.encode()))
    data = "".join(sha(s.encode())+"\t"+s+"\n" for s in sequences).encode()
    OUT.mkdir(exist_ok=True,parents=True)
    files = {"sequences.tsv.gz":gzip.compress(data,mtime=0),"test.json.gz":gzip.compress(raw,mtime=0)}
    manifest = dict(archive_url=SOURCE,archive_sha256=sha(archive.read_bytes()),test_member=TEST,
                    test_sha256=sha(raw),unique_sequences=len(sequences),assays=len(records),
                    input_sha256=sha(data),protocol_sha256=sha((OUT.parent/"protocol.json").read_bytes()))
    for name, content in files.items():
        path = OUT/name
        if path.exists() and gzip.decompress(path.read_bytes()) != gzip.decompress(content):
            raise ValueError(f"Existing {path} differs")
        if not path.exists():
            path.write_bytes(content)
    source = OUT/"source.json"
    if source.exists() and json.loads(source.read_text()) != manifest:
        raise ValueError("Existing source record differs")
    if not source.exists():
        source.write_text(json.dumps(manifest,indent=2)+"\n")


def ranks_for_counts(inverse,counts):
    import numpy as np
    ties = np.bincount(inverse,weights=counts,minlength=int(inverse.max())+1)
    return (np.cumsum(ties)-(ties-1)/2)[inverse]


def paired_rho(inverses,counts):
    import numpy as np
    centered = [ranks_for_counts(inv,counts)-(counts.sum()+1)/2 for inv in inverses]
    y,*xs = centered
    yy = np.sum(counts*y*y)
    return [np.sum(counts*x*y)/np.sqrt(np.sum(counts*x*x)*yy) for x in xs]


def summarize():
    import numpy as np
    manifest = json.loads((OUT/"source.json").read_text())
    protocol = json.loads((OUT.parent/"protocol.json").read_text())
    assert manifest["protocol_sha256"] == sha((OUT.parent/"protocol.json").read_bytes())
    raw = gzip.decompress((OUT/"test.json.gz").read_bytes())
    assert sha(raw) == manifest["test_sha256"] == TEST_SHA
    rows = json.loads(raw)
    ids = [sha(row["primary"].encode()) for row in rows]
    assert len(rows) == len(set(ids)) == manifest["unique_sequences"] == manifest["assays"]
    labels = np.array([np.asarray(r["log_fluorescence"]).item() for r in rows],dtype=float)
    scores = []
    hashes = {}
    model_names = ["progen2-small","progen2-medium"]
    for name in model_names:
        by_id = {}
        groups = sorted((OUT/"shards").glob(f"{name}-*.json"))
        assert len(groups)==16
        reg = next(r for r in protocol["models"] if r["model"]==name)
        for n,path in enumerate(groups):
            part = json.loads(path.read_text())
            assert (part["model"],part["shard"],part["total_shards"])==(name,n,len(groups))
            assert part["base_sha256"] == reg["base_sha256"] and part["test_sha256"]==TEST_SHA
            assert part["protocol_sha256"]==manifest["protocol_sha256"]
            assert part["script_sha256"]==sha((ROOT/"scripts/score-tape-fluorescence.py").read_bytes())
            assert not by_id.keys() & part["scores"].keys()
            by_id.update(part["scores"])
            hashes[path.name]=sha(path.read_bytes())
        assert set(by_id)==set(ids)
        scores.append(np.array([by_id[i] for i in ids]))
    assert all(np.isfinite(v).all() for v in [labels,*scores])
    inverses = [np.unique(v,return_inverse=True)[1] for v in [labels,*scores]]
    count = len(ids)
    point = paired_rho(inverses,np.ones(count,dtype=int))
    rng = np.random.default_rng(42)
    draws = []
    for _ in range(2000):
        counts = np.bincount(rng.integers(count,size=count),minlength=count)
        small,medium = paired_rho(inverses,counts)
        draws.append([small,medium,medium-small])
    interval = np.quantile(draws,[0.025,0.975],axis=0)
    result = dict(test_sha256=TEST_SHA,protocol_sha256=manifest["protocol_sha256"],source=SOURCE,
                  assays=count,unique_sequences=count,distinct_assay_values=len(np.unique(labels)),
                  uncertainty="paired sequence bootstrap; same GFP parent, conditional on this assay dataset",
                  draws=2000,seed=42,direction="higher assay value = brighter; higher score = higher model likelihood",
                  metrics={key:dict(estimate=float(p),ci95=interval[:,i].tolist()) for i,(key,p) in enumerate(zip(
                      [*model_names,"medium_minus_small"],[*point,point[1]-point[0]]))},shard_sha256=hashes)
    (OUT/"result.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(json.dumps(result["metrics"]))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prepare",type=Path,help="Official archive; read only the fixed test member.")
    args=p.parse_args()
    if args.prepare:
        prepare(args.prepare)
    else:
        summarize()
