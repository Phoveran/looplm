"""Build the held-out v04 evaluation panel only. There is no inference or training code."""
import argparse
import csv
import fcntl
import hashlib
import json
import os
import runpy
import socket
import tempfile
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
B = runpy.run_path(str(ROOT / "scripts/build-v03-data.py"))
V, S, D, W = B["V2"], B["S"], B["BASE"], B["WORK"]
sha, digest, load, rows = B["sha"], B["h"], V["load"], B["rows"]
OUT = Path("runs/improve-v04/blind")
WORK = OUT.parent / "blind-work"
TARGET, SCREEN, SEED = 8000, 18000, 4304
PINS = {"blind": "720b5310fb3a0dd7f93594c97d124226abcc01f5f6d578deec05949c5d83ae9d",
        "expanded": "5aa22c7ea7974bcd8ace306e795f19507e1b535d89a6c64556cbace6d9751a20"}
HOST = socket.gethostname().split(".")[0]


def put(file, obj):
    file.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=file.parent, delete=False) as tmp:
        json.dump(obj, tmp, sort_keys=True, indent=2)
        tmp.write("\n")
    os.replace(tmp.name, file)


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def inventory():
    source = load(W / "candidates/summary.json")
    proof = load(W / "verification.json")
    assert source["release"] == "2026_04" and source["seed"] == 42 and source["target"] == 220000
    assert source["compressed_sha256"] == "6051bf0f821f1680fe6a1173b5f0cb92cd9bc83b5246f5285d3f95e10ba7f8b8"
    assert source["output_sha256"] == proof["candidate_sha256"]
    for name, val in source["output_sha256"].items():
        assert sha(W / "candidates" / name) == val
    assert sha(W / "representatives.tsv") == proof["representatives_sha256"]
    meta = {r["cluster"]: r for r in rows(W / "representatives.tsv")}
    assert len(meta) == len({r["sha256"] for r in meta.values()}) == 208794
    seqs = B["read"](W / "candidates/candidates.fasta")
    assert all(len(seqs[k]) == int(r["length"]) and digest(seqs[k]) == r["sha256"]
               and r["length_bin"] == V["length_bin"](len(seqs[k])) for k, r in meta.items())
    history, ids, hashes, files = B["history"](meta)
    v02_ids, v02_hashes = ids.copy(), hashes.copy()
    v02_history = B["merged"](history.values())
    for name, pin in PINS.items():
        path = D / name
        lock = load(path / "freeze.json")
        assert sha(path / "freeze.json") == pin and sha(path / "audit.json") == lock["audit_sha256"]
        assert sha(V["BINARY"]) == lock["mmseqs_sha256"]
        assert sha(path / "splits/manifest.tsv") == lock["manifest_sha256"]
        for part, val in lock["fasta_sha256_by_split"].items():
            assert sha(path / f"splits/{part}.fasta") == val
        files.update({str(p): sha(p) for p in (path / "freeze.json", path / "splits/manifest.tsv",
                      *(path / f"splits/{part}.fasta" for part in lock["fasta_sha256_by_split"]))})
        if name == "expanded":
            pre_ids, pre_hashes = ids.copy(), hashes.copy()
        for r in rows(path / "splits/manifest.tsv"):
            ids.update((r["accession"], r["representative_accession"]))
            hashes.add(r["sha256"])
    audit = load(D / "expanded/audit.json")
    assert sha(W / "verification.json") == audit["representative_evidence_sha256"]
    assert all(files[k] == val for k, val in audit["protected_input_sha256"].items())
    history["blind_v03"] = B["read"](D / "blind/splits/test.fasta")
    old_train = history["train"]
    pre_history = B["merged"](v for k,v in history.items() if k != "train")
    history["expanded_train"] = B["read"](D / "expanded/splits/train.fasta")
    assert old_train.items() <= history["expanded_train"].items()
    assert history["validation"] == B["read"](D / "expanded/splits/validation.fasta")
    # The 96th pilot sequence was filtered out before fitting. Check it too.
    raw = Path("runs/data-audit/pilot96/raw/grouped.tsv")
    table = {r["Entry"]:r["Sequence"] for r in rows(raw)}
    for r in load(raw.parents[1] / "rows.json"):
        seq = table[r["accession"]]
        assert digest(seq) == r["seq_sha256"]
        history["pilot"][r["cluster"]] = seq
    files[str(raw)] = sha(raw)
    assert len(history["pilot"]) == 96
    reference = Path("runs/baseline/reference.json")
    fixture = load(reference)["sequence"].strip("12")
    history["fixed_examples"]["example_"+digest(fixture)] = fixture
    hashes.add(digest(fixture))
    files[str(reference)] = sha(reference)
    available = lambda k, i, h: k not in i and meta[k]["accession"] not in i and meta[k]["sha256"] not in h
    exact = {k for k in meta if available(k, ids, hashes)}
    old_file = V["VERIFIED"] / "verified.tsv"
    assert sha(old_file) == proof["old_verification_sha256"]
    verified = {r["cluster"] for r in rows(old_file) if r["status"] == "verified"}
    old_blind = {k for k in verified if available(k, v02_ids, v02_hashes)}
    cell = lambda k: (meta[k]["domain"],meta[k]["length_bin"])
    buckets = defaultdict(list)
    for key in meta:
        if available(key, pre_ids, pre_hashes):
            buckets[cell(key)].append(key)
    expansion = set(old_train)
    for category,n in Counter(map(cell,old_train)).items():
        ranked = sorted(buckets[category], key=lambda k: (digest("v03-prefilter-seed4303:"+k),k))
        expansion.update(ranked[:max(120,6*n)])
    assert len(old_blind) == 11071 and len(expansion) == 138839
    files.update({str(f):sha(f) for f in [W / "candidates/summary.json", W / "verification.json",
                  W / "representatives.tsv", old_file, V["BINARY"], Path("scripts/split-homology.py"),
                  Path("scripts/build-v03-data.py"), Path("scripts/build-confirmation-set.py")]})
    arch = [("blind", old_blind, v02_history), ("expanded-6", expansion, pre_history)]
    return meta, seqs, history, exact, files, arch


def prior_graph(meta, exact, files, archives):
    graph, blocked = S["Components"](meta), set(meta)-exact
    keyed = {}
    for name, candidate, old in archives:
        folder = W / (name+"-alignments")
        known = {k:meta[k]["sha256"] for k in candidate}
        known.update({k:digest(seq) for k,seq in old.items()})
        fingerprint = lambda keys: digest("".join(k+" "+known[k]+"\n" for k in sorted(keys)))
        c, h = fingerprint(candidate), fingerprint(old)
        frozen = load(D / name.split("-")[0] / "audit.json")
        reports = {x["search"]:x for x in frozen["queries"]}
        for label, left, right in [("candidate-self",c,c),("candidate-history",c,h),("history-candidate",h,c)]:
            key = digest(left+right+files[str(V["BINARY"])]+files["scripts/split-homology.py"])
            path = folder / f"{label}-{key[:16]}.json"
            data = load(path)
            assert data["key"] == key and data["audit"] == reports[label]
            assert len(data["hits"]) == reports[label]["qualifying_nonself_rows"]
            keyed[str(path)] = sha(path)
            for a,b in data["hits"]:
                if label == "candidate-self":
                    assert a in candidate and b in candidate
                    graph.merge(a,b)
                else:
                    k, ref = (a,b) if label == "candidate-history" else (b,a)
                    assert k in candidate and ref in old
                    blocked.add(k)
    return graph,blocked,keyed


def groups(graph, keys, blocked):
    denied = {graph.root(k) for k in blocked}
    clean = defaultdict(list)
    for key in sorted(keys):
        root = graph.root(key)
        if root not in denied:
            clean[root].append(key)
    return clean


def select(pool, meta, seed, count):
    heads, strata = V["select"](pool,meta,seed,count)
    if len(heads) != count:
        raise ValueError(f"Insufficient independent components: {len(heads)} of {count}")
    return sorted(k for head in heads for k in pool[head]),strata


def job_list(refs):
    return [(direction+"-"+label, label, direction) for label in sorted(refs,key=lambda l:-len(refs[l]))
            for direction in ("to","from")] + [("self","self","self")]


def worker(threads, jobs):
    # A worker reads only the exact evaluation query and the signed comparison sources.
    if OUT.exists():
        return
    while not (WORK / "queue.json").is_file():
        time.sleep(2)
    _,_,refs,_,files,_ = inventory()
    completed = set()
    def attempt(task):
        job, label, direction = task
        target = stage / (job+".json")
        if target.exists():
            return
        with (stage / (job+".lock")).open("a") as handle:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return
            if target.exists():
                return
            query, target_set = chosen, refs.get(label,chosen)
            if direction == "from":
                query, target_set = target_set,query
            started = timestamp()
            print(started, HOST, job, len(query),len(target_set),flush=True)
            search = S["Search"](str(V["BINARY"].resolve()), entries, Path(tempfile.gettempdir()),threads,0)
            hits = [(a,b) for a,b,_ in search.hits(job,query,target_set)]
            receipt = dict(report=search.history[0],hits=hits,host=HOST,started_utc=started,
                           finished_utc=timestamp(),query_panel_sha256=plan["panel_sha256"],
                           source_sha256=plan["source_sha256"])
            assert len(hits) == receipt["report"]["qualifying_nonself_rows"]
            put(target,receipt)
            print(timestamp(),HOST,job,len(hits),flush=True)
    while not OUT.exists():
        plan = load(WORK/"queue.json")
        if time.time()-plan["started_unix"] > 3600:
            raise TimeoutError("Expired blind audit worker")
        if plan["stage"] in completed:
            time.sleep(3)
            continue
        stage = WORK / plan["stage"]
        assert digest(json.dumps(files,sort_keys=True)) == plan["source_sha256"]
        assert sha(stage/"test.fasta") == plan["panel_sha256"]
        chosen = B["read"](stage/"test.fasta")
        entries = B["merged"]([chosen,*refs.values()])
        assert len(entries) == len(chosen)+len(B["merged"](refs.values()))
        with ThreadPoolExecutor(max_workers=jobs) as pool:
            list(pool.map(attempt,job_list(refs)))
        if all((stage / (j+".json")).exists() for j,_,_ in job_list(refs)):
            completed.add(plan["stage"])
        else:
            time.sleep(3)


def audit_panel(label, selected, seqs, refs, files):
    stage = WORK / label
    stage.mkdir(exist_ok=True)
    panel = stage / "test.fasta"
    if not panel.exists():
        S["write_fasta"](panel,seqs,selected)
    assert B["read"](panel) == {k:seqs[k] for k in selected}
    plan = dict(started_unix=time.time(),stage=label,panel_sha256=sha(panel),
                source_sha256=digest(json.dumps(files,sort_keys=True)))
    put(WORK/"queue.json",plan)
    tasks = job_list(refs)
    print(timestamp(),label,len(selected),"waiting for",len(tasks),"jobs",flush=True)
    while not all((stage/(name+".json")).exists() for name,_,_ in tasks):
        if time.time()-plan["started_unix"] > 3500:
            raise TimeoutError(label)
        time.sleep(3)
    records = []
    rejected, edges = set(), []
    for name, ref, direction in tasks:
        path = stage/(name+".json")
        rec = load(path)
        assert rec["query_panel_sha256"] == plan["panel_sha256"] and rec["source_sha256"] == plan["source_sha256"]
        hits = rec.pop("hits")
        report = rec["report"]
        assert report["search"] == name and report["qualifying_nonself_rows"] == len(hits)
        nq,nt = len(selected),len(refs.get(ref,selected))
        if direction == "from":
            nq,nt = nt,nq
        assert (nq,nt) == (report["query_count"],report["target_count"])
        if direction == "self":
            edges.extend(hits)
        else:
            rejected.update(a if direction=="to" else b for a,b in hits)
        rec["receipt_sha256"] = sha(path)
        records.append(rec)
    assert rejected <= set(selected)
    return rejected,edges,records


def coordinator():
    meta,seqs,refs,exact,files,archives = inventory()
    graph,blocked,archive = prior_graph(meta,exact,files,archives)
    possible = groups(graph,exact,blocked)
    subset, first = select(possible,meta,SEED+10000,SCREEN)
    audit = dict(release="2026_04",seed=SEED,screen_seed=SEED+10000,verified_representatives=len(meta),
                 exact_unseen=len(exact),prior_eligible_sequences=sum(map(len,possible.values())),
                 prior_eligible_clusters=len(possible),screen_strata=first,source_files=files,
                 archived_alignments=archive,reference_counts={k:len(v) for k,v in refs.items()},
                 mmseqs_criteria="identity >= 30% of aligned columns and coverage >= 80% of each sequence",
                 selection="Whole connected components. Largest-remainder proportional domain by length-bin quotas, "
                           "deterministic SHA-256 rank in each cell. No scores, functions or labels used.",
                 search_stages=[])
    put(WORK/"inventory.json",audit)
    print(timestamp(),"eligible",len(possible),"screening",len(subset),flush=True)
    selected = subset
    for i in range(20):
        stage = "screen" if i == 0 else f"final-{i:02d}"
        rejected,edges,records = audit_panel(stage,selected,seqs,refs,files)
        blocked.update(rejected)
        merged = sum(graph.merge(a,b) for a,b in edges)
        audit["search_stages"].append(dict(stage=stage,records=records,new_merges=merged,
                                            rejected_sequences=len(rejected)))
        clean = groups(graph,subset,blocked)
        chosen, strata = select(clean,meta,SEED,TARGET)
        if i and not rejected and not merged and chosen == selected:
            break
        selected = chosen
    else:
        raise RuntimeError("No stable panel")
    assert len({graph.root(k) for k in selected}) == TARGET
    audit.update(strata=strata,eligible_clusters=len(clean),eligible_sequences=sum(map(len,clean.values())),
                 final_stage=stage,final_self_edges=edges)
    with tempfile.TemporaryDirectory(dir=OUT.parent) as temporary:
        publish = Path(temporary)/"blind"
        splits = publish/"splits"
        splits.mkdir(parents=True)
        S["write_fasta"](splits/"test.fasta",seqs,selected)
        assert sha(splits/"test.fasta") == sha(WORK/stage/"test.fasta")
        with (splits/"manifest.tsv").open("w") as stream:
            writer = csv.DictWriter(stream,fieldnames=B["COLS"],delimiter="\t",lineterminator="\n")
            writer.writeheader()
            for k in selected:
                writer.writerow(B["manifest_row"](k,meta,graph.root(k),"test"))
        put(publish/"audit.json",audit)
        residues = sum(len(seqs[k]) for k in selected)
        lock = dict(frozen_utc=timestamp(),seed=SEED,release="2026_04",use="held-out evaluation only",
                    counts=dict(sequences=len(selected),clusters=TARGET,residue_tokens=residues,
                                targets_including_eos=residues+len(selected)),
                    validation_sha256=files[str(D/"expanded/splits/validation.fasta")],
                    validation_manifest_sha256=files[str(B["OLD"]/"manifest.tsv")],
                    builder_sha256=sha(Path(__file__)),mmseqs_sha256=sha(V["BINARY"]),
                    audit_sha256=sha(publish/"audit.json"),manifest_sha256=sha(splits/"manifest.tsv"),
                    fasta_sha256=sha(splits/"test.fasta"),fasta_sha256_by_split={"test":sha(splits/"test.fasta")})
        put(publish/"freeze.json",lock)
        os.rename(publish,OUT)
        print(timestamp(),"Frozen",lock,flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=["worker","coordinator"])
    parser.add_argument("--threads",type=int,default=32)
    parser.add_argument("--jobs",type=int,default=4)
    args = parser.parse_args()
    WORK.mkdir(parents=True,exist_ok=True)
    if args.mode == "worker":
        worker(args.threads,args.jobs)
    else:
        with (WORK/"builder.lock").open("a") as handle:
            fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
            if OUT.exists():
                raise FileExistsError("Refusing to replace a frozen panel")
            coordinator()
