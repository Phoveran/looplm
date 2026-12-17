"""Independently replay v04 component membership and deterministic selection from saved edges."""
import csv
import hashlib
import json
import os
import runpy
import socket
import tempfile
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
V = runpy.run_path(str(ROOT/"scripts/verify-v04-blind.py"))
sha,rows,load,fasta = V["sha"],V["rows"],V["load"],V["fasta"]
OUT,DATA,WORK = V["OUT"],V["DATA"],V["WORK"]


def replay():
    lock = load(OUT/"freeze.json")
    audit = load(OUT/"audit.json")
    assert sha(OUT/"audit.json") == lock["audit_sha256"]
    old = V["V"]
    evidence = load(DATA/"expanded/audit.json")["protected_input_sha256"]
    _,ids,hashes = old["protect"](evidence,rows(old["ORIGINAL"]/"manifest.tsv"),"expanded")
    for r in rows(DATA/"expanded/splits/manifest.tsv"):
        ids.update([r["accession"],r["representative_accession"]])
        hashes.add(r["sha256"])
    hashes.add(V["digest"]("ACDEFGHIKLMNPQRSTVWY"))
    src = DATA/"work/representatives.tsv"
    assert sha(src) == audit["source_files"][str(src)]
    with src.open() as stream:
        meta = {r["cluster"]:(r["accession"],r["sha256"],r["domain"],r["length_bin"])
                for r in csv.DictReader(stream,delimiter="\t")}
    keys = {k for k,(acc,h,_,_) in meta.items() if k not in ids and acc not in ids and h not in hashes}
    assert len(keys) == audit["exact_unseen"]
    blocked = set(meta)-keys
    # Separate implementation: construct undirected adjacency and traverse connected
    # components, including paths that cross multiple versions of the saved searches.
    edges = defaultdict(set)
    def incorporate(name, pairs):
        if name.endswith("self"):
            for a,b in pairs:
                edges[a].add(b)
                edges[b].add(a)
        else:
            idx = int(name.startswith(("from-","history-")))
            blocked.update(pair[idx] for pair in pairs)

    for file,h in audit["archived_alignments"].items():
        assert sha(Path(file)) == h
        archive = load(Path(file))
        incorporate(archive["audit"]["search"],archive["hits"])
    def components(allowed):
        unseen = set(allowed)
        result = {}
        while unseen:
            start = unseen.pop()
            group = {start}
            todo = [start]
            while todo:
                for neighbor in edges.get(todo.pop(),()):
                    if neighbor not in group:
                        todo.append(neighbor)
                        group.add(neighbor)
            unseen.difference_update(group)
            if group.isdisjoint(blocked):
                assert group <= allowed
                result[min(group)] = group
        return result

    def pick(pool,seed,quota):
        buckets = defaultdict(list)
        for root in pool:
            buckets[meta[root][2:]].append(root)
        assert set(buckets) == quota.keys()
        selected = {}
        for cell,bucket in buckets.items():
            priority = lambda key: (hashlib.sha256(f"confirmation:{seed}:{key}".encode()).hexdigest(),key)
            for root in sorted(bucket,key=priority)[:quota[cell]]:
                for key in pool[root]:
                    selected[key] = root
        return selected

    eligible = components(keys)
    assert len(eligible) == audit["prior_eligible_clusters"]
    assert sum(map(len,eligible.values())) == audit["prior_eligible_sequences"]
    stage = pick(eligible,14304,V["check_strata"](audit["screen_strata"],len(eligible),18000))
    panel = set(stage)
    trace = []
    for i,round_info in enumerate(audit["search_stages"]):
        label = round_info["stage"]
        folder = WORK/label
        seqs = fasta(folder/"test.fasta")
        assert seqs.keys() == stage.keys()
        assert all(V["digest"](seq) == meta[k][1] for k,seq in seqs.items())
        for rec in round_info["records"]:
            name = rec["report"]["search"]
            path = folder/(name+".json")
            assert sha(path) == rec["receipt_sha256"]
            incorporate(name,load(path)["hits"])
        pool = components(panel)
        counts = defaultdict(int)
        for root in pool:
            counts[meta[root][2:]] += 1
        quotas = {cell: n*8000//len(pool) for cell,n in counts.items()}
        for cell in sorted(counts,key=lambda c: (-(counts[c]*8000%len(pool)),c))[:8000-sum(quotas.values())]:
            quotas[cell] += 1
        chosen = pick(pool,4304,quotas)
        trace.append(dict(stage=label,panel_sequences=len(stage),eligible_clusters=len(pool),
                          next_sequences=len(chosen),unchanged=stage==chosen))
        stage = chosen
    assert trace[-1]["unchanged"]
    assert stage == {r["accession"]:r["cluster_id"] for r in rows(OUT/"splits/manifest.tsv")}
    assert len(set(stage.values())) == 8000
    return dict(host=socket.gethostname().split(".")[0],verified_utc=datetime.now(timezone.utc).isoformat(),
                freeze_sha256=sha(OUT/"freeze.json"),replay_sha256=sha(Path(__file__)),
                method="Independent undirected graph traversal, quota recomputation and seeded rank replay",
                exact_unseen=len(keys),prior_eligible_clusters=len(eligible),
                selected_cluster_assignments_checked=len(stage),stages=trace,passed=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Use Python without -O")
    result = replay()
    with tempfile.NamedTemporaryFile(mode="w",dir=OUT,delete=False) as stream:
        json.dump(result,stream,indent=2)
        stream.write("\n")
    os.replace(stream.name,OUT/"selection-replay.json")
    print(json.dumps(result))
