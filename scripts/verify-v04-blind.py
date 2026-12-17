"""Check frozen held-out data, protected metadata, directed searches and cluster labels. No model access."""
import argparse
import csv
import hashlib
import json
import os
import runpy
import socket
import tempfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
V = runpy.run_path(str(ROOT / "scripts/verify-v03-data.py"))
sha, rows, fasta = V["sha"], V["rows"], V["fasta"]
DATA = Path("runs/improve-v03/data")
OUT = Path("runs/improve-v04/blind")
WORK = OUT.parent / "blind-work"


def load(path):
    return json.loads(path.read_text())


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def check_strata(records, total, picked):
    cells = {(r["domain"],r["length_bin"]):r for r in records}
    assert len(cells) == len(records) == 12
    assert sum(r["eligible_clusters"] for r in records) == total
    quotas = {cell: r["eligible_clusters"]*picked//total for cell,r in cells.items()}
    ranked = sorted(cells,key=lambda c:(-(cells[c]["eligible_clusters"]*picked%total),c))
    for cell in ranked[:picked-sum(quotas.values())]:
        quotas[cell] += 1
    assert quotas == {c:r["selected_clusters"] for c,r in cells.items()}
    return quotas


def verify(remote):
    freeze, audit = load(OUT/"freeze.json"),load(OUT/"audit.json")
    assert freeze["release"] == audit["release"] == "2026_04"
    assert freeze["seed"] == audit["seed"] == 4304 and audit["screen_seed"] == 14304
    assert freeze["builder_sha256"] == sha(Path("scripts/build-v04-blind.py"))
    assert freeze["audit_sha256"] == sha(OUT/"audit.json")
    assert freeze["manifest_sha256"] == sha(OUT/"splits/manifest.tsv")
    assert freeze["fasta_sha256"] == sha(OUT/"splits/test.fasta") == freeze["fasta_sha256_by_split"]["test"]
    assert freeze["validation_sha256"] == sha(DATA/"expanded/splits/validation.fasta") == sha(V["ORIGINAL"]/"validation.fasta")
    assert freeze["validation_manifest_sha256"] == sha(V["ORIGINAL"]/"manifest.tsv")
    assert sha(DATA/"expanded/freeze.json") == "5aa22c7ea7974bcd8ace306e795f19507e1b535d89a6c64556cbace6d9751a20"
    assert sha(DATA/"blind/freeze.json") == "720b5310fb3a0dd7f93594c97d124226abcc01f5f6d578deec05949c5d83ae9d"
    checks = {**audit["source_files"],**audit["archived_alignments"]}
    if remote:
        assert len(audit["archived_alignments"]) == 6
        assert all(sha(Path(k)) == v for k,v in checks.items())
    else:
        for key,val in checks.items():
            if Path(key).is_file():
                assert sha(Path(key)) == val,key
    evidence = load(DATA/"expanded/audit.json")["protected_input_sha256"]
    refs, old, hashes = V["protect"](evidence,rows(V["ORIGINAL"]/"manifest.tsv"),"expanded")
    expanded = [r for r in rows(DATA/"expanded/splits/manifest.tsv") if r["split"] == "train"]
    refs["expanded_train"] = {r["accession"] for r in expanded}
    assert len(expanded) == len(refs["expanded_train"]) == 99150
    assert refs["train"] <= refs["expanded_train"]
    assert refs["expanded_train"] == fasta(DATA/"expanded/splits/train.fasta").keys()
    for r in expanded:
        old.update([r["accession"],r["representative_accession"]])
        hashes.add(r["sha256"])
    pilots = load(Path("runs/data-audit/pilot96/rows.json"))
    assert len(pilots) == len({r["cluster"] for r in pilots}) == 96
    assert all(r["cluster"] in old and r["accession"] in old and r["seq_sha256"] in hashes for r in pilots)
    refs["pilot"].update(r["cluster"] for r in pilots)
    if remote:
        raw = {r["Entry"]:r["Sequence"] for r in rows(Path("runs/data-audit/pilot96/raw/grouped.tsv"))}
        assert all(digest(raw[r["accession"]]) == r["seq_sha256"] for r in pilots)
    short = digest("ACDEFGHIKLMNPQRSTVWY")
    refs["fixed_examples"].add("example_"+short)
    hashes.add(short)
    assert {k:len(v) for k,v in refs.items()} == audit["reference_counts"] and len(refs) == 9
    data, table = fasta(OUT/"splits/test.fasta"),rows(OUT/"splits/manifest.tsv")
    records = {r["accession"]:r for r in table}
    assert len(data) == len(table) == len(records) == len({r["sha256"] for r in table})
    assert data.keys() == records.keys()
    representatives = {r["representative_accession"] for r in table}
    assert len(representatives) == len(table) and set(data).isdisjoint(old) and representatives.isdisjoint(old)
    assert {r["sha256"] for r in table}.isdisjoint(hashes)
    for key,seq in data.items():
        record = records[key]
        assert record["split"] == "test" and record["sha256"] == digest(seq)
        assert len(seq) == int(record["length"]) and not set(seq)-set("ACDEFGHIKLMNPQRSTVWY")
        low,high = map(int,record["length_bin"].split("-"))
        assert 50 <= low <= len(seq) <= high <= 512
        assert record["cluster_id"] in data and record["cluster_id"] <= key
    heads = {r["cluster_id"] for r in table}
    residues = sum(map(len,data.values()))
    assert freeze["counts"] == dict(sequences=len(data),residue_tokens=residues,
                                    targets_including_eos=residues+len(data),clusters=len(heads))
    assert len(heads) == 8000
    check_strata(audit["screen_strata"],audit["prior_eligible_clusters"],18000)
    quotas = check_strata(audit["strata"],audit["eligible_clusters"],8000)
    assert Counter((records[k]["domain"],records[k]["length_bin"]) for k in heads) == quotas
    if remote:
        with (DATA/"work/representatives.tsv").open() as stream:
            backing = {r["cluster"]:r for r in csv.DictReader(stream,delimiter="\t") if r["cluster"] in data}
        assert backing.keys() == data.keys()
        for k,r in backing.items():
            assert r["accession"] == records[k]["representative_accession"]
            assert all(r[col] == records[k][col] for col in ["length","length_bin","taxid","domain","sha256"])
    assert len(audit["search_stages"]) >= 2 and audit["search_stages"][0]["stage"] == "screen"
    final = audit["search_stages"][-1]
    assert final["stage"] == audit["final_stage"] and final["stage"].startswith("final-")
    assert final["new_merges"] == final["rejected_sequences"] == 0
    for stage in audit["search_stages"]:
        searches = {r["report"]["search"]:r for r in stage["records"]}
        assert searches.keys() == {"self"}|{d+"-"+label for label in refs for d in ("to","from")}
        n = searches["self"]["report"]["query_count"]
        assert n == searches["self"]["report"]["target_count"]
        for name,rec in searches.items():
            if remote:
                receipt = WORK/stage["stage"]/(name+".json")
                assert sha(receipt) == rec["receipt_sha256"]
                raw = load(receipt)
                assert raw["report"] == rec["report"] and raw["query_panel_sha256"] == rec["query_panel_sha256"]
                assert len(raw["hits"]) == raw["report"]["qualifying_nonself_rows"]
            report = rec["report"]
            flags = dict(zip(report["flags"][::2],report["flags"][1::2]))
            assert flags["-s"] == "7.5" and flags["-e"] == "10000" and flags["--min-seq-id"] == "0.29"
            assert int(flags["--max-seqs"]) == report["target_count"] and flags["--seq-id-mode"] == "0"
            if stage is final:
                assert n == len(data) and rec["query_panel_sha256"] == freeze["fasta_sha256"]
            if name != "self":
                direction,label = name.split("-",1)
                sizes = (n,len(refs[label])) if direction == "to" else (len(refs[label]),n)
                assert (report["query_count"],report["target_count"]) == sizes
                if stage is final:
                    assert report["qualifying_nonself_rows"] == 0
    assert len(audit["final_self_edges"]) == searches["self"]["report"]["qualifying_nonself_rows"]
    for a,b in audit["final_self_edges"]:
        assert records[a]["cluster_id"] == records[b]["cluster_id"]
    assert all(datetime.fromisoformat(r["finished_utc"]) <= datetime.fromisoformat(freeze["frozen_utc"])
               for r in final["records"])
    return dict(verified_utc=datetime.now(timezone.utc).isoformat(),host=socket.gethostname().split(".")[0] if remote else "local",
                full_shared_archive=remote,freeze_sha256=sha(OUT/"freeze.json"),counts=freeze["counts"],
                verifier_sha256=sha(Path(__file__)),validation_sha256=freeze["validation_sha256"],
                pilot_ids_and_hashes_checked=96,exact_overlaps=0,final_cross_directions=18,
                final_cross_hits=0,final_self_edges=len(audit["final_self_edges"]),strata=len(quotas),
                representative_taxids=len({r["taxid"] for r in table}),no_model_scoring=True,
                limitation="Isolation is checked against project records with heuristic MMseqs2 searches. "
                           "Individual exposure during official pretraining is unknown.")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shared",action="store_true")
    parser.add_argument("--receipt",action="store_true")
    args = parser.parse_args()
    result = verify(args.shared)
    if args.receipt:
        path = OUT / ("acceptance.json" if args.shared else "local-acceptance.json")
        with tempfile.NamedTemporaryFile(mode="w",dir=OUT,delete=False) as tmp:
            json.dump(result,tmp,indent=2)
            tmp.write("\n")
        os.replace(tmp.name,path)
    print(json.dumps(result))
