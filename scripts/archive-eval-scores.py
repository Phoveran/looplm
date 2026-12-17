"""Verify frozen evaluation raw scores and pack a portable, deterministic archive."""
import argparse
import gzip
import hashlib
import json
import math
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = Path("runs/eval-size-v02")
LEGACY = Path("runs/formal-eval-v01/results/test")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    root = args.root.resolve()
    archive = root / OUT / "raw-scores.tar.gz"
    models = json.loads((root / "runs/model-size-loss/measurements.json").read_text())["rows"]
    protocol_path = root / OUT / "protocol.json"
    registered = json.loads(protocol_path.read_text())["models"]
    if len(registered) != 20 or registered != [{k: r[k] for k in registered[0]} for r in models]:
        raise ValueError("Model registry and pre-registered model list differ")
    frozen = json.loads((root / OUT / "confirmation/freeze.json").read_text())
    formal = json.loads((root / "runs/formal-matrix-v01/plan.json").read_text())
    historical_sha = formal["inputs_sha256"]["runs/data-audit/trial-5m-seed42/splits/manifest.tsv"]
    registry = {(f"{r['schedule']}-{r['seed']}-e10-k{r['k_eval']}" if r["schedule"] else r["model"]): r for r in models}
    if len(registry) != 20:
        raise ValueError("Expected twenty model rows")
    historic = {name: LEGACY / f"{name}.json" for name, r in registry.items() if r["schedule"]}
    historic.update({name: OUT / f"test/{name}.json" for name in ("progen2-small", "progen2-medium")})
    confirm = {name: OUT / f"confirmation/scores/{name}.json" for name in registry}
    members = {}
    small_replication = {}
    for split, paths in (("historical", historic), ("confirmation", confirm)):
        reference = None
        for name, path in paths.items():
            raw = (root / path).read_bytes()
            report = json.loads(raw)
            rows = report["sequences"]
            expected_manifest = historical_sha if split == "historical" else frozen["manifest_sha256"]
            if report["manifest_sha256"] != expected_manifest:
                raise ValueError(f"Manifest hash mismatch for {path}")
            ids = [(s["accession"], s["cluster_id"], s["residues"]) for s in rows]
            if reference is None:
                reference = ids
            if ids != reference or len({r[0] for r in ids}) != len(rows):
                raise ValueError(f"Paired membership or order mismatch in {path}")
            tokens = sum(s["residues"] for s in rows)
            nll = math.fsum(s["loss_sum"] for s in rows) / tokens
            if (not math.isclose(nll, report["metrics"]["residue_nll"], rel_tol=1e-8)
                    or tokens != report["metrics"]["residue_tokens"]
                    or tokens + len(rows) != report["metrics"]["training_tokens"]
                    or report["execution"]["checkpoint_sha256"] != registry[name]["checkpoint_sha256"]):
                raise ValueError(f"Counts, loss reconstruction or model hash mismatch in {path}")
            members[str(path)] = dict(sha256=hashlib.sha256(raw).hexdigest(), bytes=len(raw),
                                      dataset=split, model=name)
            if split == "historical" and name == "progen2-small":
                original = LEGACY / "baseline-k1.json"
                old = json.loads((root / original).read_text())
                if [(s["accession"], s["cluster_id"], s["residues"]) for s in old["sequences"]] != ids:
                    raise ValueError("Historical baseline membership differs")
                difference = max(abs(x["loss_sum"] - y["loss_sum"]) for x, y in zip(rows, old["sequences"]))
                if difference > 1e-6:
                    raise ValueError(f"Historical baseline replication max absolute loss difference = {difference}")
                small_replication = dict(sequences=len(rows), residues=tokens, max_abs_sequence_loss_sum=difference,
                    abs_residue_nll=abs(nll - old["metrics"]["residue_nll"]))
                members[str(original)] = dict(sha256=digest(root / original), bytes=(root / original).stat().st_size,
                                              dataset=split, model="progen2-small (archived)")
    index = root / OUT / "raw-scores-index.json"
    index.write_text(json.dumps(dict(files=members, small_replication=small_replication,
        protocol_sha256=digest(protocol_path), historical_manifest_sha256=historical_sha,
        confirmation_manifest_sha256=frozen["manifest_sha256"]), indent=2) + "\n")
    temp = archive.with_suffix(".pending")
    with temp.open("wb") as stream, gzip.GzipFile(filename="", fileobj=stream, mode="wb", mtime=0) as compressed:
        with tarfile.open(fileobj=compressed, mode="w") as bundle:
            for path in sorted([Path(k) for k in members] + [index.relative_to(root)]):
                with (root / path).open("rb") as handle:
                    info = tarfile.TarInfo(str(path))
                    info.size = (root / path).stat().st_size
                    bundle.addfile(info, handle)
    temp.replace(archive)
    with tarfile.open(archive, mode="r:gz") as bundle:
        for item in bundle.getmembers():
            if item.name in members:
                if hashlib.sha256(bundle.extractfile(item).read()).hexdigest() != members[item.name]["sha256"]:
                    raise ValueError(f"Archive mismatch: {item.name}")
    (archive.parent / "raw-scores.tar.gz.sha256").write_text(f"{digest(archive)}  {archive.name}\n")
    print(f"Verified {len(members)} raw JSONs; {archive.stat().st_size} compressed bytes")


if __name__ == "__main__":
    main()
