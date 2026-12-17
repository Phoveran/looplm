"""Check fixed baseline likelihood fixtures against the entire upstream candidate pool."""
import argparse
import ast
import hashlib
import json
import re
from pathlib import Path


def sha(value):
    return hashlib.sha256(value).hexdigest()


def main(root, output):
    likelihood = root / "vendor/progen/progen2/likelihood.py"
    diagnostic = root / "runs/baseline/official-likelihood.log"
    pool = root / "data/candidates/uniref90-2026_04-seed42/candidates.fasta"
    pattern = re.compile(r"[12]?[ACDEFGHIKLMNPQRSTVWYUX]{50,}[12]?")
    literals = [n.value for n in ast.walk(ast.parse(likelihood.read_text()))
                if isinstance(n, ast.Constant) and isinstance(n.value, str)]
    evidence = {s.strip("12") for s in literals + diagnostic.read_text().splitlines() if pattern.fullmatch(s)}
    historical_hashes = {sha(sequence.encode()) for s in evidence for sequence in (s, s[::-1])}
    matches = []
    records = 0
    with pool.open() as source:
        accession = None
        chunks = []
        for line in source:
            if line.startswith(">"):
                if accession is not None:
                    records += 1
                    if sha("".join(chunks).encode()) in historical_hashes:
                        matches.append(accession)
                accession = line[1:].split()[0]
                chunks = []
            else:
                chunks.append(line.strip())
        if accession is not None:
            records += 1
            if sha("".join(chunks).encode()) in historical_hashes:
                matches.append(accession)
    assert records == 40000 and len(evidence) >= 4
    result = {"method": "All fixed 50+ residue amino acid strings from local upstream likelihood.py and the actual project baseline log, allowing either orientation and stripping boundary tokens. Exact SHA256 compared with every original candidate.",
              "candidate_sequences": records, "distinct_fixtures": len(evidence), "fixture_orientation_sha256": sorted(historical_hashes),
              "overlapping_candidate_ids": matches, "source_sha256": {str(p.relative_to(root)): sha(p.read_bytes()) for p in (likelihood, diagnostic, pool)}}
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(records, len(evidence), len(matches))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    main(Path(__file__).resolve().parents[1], args.output)
