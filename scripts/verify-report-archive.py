"""Restore the formal portable archive and regenerate both reports with the standard library."""
import argparse
import hashlib
import json
import platform
import socket
import subprocess
import sys
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from zipfile import ZipFile


DIRECTORY = "runs/reproducibility/formal-v01"
INVENTORY = DIRECTORY + "/bundle.sha256"


def entries(contents):
    result = {}
    for line in contents.decode("utf-8").splitlines():
        digest, name = line.split("  ", 1)
        path = PurePosixPath(name)
        if (len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest)
                or path.is_absolute() or ".." in path.parts or "\\" in name or ":" in name
                or str(path) != name or not path.parts or name in result):
            raise ValueError(f"Invalid inventory entry: {name}")
        result[name] = digest
    return result


def restore(path, root):
    checksum = entries(Path(str(path) + ".sha256").read_bytes())
    archive_sha = hashlib.sha256(path.read_bytes()).hexdigest()
    if checksum != {path.name: archive_sha}:
        raise ValueError("Archive SHA-256 differs from checksum file")
    with ZipFile(path) as archive:
        pins = entries(archive.read(INVENTORY))
        names = archive.namelist()
        if len(names) != len(set(names)) or set(names) != set(pins) | {INVENTORY}:
            raise ValueError("Bundle inventory differs from ZIP members")
        for name, digest in pins.items():
            payload = archive.read(name)
            if hashlib.sha256(payload).hexdigest() != digest:
                raise ValueError(f"File SHA-256 differs: {name}")
            out = root / name
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(payload)
    return archive_sha, len(pins)


def verify(path):
    with TemporaryDirectory() as scratch:
        root = Path(scratch)
        archive_sha, count = restore(path, root)
        expected = entries((root / DIRECTORY / "report-hashes.sha256").read_bytes())
        for name in expected:
            (root / name).unlink()
        for script in ("report-loss-comparison.py", "report-formal-eval.py"):
            subprocess.run([sys.executable, "-I", "-B", str(root / "scripts" / script)],
                           cwd=root, check=True, stdout=subprocess.DEVNULL)
        rebuilt = {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in expected}
        if rebuilt != expected:
            raise ValueError("Regenerated reports differ from recorded SHA-256")
    return {"archive_sha256": archive_sha, "files_verified": count,
            "regenerated_reports_sha256": rebuilt, "python": platform.python_version(),
            "platform": platform.system() + " " + platform.machine(), "host": socket.gethostname()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.archive), indent=2))
