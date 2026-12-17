"""Build a deterministic ZIP from the pinned small-file inventory, without following links."""

import argparse
import hashlib
import io
from pathlib import Path, PurePosixPath
import re
from zipfile import ZipFile, ZipInfo


def package(root, manifest, expected):
    manifest = manifest.resolve().relative_to(root)
    inventory = (root / manifest).read_bytes()
    if hashlib.sha256(inventory).hexdigest() != expected:
        raise ValueError("Inventory digest mismatch")
    entries = {manifest.as_posix(): inventory}
    for line in inventory.decode("utf-8").splitlines():
        match = re.fullmatch(r"([0-9a-f]{64})  (.+)", line)
        if not match:
            raise ValueError("Malformed inventory line")
        digest, name = match.groups()
        path = PurePosixPath(name)
        if (path.is_absolute() or ".." in path.parts or name != path.as_posix()
                or "\\" in name or ":" in name or name in entries):
            raise ValueError(f"Unsafe or duplicate path: {name}")
        source = root / path
        if source.resolve() != source or not source.is_file():
            raise ValueError(f"Missing or linked file: {name}")
        payload = source.read_bytes()
        if hashlib.sha256(payload).hexdigest() != digest:
            raise ValueError(f"File digest mismatch: {name}")
        entries[name] = payload
    if len(entries) < 2:
        raise ValueError("Empty inventory")
    buffer = io.BytesIO()
    with ZipFile(buffer, "w") as archive:
        for name in sorted(entries):
            info = ZipInfo(name)
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            archive.writestr(info, entries[name])
    return buffer.getvalue()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("expected_sha256")
    parser.add_argument("output", type=Path, nargs="?", help="Omit to compute the digest only.")
    args = parser.parse_args()
    data = package(Path(__file__).resolve().parents[1], args.manifest, args.expected_sha256)
    if args.output:
        with args.output.open("xb") as target:
            target.write(data)
    print(hashlib.sha256(data).hexdigest(), len(data))
