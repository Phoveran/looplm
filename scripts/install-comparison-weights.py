#!/usr/bin/env python3
"""Install a pinned official ProGen2 checkpoint using only the Python standard library."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial
import fcntl
import hashlib
import json
import os
import shutil
from pathlib import Path, PurePosixPath
from http.client import IncompleteRead
import tarfile
import tempfile
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


@dataclass(frozen=True)
class Artifact:
    size: int
    generation: str
    md5: str


CATALOG = {
    "progen2-medium": Artifact(2837387671, "1655759207466522", "d0de9321733670c9a9dbca6d06ca0f67"),
    "progen2-large": Artifact(5137860178, "1655759261995384", "b19609034942ba57e21a086a8f1652c9"),
}
CHUNK = 32 * 1024 ** 2
BLOCK = 1024 ** 2
FILES = {"config.json", "pytorch_model.bin"}
RECEIPT = "official-checkpoint.json"


def hashes(path, names):
    digests = {name: hashlib.new(name) for name in names}
    with path.open("rb") as stream:
        for buf in iter(lambda: stream.read(BLOCK), b""):
            for digest in digests.values():
                digest.update(buf)
    return {name: digest.hexdigest() for name, digest in digests.items()}


def download_range(url, artifact, start, stop, target, offset, obsolete=None):
    request = Request(url, headers={"Range": f"bytes={start}-{stop}", "Accept-Encoding": "identity"})
    for attempt in range(5):
        if obsolete is not None and obsolete():
            return False
        try:
            with urlopen(request, timeout=120) as response:
                h = response.headers
                if (response.status != 206 or h.get("Content-Range") != f"bytes {start}-{stop}/{artifact.size}"
                        or h.get("x-goog-generation") != artifact.generation):
                    raise ValueError(f"Unexpected range or generation for bytes {start}-{stop}")
                target.seek(offset)
                remaining = stop - start + 1
                while remaining:
                    data = response.read(min(remaining, BLOCK))
                    if not data:
                        raise OSError(f"Short read for bytes {start}-{stop}")
                    target.write(data)
                    remaining -= len(data)
                    if obsolete is not None and obsolete():
                        return False
                if response.read(1):
                    raise ValueError("Range payload exceeds its declared size")
                target.flush()
                os.fsync(target.fileno())
                return True
        except (OSError, URLError, IncompleteRead) as exc:
            if isinstance(exc, HTTPError) and exc.code < 500 and exc.code not in (408, 429):
                raise
            if attempt == 4:
                raise
            time.sleep(2 ** attempt)


def range_paths(state, artifact, start):
    stop = min(start + CHUNK, artifact.size) - 1
    stem = f"{start}-{stop}"
    return stop, state / f"{stem}.ok", state / "prefetch" / f"{stem}.bin"


def has_size(path, size):
    try:
        return path.stat().st_size == size
    except FileNotFoundError:
        return False


def prefetch_range(url, artifact, state, final, start):
    stop, marker, blob = range_paths(state, artifact, start)
    def obsolete():
        return marker.is_file() or (final / RECEIPT).is_file()

    if obsolete() or has_size(blob, stop - start + 1):
        return
    # All prefetchers and new installers open the same persistent lock inode on NFS.
    with blob.with_suffix(".lock").open("a+b") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        if obsolete() or has_size(blob, stop - start + 1):
            return
        part = blob.with_suffix(".part")
        try:
            with part.open("wb") as out:
                complete = download_range(url, artifact, start, stop, out, 0, obsolete)
            if complete and not obsolete():
                if not has_size(part, stop - start + 1):
                    raise ValueError(f"Unexpected prefetch size for {start}-{stop}")
                part.replace(blob)
        finally:
            part.unlink(missing_ok=True)


def fetch_range(url, artifact, archive, state, start):
    stop, marker, blob = range_paths(state, artifact, start)
    if marker.is_file() and not blob.exists():
        return
    with blob.with_suffix(".lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not marker.is_file():
            with archive.open("r+b") as out:
                if has_size(blob, stop - start + 1):
                    with blob.open("rb") as src:
                        out.seek(start)
                        shutil.copyfileobj(src, out, BLOCK)
                    out.flush()
                    os.fsync(out.fileno())
                else:
                    download_range(url, artifact, start, stop, out, start)
            marker.touch()
        blob.unlink(missing_ok=True)


def coverage(artifact, state, final):
    starts = range(0, artifact.size, CHUNK)
    archive_exists = has_size(state / "archive.partial", artifact.size)
    archived = prefetched = covered_bytes = 0
    missing = []
    for start in starts:
        stop, marker, blob = range_paths(state, artifact, start)
        size = stop - start + 1
        if archive_exists and marker.is_file():
            archived += 1
        elif has_size(blob, size):
            prefetched += 1
        else:
            missing.append([start, stop])
            continue
        covered_bytes += size
    published = (final / RECEIPT).is_file()
    return {"generation": artifact.generation, "published": published, "total_ranges": len(starts),
            "archive_ranges": archived, "additional_prefetched_ranges": prefetched,
            "covered_bytes": covered_bytes, "archive_bytes": artifact.size, "missing_ranges": missing,
            "ready_for_handoff": not published and not missing}


def archive_hashes(url, artifact, archive, state, workers):
    if not archive.is_file() or archive.stat().st_size != artifact.size:
        for marker in state.glob("*.ok"):
            marker.unlink()
        with archive.open("wb") as out:
            out.truncate(artifact.size)
    (state / "prefetch").mkdir(exist_ok=True)
    starts = range(0, artifact.size, CHUNK)
    with ThreadPoolExecutor(workers) as pool:
        for _ in pool.map(lambda start: fetch_range(url, artifact, archive, state, start), starts):
            pass
    checks = hashes(archive, ("md5", "sha256"))
    if archive.stat().st_size != artifact.size or checks["md5"] != artifact.md5:
        for marker in state.glob("*.ok"):
            marker.unlink()
        raise ValueError("Archive checksum mismatch. Rerun to fetch fresh ranges.")
    return checks


def unpack(archive, dest, artifact):
    extracted = {}
    with tarfile.open(archive, mode="r|gz") as tar:
        for member in tar:
            path = PurePosixPath(member.name)
            if path.is_absolute() or ".." in path.parts or not (member.isdir() or member.isreg()):
                raise ValueError(f"Unexpected tar entry {member.name!r}")
            if member.isdir() or path.name not in FILES:
                continue
            if path.name in extracted or not (0 < member.size <= artifact.size * 3):
                raise ValueError(f"Duplicate or oversized checkpoint member {member.name!r}")
            dest_file = dest / path.name
            digest = hashlib.sha256()
            with tar.extractfile(member) as source, dest_file.open("xb") as out:
                for buf in iter(lambda: source.read(BLOCK), b""):
                    digest.update(buf)
                    out.write(buf)
            if dest_file.stat().st_size != member.size:
                raise ValueError(f"Incomplete checkpoint file {path.name}")
            extracted[path.name] = digest.hexdigest()
    if extracted.keys() != FILES or not isinstance(json.loads((dest / "config.json").read_bytes()), dict):
        raise ValueError("Archive must contain exactly one model config and one weight file")
    return extracted


def install(model, checkpoint_dir, workers, prefetch_only=False, show_coverage=False):
    artifact = CATALOG[model]
    url = (f"https://storage.googleapis.com/sfr-progen-research/checkpoints/{model}.tar.gz"
           f"?generation={artifact.generation}")
    expected = {"model": model, "source_url": url, "generation": artifact.generation,
                "archive_bytes": artifact.size, "archive_md5": artifact.md5}
    final = checkpoint_dir / model
    state = checkpoint_dir / f".{model}-{artifact.generation}"
    if show_coverage:
        print(json.dumps(coverage(artifact, state, final)), flush=True)
        return
    state.mkdir(parents=True, exist_ok=True)
    if prefetch_only:
        (state / "prefetch").mkdir(exist_ok=True)
        starts = reversed(range(0, artifact.size, CHUNK))
        with ThreadPoolExecutor(workers) as pool:
            for _ in pool.map(partial(prefetch_range, url, artifact, state, final), starts):
                pass
        print(json.dumps(coverage(artifact, state, final)), flush=True)
        return
    with (state / "install.lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if final.exists():
            record = json.loads((final / RECEIPT).read_text())
            if (any(record.get(key) != value for key, value in expected.items())
                    or set(record["files_sha256"]) != FILES
                    or any(hashes(final / f, ("sha256",))["sha256"] != sha for f, sha in record["files_sha256"].items())):
                raise ValueError(f"Existing checkpoint at {final} differs from the pinned receipt")
            print(f"Verified existing checkpoint at {final}", flush=True)
            return
        archive = state / "archive.partial"
        print(f"Fetching or resuming {model} ({artifact.size:,} bytes)", flush=True)
        archive_sha = archive_hashes(url, artifact, archive, state, workers)["sha256"]
        # The staging directory and final directory share a filesystem for atomic publication.
        with tempfile.TemporaryDirectory(dir=checkpoint_dir, prefix=f".{model}.extract-") as tmp:
            staging = Path(tmp) / "checkpoint"
            staging.mkdir()
            files_sha = unpack(archive, staging, artifact)
            record = dict(expected, archive_sha256=archive_sha, files_sha256=files_sha)
            (staging / RECEIPT).write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
            staging.rename(final)
        archive.unlink()
        for marker in state.glob("*.ok"):
            marker.unlink()
        print(f"Installed {final}\n{json.dumps(record, sort_keys=True)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=sorted(CATALOG))
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("assets/checkpoints"))
    parser.add_argument("--workers", type=int, default=8, choices=range(1, 33), metavar="1..32")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--prefetch-only", action="store_true",
                       help="Claim ranges from the tail and stage complete files without touching the archive")
    modes.add_argument("--coverage", action="store_true",
                       help="Read-only snapshot of completed archive ranges plus distinct staged ranges")
    args = parser.parse_args()
    install(args.model, args.checkpoint_dir, args.workers, args.prefetch_only, args.coverage)


if __name__ == "__main__":
    main()
