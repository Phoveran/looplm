"""Resume a release-pinned UniRef90 download using bounded HTTPS range requests."""

import argparse
import fcntl
import hashlib
import os
import queue
import shutil
import threading
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed
from email.utils import parsedate_to_datetime
from pathlib import Path

import requests
from urllib3.exceptions import HTTPError as StreamError

NAME = "uniref90.fasta.gz"
RELEASE = "2026_04"
SIZE = 32692271968
MD5 = "9410e1bb6269000a1b1c332854c75322"
CHUNK = 8 * 1024 * 1024
MIRRORS = [
    "https://ftp.ebi.ac.uk/pub/databases/uniprot/current_release/uniref/uniref90/",
    "https://ftp.expasy.org/databases/uniprot/current_release/uniref/uniref90/",
    "https://ftp.uniprot.org/pub/databases/uniprot/current_release/uniref/uniref90/",
    "https://ddbj.nig.ac.jp/public/mirror_database/uniprot/uniref/uniref90/",
    "https://ftp.funet.fi/pub/mirrors/ftp.ebi.ac.uk/pub/databases/uniprot/current_release/uniref/uniref90/",
]


def verify_manifest(content):
    root = ET.fromstring(content)
    node = root.find(f".//{{*}}file[@name='{NAME}']")
    if (node is None or root.findtext("{*}version") != RELEASE or
            node.findtext("{*}size") != str(SIZE) or
            node.findtext(".//{*}hash[@type='md5']") != MD5):
        raise ValueError("Mirror does not match the pinned release")


def range_response(base, start, end, session=requests):
    response = session.get(base + NAME, headers={"Range": f"bytes={start}-{end}",
                            "Accept-Encoding": "identity"}, stream=True, timeout=(8, 25))
    if (response.status_code != 206 or
            response.headers.get("Content-Range") != f"bytes {start}-{end}/{SIZE}"):
        response.close()
        response.raise_for_status()
        raise OSError(f"Unexpected byte range from {base}: {response.headers.get('Content-Range')}")
    return response


def probe(base):
    t = time.monotonic()
    with requests.get(base + "RELEASE.metalink", timeout=(6, 14)) as response:
        response.raise_for_status()
        verify_manifest(response.content)
    with range_response(base, 0, 65535) as response:
        if len(response.raw.read(decode_content=False)) != 65536:
            raise OSError("Incomplete range probe")
    return time.monotonic() - t, base


def probe_mirror(base):
    try:
        return probe(base)
    except requests.ConnectionError:
        if not base.startswith("https://ftp.ebi.ac.uk/"):
            raise
        # This public endpoint serves the same range-addressed compressed archive.
        # Check the pinned release, size and MD5 before using its HTTP endpoint.
        return probe(base.replace("https://", "http://", 1))


def transfer(index, base, parts, session):
    path = parts / f"{index:05d}.part"
    start = index * CHUNK
    end = min(start + CHUNK, SIZE) - 1
    required = end - start + 1
    received = path.stat().st_size if path.exists() else 0
    if received == required:
        return
    if received > required:
        raise ValueError(f"Oversized part {path}")
    with range_response(base, start + received, end, session) as response, path.open("ab") as output:
        # The range addresses the compressed archive, including when a mirror
        # also marks those bytes with HTTP Content-Encoding: x-gzip.
        for block in response.raw.stream(65536, decode_content=False):
            if output.tell() + len(block) > required:
                raise ValueError("Unexpected response size")
            output.write(block)
    if path.stat().st_size != required:
        raise OSError(f"Incomplete range {index}")


def download_ranges(mirrors, parts, num_parts, per_mirror):
    pending = queue.Queue()
    for i in range(num_parts):
        path = parts / f"{i:05d}.part"
        if not path.exists() or path.stat().st_size != min(CHUNK, SIZE - i * CHUNK):
            pending.put((i, 0))
    finished = num_parts - pending.qsize()
    counter_lock = threading.Lock()
    stop = threading.Event()
    cooldown = dict.fromkeys(mirrors, 0.0)

    def worker(base):
        nonlocal finished
        with requests.Session() as session:
            while not stop.is_set():
                with counter_lock:
                    delay = cooldown[base] - time.monotonic()
                if delay > 0:
                    stop.wait(delay)
                    continue
                try:
                    index, tries = pending.get_nowait()
                except queue.Empty:
                    return
                try:
                    transfer(index, base, parts, session)
                except (OSError, requests.RequestException, StreamError) as exc:
                    if tries >= 23:
                        stop.set()
                        raise
                    print(f"Retry range {index} from {base}: {exc}", flush=True)
                    pending.put((index, tries + 1))
                    response = getattr(exc, "response", None)
                    if response is not None and response.status_code in (429, 503):
                        retry_after = response.headers.get("Retry-After", "")
                        try:
                            delay = (int(retry_after) if retry_after.isdigit() else
                                     parsedate_to_datetime(retry_after).timestamp() - time.time())
                        except (TypeError, ValueError, OverflowError):
                            delay = 60
                        with counter_lock:
                            cooldown[base] = max(cooldown[base], time.monotonic() + max(1, delay))
                    else:
                        stop.wait(min(10, tries + 1))
                else:
                    with counter_lock:
                        finished += 1
                        if finished % 16 == 0 or finished == num_parts:
                            print(f"completed ranges {finished}/{num_parts}", flush=True)

    with ThreadPoolExecutor(len(mirrors) * per_mirror) as pool:
        futures = [pool.submit(worker, base) for base in mirrors for _ in range(per_mirror)]
        try:
            for future in as_completed(futures):
                future.result()
        finally:
            stop.set()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--per-mirror", type=int, choices=range(1, 17), default=8)
    args = parser.parse_args()
    root = args.directory
    root.mkdir(parents=True, exist_ok=True)
    with (root / "download.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        verify_manifest((root / "RELEASE.metalink").read_bytes())
        final = root / NAME
        if final.exists():
            raise FileExistsError(f"Archive already exists: {final}")
        parts = root / ".parts"
        parts.mkdir(exist_ok=True)
        num_parts = (SIZE + CHUNK - 1) // CHUNK
        if shutil.disk_usage(root).free < 2 * SIZE:
            raise OSError("Insufficient free space for staged assembly")
        with ThreadPoolExecutor(4) as pool:
            results = []
            for future in as_completed([pool.submit(probe_mirror, url) for url in MIRRORS]):
                try:
                    results.append(future.result())
                except (OSError, ValueError, ET.ParseError, StreamError) as exc:
                    print(f"Mirror probe: {exc}", flush=True)
        mirrors = [url for _, url in sorted(results)]
        if not mirrors:
            raise OSError("No mirror with the pinned release and working byte ranges")
        print(f"release={RELEASE} size={SIZE} mirrors={mirrors} workers_per_mirror={args.per_mirror}", flush=True)
        download_ranges(mirrors, parts, num_parts, args.per_mirror)
        staging = root / (NAME + ".assembling")
        sha, md5 = hashlib.sha256(), hashlib.md5()
        with staging.open("wb") as output:
            for i in range(num_parts):
                payload = (parts / f"{i:05d}.part").read_bytes()
                sha.update(payload)
                md5.update(payload)
                output.write(payload)
        if staging.stat().st_size != SIZE or md5.hexdigest() != MD5:
            raise ValueError("Archive checksum or size mismatch; retained parts for diagnosis")
        os.replace(staging, final)
        (root / "SHA256SUMS").write_text(f"{sha.hexdigest()}  {NAME}\n")
        for i in range(num_parts):
            (parts / f"{i:05d}.part").unlink()
        parts.rmdir()
        print(f"verified {final} sha256={sha.hexdigest()}", flush=True)


if __name__ == "__main__":
    main()
