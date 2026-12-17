"""Persistent per-task host affinity on shared storage.

Call owns_task under the existing per-task and device flock. A restart on the
winning host can resume. To transfer ownership, stop claimers, confirm the old
host has no worker or child holding the task (or fence that host), then replace
the task's link atomically with a link to the new host's ticket and restart
claimers. Elapsed time or an absent heartbeat alone cannot permit takeover.
"""
import os
from pathlib import Path
import re
import tempfile

NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,198}\Z")


def owns_task(control: Path, key: str, host: str) -> bool:
    if not NAME.fullmatch(key) or not NAME.fullmatch(host):
        raise ValueError("Unsafe task or host name")
    owners = Path(control) / "owners"
    tickets = owners / "hosts"
    tickets.mkdir(parents=True, exist_ok=True)
    ticket = tickets / host
    expected = (host + "\n").encode("ascii")
    try:
        existing = ticket.read_bytes()
    except FileNotFoundError:
        # Publish only a fully written ticket; concurrent callers on this host
        # may race to initialize it without replacing an already-published inode.
        with tempfile.NamedTemporaryFile(dir=tickets) as temp:
            temp.write(expected)
            temp.flush()
            os.fsync(temp.fileno())
            try:
                os.link(temp.name, ticket)
            except FileExistsError:
                pass
        try:
            existing = ticket.read_bytes()
        except FileNotFoundError:
            return False
    if existing != expected:
        raise RuntimeError(f"Host ticket contents disagree with its name: {ticket}")
    owner = owners / (key + ".owner")
    try:
        os.link(ticket, owner)
        return True
    except FileExistsError:
        # Only the server-side atomic link elects the first host. A reader with
        # stale negatives must defer. Owners remain immutable for live workers.
        try:
            return owner.read_bytes() == expected
        except FileNotFoundError:
            return False
    except FileNotFoundError:
        return False
