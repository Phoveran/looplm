"""One approved validation overrun. Keep the original failed lease and charge every second."""
import argparse
import hashlib
import json
import math

import v04_review_worker as worker
from v04_scale_inventory import read, require, sha

ledger = worker.ledger
ROLE = "A-k1-s44/val-07440"
NAME = "A-expanded-kd-k1-s44"
PANEL = "e952208b5d4b76229893c9ec1c068edd98c4c140fbe5ae44a092e14af00d8221"
LEASE = "042f1f8cb2b8749869f3fa0ea937ca8ff3e0ea58bc9b95c42acddee9e6477d77"
SCORE = "2c9ef96429362a3cf72895cdc69d4518c2a7ea99a436d50a41d3832ad586c486"
CHECKPOINT = "9713296c5c6b4e2bfdbd1c922b4efdaf0b1b4c10fad9ec3f8fc67f6b66737615"
LOG = "f471b6aded3492d70ef7992ac1921aa76ee47d4f9373acab22dd8ed4c2575813"


def path():
    return ledger.DIR / "exception-A-k1-s44-07440.json"


def evidence(history):
    rows = history.get(ROLE, [])
    require(hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest() == LEASE,
            "Unexpected or revised overrun receipt")
    r = rows[0]
    require(r["status"] == "failed" and r["error"] == "Device time exceeded"
            and r["allowed_seconds"] == 300 and r["end"] - r["start"] > 300,
            "Not the approved overrun")
    return dict(role=ROLE, decision=PANEL, original_attempts=rows, lease_sha256=LEASE,
                score_sha256=SCORE, checkpoint_sha256=CHECKPOINT, log_sha256=LOG,
                cross_checked_on=["dgx4", "dgx8"], review_limit_s=316800,
                disposition="Accept existing validation only. No retry. Charge full recorded occupancy.",
                authority="User approved this one exception on 2026-12-12 after cross-host verification.")


def recognized(history):
    if not path().is_file():
        return False
    require(read(path()) == evidence(history) and sha(worker.review.PANEL) == PANEL,
            "Review exception evidence changed")
    folder = worker.RUNS / NAME
    require(sha(worker.train.score_path(folder, 7440)) == SCORE and
            sha(folder / "validation-07440.log") == LOG, "Changed exception score or log")
    return True


def verified(book, history):
    from v04_review_audit import check_score
    report = evidence(history)
    require(book.pin == PANEL == sha(worker.review.PANEL) and book.plan["review_limit_s"] == 316800,
            "Wrong review scope")
    spec = read(worker.review.PANEL)["jobs"][NAME]
    folder = worker.RUNS / NAME
    identity = worker.ident(NAME, spec, book.pin)
    require(identity == read(folder / "identity.json") and
            identity["run_key"] == history[ROLE][0]["run_key"], "Wrong model identity")
    score = worker.train.score_path(folder, 7440)
    require(sha(score) == SCORE and read(score)["sha256"] == CHECKPOINT and
            sha(folder / "validation-07440.log") == LOG, "Unexpected validation files")
    check_score(read(score), spec, identity["run_key"], worker.train.snapshot(folder, 7440), 7440, True)
    return report


def allowance(plan, role, history):
    """Reserve the full overrun first, then apply the original per-role and pool rules."""
    require(role != ROLE and not role.endswith("/train") and plan["review_limit_s"] == 316800
            and recognized(history), "Only unrelated validation roles may proceed")
    # Keep the original per-role checks on every other job. Independently bound
    # the pool using all actual expenditures, including the failed 923.54s lease.
    others = {key: value for key, value in history.items() if key != ROLE}
    limit = ledger.capacity.available_seconds(plan, role, others)
    committed = []
    for key, reserve in ledger.capacity.reservations(plan).items():
        attempts = history.get(key, [])
        spent = math.fsum(r["allowed_seconds"] if r["status"] == "running" else r["end"] - r["start"]
                          for r in attempts)
        if key != role and (not attempts or attempts[-1]["status"] == "failed"):
            spent = max(reserve, spent)
        committed.append(spent)
    return max(0, min(limit, math.floor(plan["review_limit_s"] - math.fsum(committed))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    book = ledger.admitted()
    history = book.snapshot()["history"]
    result = verified(book, history)
    if args.record:
        worker.review.basis.publish_once(path(), result)
    print(ROLE, "verified", "registered", recognized(history), "GPU hours", history[ROLE][0]["gpu_hours"])
