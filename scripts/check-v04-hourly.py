"""Compare verified v04 work and validation receipts. Never score models or open blind data."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import json
import math
import os
import re
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile


ROOT = Path(__file__).resolve().parents[1] / "runs/improve-v04"
BEIJING = timezone(timedelta(hours=8))


def read(path):
    return json.loads(path.read_bytes())


def collect_screen(folder, budget, now):
    """Sum only stage 2 leases. Count complete lines and published validation receipts."""
    rows, failures, seconds, devices = {}, [], [], set()
    counts = dict(reused_controls=len(budget["reused"]), formal_steps=0,
                  formal_checkpoints=0, formal_validations=0, formal_trained=0, formal_selected=0)
    for name, spec in budget["jobs"].items():
        if name in budget["reused"]:
            continue
        run = folder/"runs"/name
        info = dict(steps=0, checkpoints=0, validations=0, active=[], best_nll=None)
        rows[name] = info
        for file in sorted(run.glob("*.attempt.json")):
            receipt = read(file)
            if receipt["name"] != name:
                raise ValueError(f"Misplaced receipt {file}")
            duration = receipt.get("end",now)-receipt["start"]
            if duration < -5:
                raise ValueError("Device timestamp is in the future")
            seconds.append(max(0,duration))
            if receipt["status"] == "running":
                if receipt["uuid"] in devices:
                    raise ValueError("Device has two active leases")
                devices.add(receipt["uuid"])
                info["active"].append(receipt["role"])
                if receipt["role"] == "train":
                    info.update(host=receipt["host"],index=receipt["index"],pid=receipt["pid"])
                if duration > receipt["allowed_seconds"] + 5:
                    failures.append([name,receipt["role"],"overdue lease"])
            elif receipt["status"] == "failed":
                finished = (run/"trained.json" if receipt["role"]=="train" else
                            run/("validation-"+receipt["role"][4:]+".json"))
                if not finished.exists():
                    failures.append([name,receipt["role"],"failed attempt"])
        log = run/"steps.jsonl"
        if log.exists():
            with log.open("rb") as f:
                for line in f:
                    if not line.endswith(b"\n"):
                        break
                    row = json.loads(line)
                    if row["global_step"] != info["steps"]+1 or not math.isfinite(row["training_nll"]):
                        raise ValueError(f"Bad training log {name}")
                    info["steps"] += 1
            if info["steps"]:
                info["last_step_age_s"] = max(0,round(now-row["finished_at"]))
                if "train" in info["active"] and info["last_step_age_s"] > 300:
                    failures.append([name,"train","no update in 300s"])
        for step in budget["validation_steps"]:
            ck = run/f"step-{step:05d}.pt"
            val = run/f"validation-{step:05d}.json"
            if ck.exists() and ck.stat().st_size>0:
                info["checkpoints"] += 1
                if not val.exists() and now-ck.stat().st_mtime>300 and f"val-{step:05d}" not in info["active"]:
                    failures.append([name,step,"missing validation"])
            if val.exists():
                v = read(val)
                if (not ck.exists() or v["step"]!=step or v["sequences"]!=2479 or
                        v["residues"]!=619581 or not math.isfinite(v["residue_nll"])):
                    raise ValueError(f"Bad validation receipt {val}")
                info["validations"] += 1
                if info["best_nll"] is None or v["residue_nll"]<info["best_nll"]:
                    info.update(best_nll=v["residue_nll"],best_step=step)
        trained = (run/"trained.json").is_file()
        if trained and (info["steps"]!=budget["steps"] or info["checkpoints"]!=10):
            raise ValueError(f"Training completeness mismatch: {name}")
        if not trained and "train" not in info["active"]:
            failures.append([name,"train","no active lease"])
        counts["formal_steps"] += info["steps"]
        counts["formal_checkpoints"] += info["checkpoints"]
        counts["formal_validations"] += info["validations"]
        counts["formal_trained"] += int(trained)
        counts["formal_selected"] += int((run/"chosen.json").is_file() and info["validations"]==10)
    return counts, rows, failures, math.fsum(seconds)/3600


def collect_scale(work, plan):
    """Track CPU work separately from GPU leases and accepted training rows."""
    summary = work/"candidates/summary.json"
    progress = work/"representatives-progress.json"
    final = work/"verification.json"
    counts = dict(scale_source_records=0, scale_sampled=0, scale_verified_batches=0,
                  scale_novel_checked=0, scale_novel_verified=0, scale_representatives_complete=0)
    if not summary.is_file():
        if progress.exists() or final.exists():
            raise ValueError("Representative lookup without a sample receipt")
        with (work/"sample.log").open() as log:
            maximum = max((int(m[1].replace(",", "")) for line in log if line.endswith("\n")
                           and (m := re.match(r"^Read ([\d,]+) records in ", line))), default=0)
        if maximum > 125724408:
            raise ValueError("Impossible source record count")
        counts["scale_source_records"] = maximum
        return counts
    sample = read(summary)
    if not (sample["release"] == "2026_04" and sample["records_read"] == 125724408
            and sample["seed"] == plan["seed"] == 42 and sample["compressed_sha256"] == plan["source_sha256"]
            and sample["code_sha256"] == plan["sample_code_sha256"]
            and sum(b["selected"] for b in sample["bins"]) == sample["target"] == plan["pool_target"] == 1600000
            and all((summary.parent/name).is_file() for name in ("candidates.tsv", "candidates.fasta"))):
        raise ValueError("Invalid scale sample receipt")
    counts.update(scale_source_records=sample["records_read"], scale_sampled=sample["target"])
    if final.is_file():
        result = read(final)
        if not (result["release"] == sample["release"] and result["source_sha256"] == plan["source_sha256"]
                and result["candidate_sha256"] == sample["output_sha256"]
                and result["earlier_verified"] == 208794 and result["reused_candidates"] == 220000
                and len(result["new_batch_sha256"]) == 14375 and (work/"representatives.tsv").is_file()
                and len(result["strata"]) == 12 and sum(result["strata"].values()) == result["total_verified"]):
            raise ValueError("Invalid final representative receipt")
        batches, processed, accepted = 14375, 1380000, result["total_verified"]
        counts["scale_representatives_complete"] = 1
    elif progress.is_file():
        result = read(progress)
        batches, processed, accepted = result["batches"], result["processed"], result["verified_including_old"]
        if result["total_batches"] != 14375:
            raise ValueError("Representative batch target changed")
    else:
        return counts
    statuses = result["novel_status"]
    if not (1 <= batches <= 14375 and processed == batches * 96 == sum(statuses.values())
            and all(type(n) is int and n >= 0 for n in statuses.values())
            and accepted == 208794 + statuses.get("verified", 0)):
        raise ValueError("Inconsistent representative counts")
    counts.update(scale_verified_batches=batches, scale_novel_checked=processed,
                  scale_novel_verified=accepted-208794)
    return counts


def collect_supplement(work):
    """Keep the base pool immutable. Sampling, verification, and searches are distinct units."""
    import v04_scale_extend_align as extra
    from v04_scale_extend import SHORT,PREVIOUS
    d=work/"supplement-001"
    counts=dict(scale_supplement_read=0,scale_supplement_sampled=0,scale_supplement_checked=0,
                scale_supplement_verified=0,scale_supplement_verification_complete=0,
                scale_supplement_exact_checked=0,scale_supplement_shards=0,scale_supplement_audited=0)
    active,errors={},[]
    if not (d/"plan.json").is_file():
        if any(d.glob("*/summary.json")):
            raise ValueError("No supplementary sample plan")
        return counts,active,errors
    if not (d.resolve()==(extra.ROOT/extra.D).resolve() and extra.sha(d/"plan.json")==extra.verify.PLAN
            and extra.sha(work/"verification.json")==PREVIOUS and extra.sha(work/"selection-progress.json")==SHORT
            and extra.sha(extra.__file__)=="421d8c84a10d0c9d8f2789ddece42058c7ed1eaeba7536322415658b3b1dcf3b"):
        raise ValueError("Invalid supplemental inputs")
    scan=d/"scan-progress.json"
    summary=d/"sample/summary.json"
    progress=d/"representatives-progress.json"
    final=d/"verification.json"
    if not summary.is_file():
        if progress.exists() or final.exists() or (d/"prealign/inputs").exists():
            raise ValueError("Supplementary output precedes sampling")
        n=read(scan)["read"] if scan.exists() else 0
        if type(n)!=int or n<0 or n>125724408 or n%1000000:
            raise ValueError("Impossible supplemental scan")
        counts["scale_supplement_read"]=n
        return counts,active,errors
    r=read(summary)
    if not (r["plan"]==extra.verify.PLAN and r["source"]==read(d/"plan.json")["source"]
            and r["records_read"]==125724408 and r["extra"]==r["reserve"]==480000
            and r["skipped"]==read(d/"plan.json")["prior_counts"]
            and set(r["outputs"])=={"extra.tsv","extra.fasta","reserve.tsv","reserve.fasta"}
            and all(extra.sha(summary.parent/k)==v for k,v in r["outputs"].items())):
        raise ValueError("Supplemental sample receipt mismatch")
    counts.update(scale_supplement_read=r["records_read"],scale_supplement_sampled=r["extra"])
    done=final.is_file()
    if done or progress.is_file():
        v=read(final if done else progress)
        statuses=v["novel_status"]
        if not (v["sample"]==extra.sha(summary) and v["plan"]==extra.verify.PLAN and v["prior"]==PREVIOUS
                and v["code"]==extra.VERIFIER and v["release"]=="2026_04" and v["base_script"]==extra.verify.ORIGINAL
                and 1<=v["batches"]<=v["total_batches"]==5000 and v["batches"]*96==v["processed"]==sum(statuses.values())
                and all(type(n)==int and n>=0 for n in statuses.values()) and sum(v["strata"].values())==statuses.get("verified",0)):
            raise ValueError("Inconsistent supplemental representative counts")
        if done and not (v["batches"]==len(v["new_batch_sha256"])==5000
                         and extra.sha(d/"representatives.tsv")==v["representatives_sha256"]):
            raise ValueError("Invalid final supplemental verification")
        counts.update(scale_supplement_checked=v["processed"],scale_supplement_verified=statuses.get("verified",0),
                      scale_supplement_verification_complete=int(done))
    if (d/"prealign/inputs/inventory.json").is_file():
        x,pin=extra.inventory()
        counts["scale_supplement_exact_checked"]=x["checked"]
        receipts={}
        for job in extra.jobs():
            tag=job[0]
            folder=extra.SHARDS/tag
            state=extra.SHARDS/(tag+".state.json")
            if (folder/"done.json").is_file():
                rec=extra.receipt(job,pin,x["new"])
                receipts[tag]=dict(receipt=extra.sha(folder/"done.json"),edges=rec["edges_sha256"],
                                   pairs=rec["report"]["qualifying_nonself_rows"])
            elif state.is_file():
                row=read(state)
                if row["inventory"]!=pin or row["job"]!=list(job):
                    raise ValueError("Supplemental shard source changed")
                if row["status"]=="running":
                    active["supplement/"+tag]={k:row[k] for k in ("host","pid","started")}
                elif row["status"]=="failed":
                    errors.append(["supplement/"+tag,"failed"])
                else:
                    raise ValueError("Missing completed supplemental shard")
        counts["scale_supplement_shards"]=len(receipts)
        proof=d/"prealign/preaudit.json"
        if proof.is_file():
            if not (len(receipts)==len(list(extra.jobs())) and read(proof)==dict(inventory=pin,
                    script=extra.sha(extra.__file__),receipts=receipts,no_model_scoring=True)):
                raise ValueError("Supplemental alignment audit mismatch")
            counts["scale_supplement_audited"]=1
    return counts,active,errors


def collect_prealign(work):
    """Count only complete, inventory-bound shards. Running locks are diagnostic state."""
    import v04_scale_prealign as align
    area = work/"prealign"
    inventory = area/"inputs/inventory.json"
    if area.resolve() != (align.ROOT/align.AREA).resolve() or align.sha(inventory) != align.PIN:
        raise ValueError("Changed alignment inventory")
    inv = read(inventory)
    counts = dict(scale_exact_checked=inv["checked"],scale_exact_excluded=sum(inv["excluded"].values()),
                  scale_prealign_shards=0,scale_prealign_forward_queries=0,
                  scale_prealign_reverse_queries=0,scale_prealign_self_queries=0)
    if counts["scale_exact_checked"]-counts["scale_exact_excluded"] != inv["pool"]:
        raise ValueError("Prealignment inventory counts disagree")
    active, failures = {}, []
    direction_key = {"to-protected":"forward","from-protected":"reverse","pool-self":"self"}
    for job in align.jobs():
        tag, direction, _, _ = job
        path = area/"shards"/(tag+".state.json")
        if (area/"shards"/tag/"done.json").is_file():
            receipt = align.verify_receipt(job,checksum=False)
            counts["scale_prealign_shards"] += 1
            counts["scale_prealign_"+direction_key[direction]+"_queries"] += receipt["report"]["query_count"]
        elif path.is_file():
            state = read(path)
            if state["inventory"] != align.PIN:
                raise ValueError("Shard from a different inventory")
            if state["status"] == "running":
                active[tag] = {k:state[k] for k in ("host","pid","started")}
            elif state["status"] == "failed":
                failures.append([tag,state["host"],"failed alignment"])
            else:
                if not (area/"shards"/tag/"done.json").is_file():
                    raise ValueError("Completion without a shard receipt")
                receipt = align.verify_receipt(job,checksum=False)
                counts["scale_prealign_shards"] += 1
                counts["scale_prealign_"+direction_key[direction]+"_queries"] += receipt["report"]["query_count"]
    if not active and counts["scale_prealign_shards"] < len(list(align.jobs())):
        failures.append(["prealign","unfinished queue without an active worker"])
    return counts, active, failures


def collect_recheck(work):
    """Only count published, fingerprinted outputs. A proposal is not a final split."""
    import v04_scale_recheck as audit
    if work.resolve() != (audit.ROOT/audit.WORK).resolve():
        raise ValueError("Unexpected scale work directory")
    counts = dict(scale_preaudit_verified=0, scale_provisional_rows=0, scale_panel_checked=0,
                  scale_rechecked_shards=0)
    active, problems = {}, []
    preaudit = work/"prealign/preaudit.json"
    if preaudit.is_file():
        if audit.sha(preaudit) != audit.PROOF:
            raise ValueError("Unrecognized preaudit receipt")
        counts["scale_preaudit_verified"] = 1
    proposal = audit.PANEL/"proposal.json"
    source = audit.AREA/"source-check.json"
    if not proposal.is_file():
        if source.exists() or any(audit.SHARDS.glob("*/done.json")):
            raise ValueError("Recheck receipts without the proposal")
        return counts, active, problems
    pin = audit.sha(proposal)
    info = read(proposal)
    if not (counts["scale_preaudit_verified"] and info["inventory"] == audit.align.PIN
            and info["script"] == audit.SELECTOR and info["preaudit"] == audit.PROOF
            and info["verification"] == audit.sha(work/"verification.json")
            and info["status"] == "provisional_pending_final_search" and info["no_model_scoring"]
            and info["total"] == 793200 and info["original"] == 99150 and info["added"] == 694050
            and abs(info["residues"]-200025424)*200 <= 200025424
            and set(info["outputs"]) == {"manifest.tsv","train.fasta"}
            and all(audit.sha(audit.PANEL/k)==v for k,v in info["outputs"].items())):
        raise ValueError("Corrupt provisional cohort")
    counts["scale_provisional_rows"] = info["total"]
    if not source.exists():
        if time.time()-proposal.stat().st_mtime > 900:
            problems.append(["recheck","proposal has no source receipt after 15 minutes"])
        return counts, active, problems
    proof = read(source)
    if not (proof["proposal"] == pin and proof["counts"]["exact_overlaps"] == 0
            and proof["counts"]["sequences"] == info["total"] and proof["counts"]["strata"] == 12
            and proof["counts"]["residues"] == info["residues"] and proof["no_model_scoring"]):
        raise ValueError("Corrupt post-selection source receipt")
    counts["scale_panel_checked"] = 1
    for job in audit.jobs():
        tag = job[0]
        path = audit.SHARDS/(tag+".state.json")
        done = audit.SHARDS/tag/"done.json"
        state = read(path) if path.is_file() else None
        if done.is_file():
            audit.receipt(job,pin,checksum=False)
            counts["scale_rechecked_shards"] += 1
        elif state is not None:
            if state["proposal"] != pin:
                raise ValueError("Proposal changed during recheck")
            if state["status"] == "running":
                active[tag] = {k:state[k] for k in ("host","pid","started")}
            else:
                problems.append([tag,state["host"],"recheck missing completion"])
    if (not active and counts["scale_rechecked_shards"] < len(list(audit.jobs()))
            and time.time()-source.stat().st_mtime > 120):
        problems.append(["recheck","unclaimed unfinished tasks"])
    return counts, active, problems


def collect_rounds(work, initial_shards, supplemental=False):
    """Count each immutable round separately and only accept a cross-checked freeze."""
    if supplemental:
        import v04_scale_extend_rounds as rounds
        import v04_scale_extend_accept as independent
        if initial_shards or work.resolve()!=(rounds.ROOT/rounds.D).resolve():
            raise ValueError("Inconsistent supplemental panel source")
        rounds.verify_versions()
        if (rounds.sha(rounds.__file__)!=independent.BUILDER or
                rounds.sha(independent.__file__)!="92f600f16d7aae17647af362a052f7832b89e99edae6971a796245a91d62b0e3"):
            raise ValueError("Changed supplemental audit implementation")
    else:
        import v04_scale_rounds as rounds
        import v04_scale_accept as independent
    check = rounds.check
    counts = dict(scale_rounds_reviewed=0, scale_followup_shards=0, scale_frozen_rows=0,
                  scale_independently_accepted=0)
    active, problems, decisions = {}, [], []
    if supplemental:
        counts.update(scale_provisional_rows=0,scale_panel_checked=0,scale_rechecked_shards=0)
        selection=work/"selection-progress.json"
        if selection.is_file() and read(selection)["phase"]=="insufficient":
            problems.append(["supplement","insufficient whole components"])
    number = 0
    prior = (check.PANEL, check.AREA, check.SHARDS)
    try:
        while True:
            panel, area = rounds.bind(number)
            if not (panel/"proposal.json").is_file():
                if (area/"decision.json").is_file() or (area/"source-check.json").is_file():
                    raise ValueError("Review exists without its panel")
                break
            pin = rounds.sha(panel/"proposal.json")
            done = initial_shards if number == 0 else 0
            if number or supplemental:
                rounds.inspect_proposal(number)
                if supplemental and not number:
                    counts["scale_provisional_rows"]=793200
                source = area/"source-check.json"
                if not source.is_file():
                    if time.time()-(panel/"proposal.json").stat().st_mtime > 900:
                        problems.append([number,"follow-up input receipt overdue"])
                    break
                proof = read(source)
                if (proof["proposal"] != pin or proof["script"] != rounds.ENGINE
                        or (supplemental and proof["coordinator"] != independent.BUILDER)
                        or proof["counts"]["sequences"] != 793200 or proof["counts"]["exact_overlaps"]):
                    raise ValueError("Changed follow-up input receipt")
                if supplemental and not number:
                    counts["scale_panel_checked"]=1
                for job in check.jobs():
                    name = job[0]
                    tag = f"{number:03d}/"+name
                    path = check.SHARDS/(name+".state.json")
                    if (check.SHARDS/name/"done.json").is_file():
                        check.receipt(job,pin,supplemental)
                        done += 1
                    elif path.is_file():
                        rec = read(path)
                        if rec["proposal"] != pin:
                            raise ValueError("Wrong round owner")
                        if rec["status"] == "running":
                            active[tag] = {k:rec[k] for k in ("host","pid","started")}
                        else:
                            problems.append([tag,rec["host"],"missing follow-up receipt"])
                counts["scale_followup_shards" if number else "scale_rechecked_shards"] += done
                if not active and done < 36 and time.time()-source.stat().st_mtime > 120:
                    problems.append([number,"unclaimed replacement audit"])
            decision = area/"decision.json"
            if not decision.is_file():
                break
            result = read(decision)
            if (done != 36 or result["round"] != number or result["proposal"] != pin
                    or result["script"] != independent.BUILDER or not result["no_model_scoring"]
                    or set(result["audited_shards"]) != {j[0] for j in check.jobs()}
                    or result["action"] != ("reselect" if result["rejected"] else "clean")
                    or not set(result["direct"]) <= set(result["rejected"])):
                raise ValueError("Incomplete or unrelated component decision")
            decisions.append(rounds.sha(decision))
            counts["scale_rounds_reviewed"] += 1
            if result["action"] == "clean":
                break
            number += 1
        lock = rounds.FROZEN/"freeze.json"
        if lock.is_file():
            data = read(lock)
            report = rounds.FROZEN/"audit.json"
            if (not decisions or result["action"] != "clean" or data["counts"]["sequences"] != 793200
                    or data["builder_sha256"] != independent.BUILDER or rounds.sha(report)!=data["audit_sha256"]
                    or read(report)["decisions"]!=decisions or read(report)["verified_new_cross_hits"] != 0):
                raise ValueError("Freeze lacks a clean chain of decisions")
            counts["scale_frozen_rows"] = 793200
        if independent.RECEIPT.is_file():
            answer = read(independent.RECEIPT)
            if (not lock.is_file() or answer["freeze_sha256"] != rounds.sha(lock) or answer["status"] != "accepted"
                    or answer["verifier"] != rounds.sha(independent.__file__) or answer["counts"]!=data["counts"]
                    or answer["new_cross_hits"] or answer["exact_overlaps"] or not answer["no_model_scoring"]):
                raise ValueError("Independent acceptance receipt mismatch")
            counts["scale_independently_accepted"] = 1
        err = work/"resolve-error.json"
        if err.is_file() and not lock.is_file():
            state = work/"round-progress.json"
            if not state.exists() or read(err)["time"] >= read(state)["updated"]:
                problems.append(["rounds","resolution failure"])
    finally:
        check.PANEL, check.AREA, check.SHARDS = prior
    return counts, active, problems


def teacher_leases(rows,now,parts,limit):
    """Charge each recorded device lease once, including failed attempts. Never charge idle waiters."""
    seconds=[]
    active={}
    errors=[]
    seen=set()
    owners=set()
    for row in rows:
        part,attempt=row["part"],row["attempt"]
        key=(part,attempt)
        if not (0<=part<parts and attempt>=1 and key not in seen and 0<row["allowed_seconds"]<=limit
                and row["status"] in ("running","passed","failed")):
            raise ValueError("Duplicate or malformed teacher lease")
        seen.add(key)
        running=row["status"]=="running"
        if running==("end" in row):
            raise ValueError("Bad terminal teacher state")
        delta=(now if running else row["end"])-row["start"]
        if (not math.isfinite(delta) or delta < -5 or
                (not running and (delta<0 or abs(row["gpu_hours"]-delta/3600)>1e-8))):
            raise ValueError("Inconsistent teacher duration")
        seconds.append(max(0.,delta))
        if delta>row["allowed_seconds"]+5:
            errors.append(["teacher",part,"overdue lease"])
        if running:
            if row["uuid"] in owners or str(part) in active:
                raise ValueError("Concurrent teacher owners")
            owners.add(row["uuid"])
            active[str(part)]={k:row[k] for k in ("host","uuid","pid","start","attempt")}
    return math.fsum(seconds)/3600,active,errors


def collect_inputs(scale,accepted,now):
    import v04_scale_teacher as teacher
    pack=teacher.pack
    if (scale.resolve()!=(teacher.ROOT/teacher.SCALE).resolve()
            or teacher.sha(teacher.__file__)!="23b79344589397d32911d057611fb95df0ce34572ff45281940cabc0da58054a"):
        raise ValueError("Unexpected teacher program or work directory")
    teacher.fixed()
    counts=dict(scale_token_rows=0,scale_verified_prior_positions=0,scale_packed=0,
                scale_teacher_parts=0,scale_teacher_new_rows=0,scale_teacher_positions=0,
                scale_teacher_complete=0)
    headers=sorted(teacher.DIR.glob("shard-*/header.json"))
    attempts=sorted(teacher.DIR.glob("*.attempt.json"))
    if not accepted:
        if (pack.STATUS.exists() or pack.PACK.exists() or attempts or headers or teacher.MARK.exists()):
            raise ValueError("Stage 3 input work without independent acceptance")
        return counts,{},[],0.
    if not (pack.PACK/"inputs.json").exists():
        if attempts or headers or teacher.MARK.exists():
            raise ValueError("Teacher job before accepted token index")
        if pack.STATUS.is_file():
            v=read(pack.STATUS)
            if not (v["script"]==teacher.PACKPIN and v["source"]["acceptance"]==teacher.sha(pack.ADMISSION)
                    and 0<=v["processed"]<=793200 and 0<=v["matched_positions"]<=25003178):
                raise ValueError("Invalid token progress")
            counts.update(scale_token_rows=v["processed"],scale_verified_prior_positions=v["matched_positions"])
        return counts,{},[],0.
    source=teacher.inputs()
    counts.update(scale_token_rows=793200,scale_verified_prior_positions=25003178,scale_packed=1)
    receipts={}
    for path in attempts:
        r=read(path)
        part,attempt=r["part"],r["attempt"]
        if (r["source"]!=source or r["script"]!=source["script"] or
                path.name!=f"{teacher.tag(part)}.{attempt:03d}.attempt.json"):
            raise ValueError("Teacher lease has the wrong source")
        receipts[part,attempt]=r
    hours,active,errors=teacher_leases(list(receipts.values()),now,teacher.PARTS,teacher.LIMIT)
    finished={}
    def verify_header(path):
        part=read(path)["part"]
        return path,part,teacher.check_part(part,source)
    with ThreadPoolExecutor(max_workers=4) as pool:
        verified=list(pool.map(verify_header,headers))
    for path,part,h in verified:
        if part in finished or path.parent.name!=teacher.tag(part):
            raise ValueError("Duplicate teacher shard")
        r=receipts.get((part,h["attempt"]))
        if r is None:
            # The directory may have been published after enumerating the prior attempts.
            if path.stat().st_mtime>=now-5:
                continue
            raise ValueError("Teacher shard without device evidence")
        if r["status"]=="running":
            continue
        if r["status"]!="passed" or h["uuid"]!=r["uuid"] or h["host"]!=r["host"]:
            raise ValueError("Bad teacher device evidence")
        finished[part]=teacher.sha(path)
        counts["scale_teacher_parts"]+=1
        counts["scale_teacher_new_rows"]+=h["computed"]
        counts["scale_teacher_positions"]+=h["residues"]
    for part in {i for i,_ in receipts}:
        entries=sorted((k,r) for (i,k),r in receipts.items() if i==part)
        if [k for k,_ in entries]!=list(range(1,len(entries)+1)):
            raise ValueError("Teacher attempt history changed")
        last=entries[-1][1]
        if last["status"]=="failed":
            errors.append(["teacher",part,"failed attempt"])
        if last["status"]=="passed" and part not in finished and now-last["end"]>60:
            errors.append(["teacher",part,"missing output"])
    if teacher.MARK.is_file():
        v=read(teacher.MARK)
        if not (v["source"]==source and not active and len(finished)==teacher.PARTS
                and v["header_sha256"]==[finished[i] for i in range(teacher.PARTS)]
                and v["computed"]==counts["scale_teacher_new_rows"]==teacher.ADDED
                and v["new_positions"]==counts["scale_teacher_positions"]==source["new_positions"]
                and v["prior_positions"]==25003178 and v["prior"]==99150 and abs(v["gpu_hours"]-hours)<1e-7):
            raise ValueError("Final teacher cache lacks complete matching evidence")
        counts["scale_teacher_complete"]=1
    if hours>teacher.PARTS*teacher.LIMIT/3600+1e-7:
        errors.append(["teacher","teacher time reserve exceeded"])
    return counts,active,errors,hours


def collect(root):
    # Only aggregate receipts, never the held-out sequences or any blind scores.
    pre = root / "preflight"
    g = read(pre / "geometry/summary.json")
    serial = read(pre / "geometry/serial-reference/summary.json")
    ref = read(pre / "fixed-reference.json")
    cost = read(root / "fixed-inference-cost/cost.json")
    repro = read(root / "fixed-validation/local-reproduction.json")
    holdout = read(root / "blind/acceptance.json")
    counters = {
        "geometry_passed": g["passed"],
        "serial_verified": serial["equal_updated_state_hashes"],
        "reference_verified": int(ref["status"] == "passed"),
        "cost_pairs": sum(len(block) == 2 for block in cost["blocks"].values()),
        "statistics_verified": repro["check_count"] if repro["passed"] else 0,
        "holdout_clusters_accepted": (holdout["counts"]["clusters"]
            if holdout["exact_overlaps"] == holdout["final_cross_hits"] == 0 else 0),
    }
    hours = [g["gpu_hours_including_attempts"], serial["gpu_hours"], ref["gpu_hours"], cost["gpu_hours"]]
    failures = []
    for name in ("full", "frozen"):
        d = read(pre / (name + "-synthetic-timing.json"))
        counters[name + "_resume_checks"] = sum(row["checkpoint_restart_exact"] for row in d["rows"])
        hours.append(d["gpu_wall_hours"])
    for name in ("fixed-validation", "historical-v03-depth"):
        d = read(root / name / "results.json")
        counters[name + "_verified"] = len(d["scores"])
        counters[name + "_new"] = sum(
            r["execution"]["kind"] == "new_forward_only" for r in d["scores"].values())
        hours.append(d["gpu_hours"])
        if d["failures"]:
            failures.append([name, len(d["failures"])])
    screen = root/"screen"
    details = {}
    if (screen/"budget.json").is_file():
        raw = (screen/"budget.json").read_bytes()
        if hashlib.sha256(raw).hexdigest()!="fc12e7e0c7bd09aa7ed91e7748043d6b82f415c0732d2cd23b9e7e3ff6adc7a5":
            raise ValueError("Screen budget changed")
        budget = json.loads(raw)
        if hashlib.sha256((screen/"inputs.json").read_bytes()).hexdigest()!=budget["inputs_sha256"]:
            raise ValueError("Screen inputs receipt changed")
        stage1 = math.fsum(read(p)["gpu_hours"] for p in (screen/"timing").glob("*.attempt.json"))
        if abs(math.fsum(hours)+stage1-budget["stage1_hours"])>1e-9:
            raise ValueError("Screen timing receipt missing")
        counters.update(inputs_verified=1,real_timing_passed=len(budget["jobs"]))
        more, rows, errors, stage2 = collect_screen(screen,budget,time.time())
        details.update(screen=rows,stage2_gpu_hours=stage2)
        failures.extend(errors)
        counters.update(more)
        hours.extend([stage1,stage2])
    scale = root/"scale"
    if (scale/"budget.json").is_file():
        raw = (scale/"budget.json").read_bytes()
        audit = (screen/"final-audit.json").read_bytes()
        if (hashlib.sha256(raw).hexdigest() != "d7a19cd8973e0a27d093c0ed99791e1d0834dca642cd55400fe120d4b652ee65"
                or hashlib.sha256(audit).hexdigest() != "cd22c4f5d78235f7852956b3da55453ee77537ae802b617445d6579684a44a92"):
            raise ValueError("Stage 2 selection or scale budget changed")
        plan, selection = json.loads(raw), json.loads(audit)
        if not (selection["new_validations"] == counters["formal_validations"] == 140
                and selection["reused_validations"] == 20 and counters["formal_selected"] == 14
                and all(selection["stages_ab"][k] == plan["routes"][k]["name"] for k in ("A", "B"))):
            raise ValueError("Missing stage 2 results")
        counters.update(collect_scale(scale/"work", plan))
        if (scale/"work/prealign/inputs/inventory.json").is_file():
            totals, active, errors = collect_prealign(scale/"work")
            counters.update(totals)
            details["active_prealign"] = active
            failures.extend(errors)
            totals, active, errors = collect_supplement(scale/"work")
            counters.update(totals)
            details["active_prealign"].update(active)
            failures.extend(errors)
            totals, active, errors = collect_recheck(scale/"work")
            counters.update(totals)
            details["active_recheck"] = active
            failures.extend(errors)
            supplement=scale/"work/supplement-001"
            using_extension=(supplement/"plan.json").is_file()
            if using_extension and counters["scale_provisional_rows"]:
                raise ValueError("Both original-only and expanded proposals are active")
            totals, active, errors = collect_rounds(supplement if using_extension else scale/"work",
                                                    counters["scale_rechecked_shards"],using_extension)
            counters.update(totals)
            details["active_recheck"].update(active)
            failures.extend(errors)
            if (scale/"comparison.json").is_file():
                more, active, errors, teacher_hours = collect_inputs(
                    scale,counters["scale_independently_accepted"],time.time())
                counters.update(more)
                details.update(active_teacher=active,teacher_gpu_hours=teacher_hours)
                failures.extend(errors)
                hours.append(teacher_hours)
                if (scale/"runs").is_dir():
                    if not counters["scale_teacher_complete"]:
                        raise ValueError("Stage 3 training without a verified teacher")
                    import v04_scale_training_audit as actual
                    more,rows,errors,cost,winners=actual.collect(time.time())
                    counters.update(more)
                    details.update(scale_runs=rows,scale_student_gpu_hours=cost,
                                   scale_data_gpu_hours=teacher_hours+cost,scale_winners=winners)
                    failures.extend(errors)
                    hours.append(cost)
                    review_dir=scale/"review"
                    if any((review_dir/k).exists() for k in ("panel.json","lease-history.json","runs")):
                        if not winners or errors or any(r["active"] for r in rows.values()):
                            raise ValueError("Review started before a completed comparison")
                        import v04_review_audit as review_audit
                        more,review_rows,issues,review_cost=review_audit.collect(time.time())
                        if not more or winners!=read(review_dir/"panel.json")["winners"]:
                            raise ValueError("Missing or mismatched review decision")
                        counters.update(more)
                        details.update(review_runs=review_rows,review_gpu_hours=review_cost)
                        failures.extend(issues)
                        hours.append(review_cost)
    stage4 = root / "stage4"
    if (stage4 / "registration.json").is_file():
        from v04_fixed_panel import PIN, digest
        registration = stage4 / "registration.json"
        if digest(registration) != PIN or counters.get("review_same_weight") != 6:
            raise ValueError("Invalid blind registration or incomplete review")
        models = set(read(registration)["models"])
        finished, active, attempts = set(), {}, {}
        seconds = 0.
        for path in sorted((stage4 / "attempts").glob("*.json")):
            row = read(path)
            role = row["role"]
            if row["registration"] != PIN or role not in models | {"cost"}:
                raise ValueError("Unexpected blind-evaluation role")
            attempts.setdefault(role, []).append(row)
            end = row.get("end", time.time())
            if end < row["start"]:
                raise ValueError("Invalid phase 4 device time")
            seconds += end - row["start"]
            if row["status"] == "running":
                if role in active or role in finished:
                    raise ValueError("Duplicate held-out task")
                active[role] = {k:row[k] for k in ("host","device","pid","start","reserved")}
                if end - row["start"] > row["reserved"]:
                    failures.append([role, "phase 4 device reservation expired"])
            elif row["status"] == "passed":
                result = stage4 / "results" / (role + ".json")
                if role in finished or role in active or digest(result) != row["output_sha256"]:
                    raise ValueError("Duplicate or changed held-out result")
                finished.add(role)
            elif row["status"] != "failed":
                raise ValueError("Unknown stage 4 status")
        for role, history in attempts.items():
            if role not in finished and role not in active and any(r["status"] == "failed" for r in history):
                failures.append([role, "phase 4 incomplete attempt"])
        if seconds > 24 * 3600:
            failures.append(["stage4","GPU budget exceeded"])
        counters.update(stage4_registered=1, stage4_scores=len(finished & models), stage4_cost=int("cost" in finished))
        if (stage4 / "cross-machine-audit.json").is_file():
            final_audit = read(stage4 / "cross-machine-audit.json")
            if (finished != models | {"cost"} or final_audit["registration"] != PIN
                    or final_audit["statistics_sha256"] != digest(stage4 / "statistics.json")
                    or final_audit["max_abs_difference"] > 1e-10):
                raise ValueError("Incomplete independent phase 4 verification")
            counters["stage4_independent_values"] = len(final_audit["numeric_differences"])
        hours.append(seconds/3600)
        details.update(stage4_gpu_hours=seconds/3600, stage4_active=active)
    if not all(math.isfinite(v) and v >= 0 for v in hours):
        raise ValueError("Invalid device-hour receipt")
    return {"counts": counters, "gpu_hours": math.fsum(hours), "failure_receipts": failures, **details}


def compare(previous, current):
    if previous is None:
        return {"state": "baseline", "diagnose": True}
    before, after = previous["counts"], current["counts"]
    delta = {k: after.get(k, 0) - before.get(k, 0) for k in sorted(before.keys() | after.keys())}
    change = current["gpu_hours"] - previous["gpu_hours"]
    if change < -1e-9 or any(v < 0 for v in delta.values()):
        state = "regression"
    elif any(delta.values()):
        state = "advanced"
    else:
        state = "unchanged"
    stalled = [name for name,row in current.get("screen",{}).items()
               if "train" in row["active"] and name in previous.get("screen",{})
               and previous["screen"][name]["steps"] == row["steps"]]
    stalled.extend("scale/"+name for name,row in current.get("scale_runs",{}).items()
                   if "train" in row["active"] and name in previous.get("scale_runs",{})
                   and previous["scale_runs"][name]["steps"] == row["steps"])
    stalled.extend("review/"+name for name,row in current.get("review_runs",{}).items()
                   if "train" in row["active"] and name in previous.get("review_runs",{})
                   and previous["review_runs"][name]["steps"] == row["steps"])
    inspect_shards = [tag for tag,job in current.get("active_prealign",{}).items()
                      if previous.get("active_prealign",{}).get(tag) == job]
    inspect_shards.extend("recheck/"+tag for tag,job in current.get("active_recheck",{}).items()
                          if previous.get("active_recheck",{}).get(tag) == job)
    inspect_shards.extend("teacher/"+tag for tag,job in current.get("active_teacher",{}).items()
                          if previous.get("active_teacher",{}).get(tag) == job)
    check_reps = (after.get("scale_sampled",0) > 0 and before.get("scale_sampled",0) > 0
                  and not after.get("scale_representatives_complete",0)
                  and before.get("scale_novel_checked",0) == after.get("scale_novel_checked",0))
    supplement_stall = []
    for metric,ready,finished in (("read","read","sampled"),("checked","sampled","verification_complete"),
                                  ("shards","sampled","audited")):
        prefix = "scale_supplement_"
        if (before.get(prefix+ready,0)>0 and not after.get(prefix+finished,0)
                and before.get(prefix+metric,0)==after.get(prefix+metric,0)):
            supplement_stall.append(metric)
    for metric,ready,finished in (("token_rows","independently_accepted","packed"),
                                  ("teacher_parts","packed","teacher_complete")):
        if (before.get("scale_"+ready,0) and not after.get("scale_"+finished,0)
                and before.get("scale_"+metric,0)==after.get("scale_"+metric,0)):
            supplement_stall.append(metric)
    return {"state": state, "diagnose": state != "advanced" or bool(current["failure_receipts"])
            or bool(stalled) or bool(inspect_shards) or check_reps or bool(supplement_stall),
            "inspect_supplement": supplement_stall,
            "inspect_long_running_shards": inspect_shards, "inspect_representative_lookup": check_reps,
            "unchanged_training_jobs": stalled,
            "delta": {k:v for k,v in delta.items() if v}, "gpu_hours_delta": round(change, 9),
            "previous_at": previous["observed_at"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true", help="Record once at the end of the scheduled check")
    parser.add_argument("--extra", type=json.loads, default={},
                        help="Additional cumulative, verified work counters, as a JSON object")
    parser.add_argument("--extra-hours", type=float, default=0.0, help="Additional cumulative GPU hours")
    args = parser.parse_args()
    if not isinstance(args.extra, dict) or any(type(n) is not int or n < 0 for n in args.extra.values()):
        parser.error("--extra must map names to nonnegative integer counts")
    if args.extra_hours < 0 or not math.isfinite(args.extra_hours):
        parser.error("Invalid additional GPU hours")
    folder = ROOT / "monitor"
    last = folder / "last.json"
    folder.mkdir(exist_ok=True)
    with (folder / "check.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        previous = read(last) if last.exists() else None
        current = collect(ROOT)
        now = datetime.now(BEIJING)
        current["observed_at"] = now.isoformat(timespec="seconds")
        current["counts"].update({"extra/" + k:v for k,v in args.extra.items()})
        current["gpu_hours"] += args.extra_hours
        result = compare(previous, current)
        if args.record and result["state"] != "regression":
            payload = json.dumps(current, ensure_ascii=False, indent=2) + "\n"
            with NamedTemporaryFile("w", dir=folder, delete=False) as tmp:
                tmp.write(payload)
            os.replace(tmp.name, last)
            (folder / now.strftime("%Y%m%d-%H%M%S-%f.json")).write_text(payload)
            result["recorded"] = True
        print(json.dumps({**result, **current}, ensure_ascii=False, indent=2))
        if result["state"] == "regression":
            raise SystemExit(2)


if __name__ == "__main__":
    main()
