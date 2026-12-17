"""Publish a read-only observation of the shared experiment. No GPU is needed."""
import argparse
from collections import Counter
from datetime import datetime, timedelta, timezone
from functools import lru_cache
import fcntl
import hashlib
import json
import os
from pathlib import Path
import socket
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs/improve-v03"
CST = timezone(timedelta(hours=8))
STAGES = {
    "teacher_cache_and_preflight": "等待教师缓存和四项训练验收",
    "distillation_seed42": "在原训练集比较单步、双步蒸馏的 seed 42",
    "distillation_repeat": "复核两种蒸馏深度的 seed 43、44",
    "expanded_data_audit": "等待扩展集完成双向同源审计",
    "expanded_teacher_cache": "为扩展集中新增的序列计算教师预测",
    "expanded_seed42": "在相同训练预算下检验扩展集的 seed 42",
    "expanded_repeat": "复核扩展集的三组 seed 和需要的单步对照",
    "wide_seed42": "检验 LoRA 改为覆盖四层时的 seed 42",
    "wide_repeat": "复核覆盖四层的 LoRA",
    "matched_double_depth_validation": "对同一双步权重补算单步分数",
    "awaiting_blind_freeze": "等待盲测清单封存",
    "selection_frozen": "候选已锁定，执行独立盲测、A800 同卡测速及 GFP 评测",
}
STATES = {"running":"运行中", "completed":"完成", "queued":"排队", "failed":"失败待重试"}


def read(path):
    return json.loads(path.read_text())


def optional(path):
    return read(path) if path.is_file() else {}


def local_time(stamp):
    return datetime.fromtimestamp(stamp, CST).strftime("%Y-%m-%d %H:%M:%S")


def atomic(path, text):
    temp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temp.write_text(text)
    temp.replace(path)


def stamp(path):
    stat = path.stat()
    return (stat.st_ino, stat.st_size, stat.st_mtime_ns)


@lru_cache(maxsize=256)
def step_summary(path, stat):
    last = 0
    seconds = 0.
    with path.open("rb") as f:
        for line in f:
            if not line.endswith(b"\n"):
                break
            row = json.loads(line)
            last = row["global_step"]
            seconds += row["step_seconds"]
    return last, seconds


@lru_cache(maxsize=2048)
def val_summary(path, stat):
    row = read(path)["v03"]
    return {k:row[k] for k in ("epoch", "selected_step", "validation_residue_nll")}


def cache_summary(name):
    path = OUT / "cache" / name
    meta = optional(path / "cache.json")
    if meta:
        return dict(state="complete", shards=len(meta["shards"]), **{k:meta[k] for k in
                    ("sequences","residues","scored_sequences","gpu_hours")})
    parts = sorted(path.glob("shard-*.json"))
    headers = [read(p) for p in parts]
    return dict(state="building" if path.exists() else "pending", shards=len(parts),
                sequences=sum(len(h["records"]) for h in headers), residues=sum(h["residues"] for h in headers),
                scored_sequences=sum(h["computed"] for h in headers),
                gpu_hours=sum(h["seconds"] for h in headers)/3600)


def recent_line(path):
    if not path.is_file() or not path.stat().st_size:
        return None
    with path.open("rb") as f:
        f.seek(max(0, path.stat().st_size-8192))
        lines = f.read().decode(errors="replace").splitlines()
    return lines[-1][:280] if lines else None


def completion():
    final = OUT / "final"
    paths = [final/p for p in ("freeze.json","REPORT.md","models.tsv","results.json")]
    if not all(p.is_file() and p.stat().st_size for p in paths):
        return False
    return hashlib.sha256(paths[0].read_bytes()).hexdigest() == read(paths[-1]).get("pin")


def train_summary(job, attempt, origin=None):
    folder = ROOT / job["run_dir"]
    path = folder / "steps.jsonl"
    step, seconds = step_summary(path,stamp(path)) if path.is_file() else (0,0)
    folder_val = OUT / "validation" / job["family"] / str(job["seed"])
    rows = [val_summary(p,stamp(p)) for p in sorted(folder_val.glob("segment-*.json"))]
    origin=origin or {}
    actual_host=origin["host"] if origin else attempt.get("host")
    actual_gpu=origin.get("gpu_index") if origin else attempt.get("index")
    return dict(family=job["family"],seed=job["seed"],step=step,budget=6200,step_gpu_hours=seconds/3600,
                state=attempt.get("status","queued"),host=actual_host,gpu=actual_gpu,
                latest_attempt_host=attempt.get("host"),latest_attempt_gpu=attempt.get("index"),
                unnecessary_startup_gpu_hours=origin.get("unnecessary_startup_gpu_hours",0.),
                validated=len(rows),latest=max(rows,key=lambda r:r["epoch"],default=None),
                best=min(rows,key=lambda r:(r["validation_residue_nll"],r["epoch"]),default=None),
                steps_source=str(path.relative_to(ROOT)),validation_source=str(folder_val.relative_to(ROOT)))


def collect(now, interval):
    ctl = OUT / "control"
    attempts = {p.stem:read(p) for p in (ctl/"attempts").glob("*.json")}
    tasks = [read(p) for p in sorted((ctl/"tasks").glob("*.json"))]
    origins=optional(OUT/"acceptance/training-hosts.json").get("training",{})
    cards=optional(OUT/"acceptance/training-device-corroboration.json").get("training",{})
    for key,card in cards.items():
        if origins[key]["host"]!=card["host"]:
            raise ValueError(f"Conflicting training-device evidence: {key}")
        origins[key]=dict(origins[key],gpu_index=card["gpu_index"],gpu_uuid=card["gpu_uuid"])
    training = [train_summary(j,attempts.get(j["key"],{}),origins.get(j["key"])) for j in tasks if j["kind"]=="train"]
    states = Counter(a["status"] for a in attempts.values())
    failures = [dict(key=a["key"],error=a.get("error")) for a in attempts.values() if a["status"]=="failed"]
    # The job manager saves one latest state per task. Retain observed earlier attempts separately.
    ledger_path = ctl / "progress-attempt-seconds.json"
    ledger = optional(ledger_path)
    validation_done = sum((ROOT / j["output"]).is_file() for j in tasks if j["kind"]=="val")
    for key, a in attempts.items():
        if not key.startswith("val-"):
            continue
        identity = f"{key}/{a['attempt']}"
        if a["status"]=="running":
            elapsed = max(0., now - datetime.fromisoformat(a["start_utc"]).timestamp())
            ledger[identity] = dict(seconds=elapsed, status="running")
        else:
            ledger[identity] = dict(seconds=a["seconds"],status=a["status"])
    atomic(ledger_path,json.dumps(ledger))
    cache = {name:cache_summary(name) for name in ("original","expanded")}
    split = {n:optional(OUT/"data"/n/"freeze.json") for n in ("blind","expanded")}
    work = OUT/"data/work"
    logs = {p.name:recent_line(p) for p in sorted(work.glob("*.log")) if p.name!="blind.log"}
    stage = optional(ctl/"stage.json")
    decisions = {p.stem:read(p) for p in sorted((ctl/"decisions").glob("*.json"))}
    stats = dict(cache=sum(c["gpu_hours"] for c in cache.values()),
                 optimizer=sum(t["step_gpu_hours"] for t in training),
                 redundant_finished_checkpoint_startup=sum(t["unnecessary_startup_gpu_hours"] for t in training),
                 validation_wall_completed=sum(l["seconds"] for l in ledger.values() if l["status"]=="completed")/3600,
                 validation_wall_other=sum(l["seconds"] for l in ledger.values() if l["status"]!="completed")/3600)
    final = OUT/"final"
    return dict(beijing_time=local_time(now),unix_time=now,reporter=dict(host=socket.gethostname().split(".")[0],
                pid=os.getpid(),interval_seconds=interval),
                stage=stage,decisions=decisions,preflight_passed=optional(OUT/"preflight.json").get("passed"),
                training=training,cache=cache,gpu_hours=stats,data=split,data_work=logs,
                attempts=dict(states=states,queued=len(tasks)-len(attempts),current_failures=failures,
                              retries=sum(max(0,a["attempt"]-1) for a in attempts.values())),
                validation_jobs_completed=validation_done,final=dict(selection=(final/"selection.json").is_file(),
                frozen=(final/"freeze.json").is_file(),scores_written=len(list((final/"scores").glob("*.json"))),
                complete=completion()))


def hourly(status):
    ctl = OUT/"control"
    path = ctl/"progress-history.json"
    history = read(path) if path.exists() else []
    now=status["unix_time"]
    current = dict(timestamp=now,steps=sum(r["step"] for r in status["training"]),
                   train=sum(r["step"]==r["budget"] for r in status["training"]),
                   val=status["validation_jobs_completed"],hours=status["gpu_hours"])
    history = [r for r in history if r["timestamp"]>=now-7200]
    old = min(history,key=lambda r: abs(r["timestamp"]-(now-3600))) if history else current
    if not history or now-history[-1]["timestamp"]>=30:
        history.append(current)
    atomic(path,json.dumps(history))
    return dict(start_beijing=local_time(old["timestamp"]),minutes=(now-old["timestamp"])/60,
                steps=current["steps"]-old["steps"],training_completed=current["train"]-old["train"],
                validations_completed=current["val"]-old["val"],
                gpu_hours_change={k:value-old["hours"].get(k,0.) for k,value in current["hours"].items()})


def score(row):
    if row:
        return f'{row["validation_residue_nll"]:.6f}（第 {row["epoch"]} 点）'
    return "待验证"


def markdown(s):
    h=s["hourly"]; g=s["gpu_hours"]; a=s["attempts"]; stage=s["stage"].get("stage","")
    done=s["final"]["complete"]
    out=["# ProGen-Loop 实验进度","",
         f'北京时间 {s["beijing_time"]}。采集进程 {s["reporter"]["host"]} / PID {s["reporter"]["pid"]}，刷新间隔 {s["reporter"]["interval_seconds"]} 秒。',"",
         "最终报告及冻结指纹已核实。" if done else STAGES.get(stage,stage or "等待阶段记录"),"",
         f'从 {h["start_beijing"]} 起的 {h["minutes"]:.0f} 分钟内，净增 {h["steps"]:,} 个优化步，完成 {h["training_completed"]} 次训练、{h["validations_completed"]} 次验证。',"",
         f'本窗口教师缓存增加 {h["gpu_hours_change"]["cache"]:.4f} GPU 小时，训练增加 {h["gpu_hours_change"]["optimizer"]:.4f} GPU 小时。',"",
         "## 逐 seed 训练与验证","",
         "| 训练配置 | seed | 设备 | 状态 | 实际优化步 | 已评分 | 最近 validation residue NLL | 最佳 validation residue NLL |",
         "|---|---:|---|---|---:|---:|---|---|"]
    for r in s["training"]:
        device=(r["host"]+(f' 卡 {r["gpu"]}' if r["gpu"] is not None else "（原卡号未保留）")) if r["host"] else "待分配"
        out.append(f'| {r["family"]} | {r["seed"]} | {device} | {STATES.get(r["state"],r["state"])} | '
                   f'{r["step"]:,}/{r["budget"]:,} | {r["validated"]}/10 | {score(r["latest"])} | {score(r["best"])} |')
    if not s["training"]:
        out.append("| 待调度 | — | — | — | — | — | — | — |")
    queued=a["queued"]
    out+=["",f'已生成任务中有 {queued} 项排队。最近状态为失败的任务 {len(a["current_failures"])} 项，已启动的重试 {a["retries"]} 次。']
    out += [f'- {x["key"]} · {x["error"]}' for x in a["current_failures"]]
    out+=["","## GPU 用时","",
          "| 工作 | 累计 GPU 小时 | 计时口径 |","|---|---:|---|",
          f'| medium 教师缓存 | {g["cache"]:.4f} | 完成分片所用的单卡时间 |',
          f'| 学生训练 | {g["optimizer"]:.4f} | 当前可恢复轨迹记录的优化步用时 |',
          f'| 已完成权重的重复启动 | {g["redundant_finished_checkpoint_startup"]:.5f} | 最终 checkpoint 加载后退出的实测用时，新增优化步为零 |',
          f'| 验证，已完成 | {g["validation_wall_completed"]:.4f} | 已观测验证进程占用一张卡的起止时间，遗漏的早期尝试未计入 |',
          f'| 验证，运行中或中断 | {g["validation_wall_other"]:.4f} | 活跃尝试估到采集时刻，中断尝试按最后观测 |',
          "","","## 数据、封存及后续阶段",""]
    for name,title in (("blind","独立盲测集"),("expanded","扩展训练集")):
        f=s["data"][name]
        if f:
            n=f["counts"]
            out.append(f'- {title}已封存，含 {n["clusters"]:,} 个同源簇、{n["sequences"]:,} 条序列、{n["residue_tokens"]:,} 个残基。审计 SHA-256 为 `{f["audit_sha256"]}`。')
        else:
            out.append(f'- {title}等待冻结清单和最终审计。')
    for name,c in s["cache"].items():
        if c["shards"]:
            out.append(f'- 教师缓存 `{name}` 已落盘 {c["shards"]}/16 片，覆盖 {c["sequences"]:,} 条序列和 {c["residues"]:,} 个残基。')
    if not s["data"]["expanded"]:
        out += [f'- 数据准备 `{k}` 最近记录为“{v}”。' for k,v in s["data_work"].items() if v]
    if not done:
        d=s["decisions"]
        if "distillation-pilot" not in d:
            out.append("- 完成两个 seed 42 的各十点评分后，任一深度优于同深度普通学生，就补齐两个深度的 seed 43、44。")
        if "expanded-pilot" not in d:
            out.append("- 首阶段选出配置并通过数据审计后，比较扩展集和原集。扩展集在 seed 42 有改善才追加 seed。")
        if "wide-gate" not in d:
            out.append("- 最佳配置三个 seed 的平均验证 NLL 高于 2.29671 时，启动更广的 LoRA 对照。")
        out.append(f'- 最终模型已选定：{"是" if s["final"]["selection"] else "否"}。评测清单已锁定：{"是" if s["final"]["frozen"] else "否"}。已落盘的盲测模型结果 {s["final"]["scores_written"]} 份。')
    out+=["","逐项输入来自 `control/tasks/`、`control/attempts/`、`control/stage.json`、`control/decisions/`、`students/**/steps.jsonl`、`validation/**/segment-*.json`、`cache/*/cache.json` 和 `data/*/freeze.json`。最终完成以 `final/REPORT.md`、`models.tsv` 和指纹一致的 `results.json` 为准。"]
    return "\n".join(out)+"\n"


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--watch",action="store_true")
    parser.add_argument("--interval",type=int,default=60)
    args=parser.parse_args()
    if args.interval<1:
        parser.error("--interval must be positive")
    control=OUT/"control"
    control.mkdir(parents=True,exist_ok=True)
    with (control/"progress-reporter.lock").open("a") as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            print("The shared progress reporter is active.")
            return
        while True:
            try:
                s=collect(time.time(),args.interval)
                s["hourly"]=hourly(s)
                atomic(OUT/"status.json",json.dumps(s,indent=2,ensure_ascii=False)+"\n")
                atomic(OUT/"STATUS.md",markdown(s))
                if s["final"]["complete"] or not args.watch:
                    return
            except Exception:
                if not args.watch:
                    raise
                traceback.print_exc()
            time.sleep(args.interval)


if __name__=="__main__":
    main()
