"""Offline verification and compact Chinese report for fixed synthetic geometry timings."""
from datetime import datetime, timezone, timedelta
import hashlib
import json
import math
from pathlib import Path
import statistics


ROOT = Path(__file__).resolve().parents[1]
PAR = ROOT / "runs/improve-v04/preflight/geometry"
SER = PAR / "serial-reference"
ZONE = timezone(timedelta(hours=8))


def read(path, sha=None):
    data = path.read_bytes()
    if sha:
        assert hashlib.sha256(data).hexdigest() == sha, path
    return json.loads(data)


def stamp(t):
    return datetime.fromtimestamp(t, ZONE).strftime("%Y-%m-%d %H:%M:%S")


def verify(folder, sha):
    configs = [(2, k) for k in (1, 2, 3, 4, 8)] + [(w, k) for w in (4, 6) for k in (2, 4, 8)]
    assert len(sha) == len(configs)
    rows = []
    for w, k in configs:
        key = f"w{w}-k{k}"
        r = read(folder / (key + ".json"), sha[key])
        assert r["job"] == key and r["status"] == "passed" and r["w"] == w and r["k"] == k
        assert r["parameters"] == 152462369 and r["trainable_parameters"] == 1313793
        assert r["gradient_parameters"] == (262144 if k == 1 else 1313793)
        assert r["backbone_before"] == r["backbone_after"] and r["adapter_before"] != r["adapter_after"]
        assert r["k1_exact_all_widths"] and r["shared_blocks"] and r["cache_layout_guard"]
        assert w != 2 or r["v03_exact"]
        layers = list(range(1, 13))
        lo, hi = 5 - w // 2, 5 + w // 2
        assert r["block_trace"] == layers[:lo] + layers[lo:hi] * k + layers[hi:]
        assert r["cache_layers"] == 12 + w * (k - 1) and len(r["cache_max_abs_errors"]) == 4
        assert max(r["cache_max_abs_errors"]) < 1e-4
        assert len(r["step_seconds"]) == 12 and r["timed_tokens"] == 79872
        assert math.isclose(statistics.median(r["step_seconds"]), r["median_step_seconds"])
        assert math.isclose(sum(r["step_seconds"]), r["elapsed_steps"])
        assert math.isclose(r["gpu_hours_per_million"], r["elapsed_steps"] / 79872 * 1e6 / 3600)
        assert r["start"] < r["cuda_start"] < r["timed_start"] < r["timed_end"] < r["cuda_end"] < r["end"]
        rows.append(r)
    return rows


def main():
    summary = read(PAR / "summary.json")
    rows = verify(PAR, summary["record_sha256"])
    assert len({r["uuid"] for r in rows}) == summary["unique_gpu_uuids"]
    for start, end, field in [("start", "end", "peak_locks"), ("cuda_start", "cuda_end", "peak_cuda"),
                              ("timed_start", "timed_end", "peak_timed_steps")]:
        tally, peak = 0, 0
        for _, delta in sorted([(r[start], 1) for r in rows] + [(r[end], -1) for r in rows]):
            tally += delta
            peak = max(tally, peak)
        assert peak == summary[field] and tally == 0
    wall = max(r["end"] for r in rows) - min(r["start"] for r in rows)
    assert math.isclose(wall, summary["successful_wall_seconds"])
    serial = None
    if (SER / "summary.json").is_file():
        serial = read(SER / "summary.json")
        other = verify(SER, serial["serial_sha256"])
        assert len({r["uuid"] for r in other}) == 1
        assert all(a["end"] < b["start"] for a, b in zip(other, other[1:]))
        for key in ("input_sha256", "dummy_sha256", "adapter_before", "backbone_before", "script_sha256"):
            assert len({r[key] for r in rows + other}) == 1
        assert math.isclose((other[-1]["end"] - other[0]["start"]) / wall, serial["measured_speedup"])
    text = [
        "# v04 冻结 small 的 11 组人工输入验收", "",
        f"**11 组全部通过。** 并行批次用时 {wall:.2f} 秒，四台机器共使用 {summary['unique_gpu_uuids']} 张 A800。"
        f"同时持有设备锁的任务峰值为 {summary['peak_locks']} 个，同时处于训练步计时区间的峰值为 "
        f"{summary['peak_timed_steps']} 个。每个进程独立载入依赖和权重，四台机器完成准备工作的时间不同。", ""]
    if serial:
        text += [
            f"**同一批任务的实测加速为 {serial['measured_speedup']:.2f} 倍。** 在 {serial['host']} 一张 A800 上，"
            f"顺序运行全部配置需 {serial['serial_wall_seconds']:.2f} 秒。并行和串行均按首个任务开始载入依赖至最后一个任务"
            f"完成检查计时，每个配置均新开一个进程。{serial['equal_updated_state_hashes']} 组更新后的新增参数指纹跨运行完全一致。"
            "节点、文件缓存和同时运行的其他作业可能影响计时。该比值只适用于这 11 项短测。", ""]
    text += [
        "## 每组的执行路径与成本", "",
        "w 是每次重复使用的层数，k 是这段层总共执行的遍数。k=1 是三种宽度共用的对照。"
        "表中时间包含组装输入、前向、反向、梯度裁剪、优化器更新和同步。峰值显存用 PyTorch 实际分配量计算。", "",
        "| 共享层 | k | block 调用次数 | 设备 | 每步中位秒数 | 每百万合成 token 的 GPU 小时 | 峰值显存 MiB |",
        "| --- | ---: | ---: | --- | ---: | ---: | ---: |"]
    for r in rows:
        region = ("共用单步" if r["k"] == 1 else f"第 {r['core'][0]}–{r['core'][1]} 层")
        text += [f"| [{region}]({r['job']}.json) | {r['k']} | {r['cache_layers']} | {r['host']} GPU {r['index']} "
                 f"| {r['median_step_seconds']:.3f} | {r['gpu_hours_per_million']:.5f} | {r['peak_allocated_mib']:,.1f} |"]
    text += ["", "## 一致性与统计口径", "",
             "每项预热一次，再计时 12 次更新，共 79,872 个合成目标 token。输入长度为 64、128、256、384，"
             "microbatch 为 4，梯度累积 8 次。使用 BF16 计算和 FP32 参数，教师位置填固定随机分数。"
             "没有读取天然训练序列或保存学生权重。本表不能说明天然序列预测质量。", "",
             "每个模型共 152,462,369 个参数。允许更新 1,313,793 个，单步实际收到梯度的有 262,144 个，"
             "多步有 1,313,793 个。所有任务的原骨干完整指纹在更新前后相同，新增参数指纹均发生变化。", "",
             "在更新后的同一份权重上，三种宽度的单步输出逐值一致。两层核心的五种深度与原实现逐值一致。"
             "逐层记录核对了共享模块身份、执行顺序及每次执行对应的 KV cache。改变宽度或次数会拒绝旧缓存。"
             f"每项核对 4 次续接，缓存预测与完整前缀重算的最大绝对差为 {summary['max_cache_abs_error']:.3g}。", "",
             f"并行批次于北京时间 {stamp(summary['start'])} 开始，{stamp(summary['end'])} 结束。"
             f"设备锁区间合计 {summary['successful_occupation_seconds']:.2f} 秒，"
             f"消耗 {summary['gpu_hours_including_attempts']:.5f} GPU 小时。"
             f"区间合计除以总用时得到 {summary['estimated_serial_over_wall']:.2f}，只表明平均占用的卡数。"]
    if serial:
        text += ["", f"另计串行对照实际占卡 {serial['serial_reservation_seconds']:.2f} 秒，"
                 f"合计 {serial['gpu_hours']:.5f} GPU 小时。并行及串行总消耗 "
                 f"{summary['gpu_hours_including_attempts'] + serial['gpu_hours']:.5f} GPU 小时。",
                 "", "[串行核对](serial-reference/summary.json) · [串行占用记录](serial-reference/run.json)"]
    text += ["", "[并行汇总](summary.json) · [独立测试脚本](../../../../scripts/benchmark-v04-geometry.py) · "
             "[离线复核脚本](../../../../scripts/report-v04-geometry.py)", ""]
    (PAR / "REPORT.md").write_text("\n".join(text))
    print("Verified", len(rows), "parallel and", len(other) if serial else 0, "serial measurements")


if __name__ == "__main__":
    main()
