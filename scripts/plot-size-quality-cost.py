"""Join twenty pre-registered quality and cost measurements and plot confirmation NLL vs cached decode latency."""
import argparse
import csv
import hashlib
import io
import json
import os
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parents[1]
OUT = Path("runs/eval-size-v02")
METRICS = ("prefill_tokens_per_s", "decode_ms_per_token_p50", "decode_ms_per_token_p95", "peak_allocated_mib")
SMALL, MEDIUM = "progen2-small", "progen2-medium"
SCHEMES = {"fixed1": ("固定单步训练", "#067B82"), "fixed2": ("固定双步训练", "#BC562D"), "curriculum": ("课程训练", "#7155A4")}


def load(path):
    return json.loads(path.read_bytes())


def model_rows():
    abba = load(OUT / "cost-abba.json")
    earlier = load(Path("runs/formal-matrix-v01/decode-cost.json"))
    old_protocol = earlier["protocol"]
    if (any(old_protocol[k] != v for k, v in abba["protocol"].items())
            or any(old_protocol[k] != abba[k] for k in ("driver", "torch", "cuda"))
            or abba["tokenizer_sha256"] != old_protocol["inputs_sha256"]["vendor/progen/progen2/tokenizer.json"]
            or [b["model"] for b in abba["blocks"]] != [SMALL, MEDIUM, MEDIUM, SMALL]):
        raise ValueError("Hardware, timing protocol, software or block order differs")
    registry = load(OUT / "protocol.json")["models"]
    stats = {}
    for split in ("historical", "confirmation"):
        with (OUT / f"statistics/{split}/models.tsv").open() as stream:
            stats[split] = {row["model"]: row for row in csv.DictReader(stream, delimiter="\t")}
    rows = []
    for model in registry:
        schedule, seed, depth = model["schedule"], model["seed"], model["k_eval"]
        name = f"{schedule}-{seed}-e10-k{depth}" if schedule else model["model"]
        if schedule:
            record = earlier["results"][name.replace("-e10-", "-epoch10-")]
            if record["checkpoint_sha256"] != model["checkpoint_sha256"]:
                raise ValueError(name)
            blocks = [record["metrics"]]
        else:
            records = [b for b in abba["blocks"] if b["model"] == name]
            if len(records) != 2 or any(b["weight_sha256"] != model["checkpoint_sha256"] for b in records):
                raise ValueError(name)
            blocks = [b["metrics"] for b in records]
        row = dict(model=name, schedule=schedule or "official", seed=seed, k_eval=depth)
        confirmed = stats["confirmation"][name]
        raw = load(Path(confirmed["raw_file"]))
        row["parameters"] = raw["parameter_count"]
        row["cost_blocks"] = len(blocks)
        for key in METRICS:
            row[key] = median(b[key] for b in blocks)
        for split, by_model in stats.items():
            measured = by_model[name]
            raw_path = Path(measured["raw_file"])
            if (measured["checkpoint_sha256"] != model["checkpoint_sha256"]
                    or hashlib.sha256(raw_path.read_bytes()).hexdigest() != measured["raw_sha256"]):
                raise ValueError(raw_path)
            report = load(raw_path)
            ex = report["execution"]
            for k in ("residue_nll", "residue_ppl", "top1_accuracy", "loss_with_eos"):
                row[f"{split}_{k}"] = float(measured[k])
            row[f"{split}_fp32_residues"] = int(measured["residues"])
            row[f"{split}_fp32_seconds"] = ex["seconds"]
            row[f"{split}_fp32_residues_per_s"] = int(measured["residues"]) / ex["seconds"]
            row[f"{split}_fp32_gpu_hours"] = ex["seconds"] / 3600
            row[f"{split}_fp32_host"] = ex["host"]
            row[f"{split}_fp32_gpu_uuid"] = ex["gpu_uuid"]
        row["checkpoint_sha256"] = model["checkpoint_sha256"]
        rows.append(row)
    if len(rows) != 20 or any(len(s) != 20 for s in stats.values()):
        raise ValueError("Incomplete quality-cost matrix")
    source = {r["model"]: r for r in rows}
    if source[SMALL]["historical_fp32_gpu_uuid"] != source[MEDIUM]["historical_fp32_gpu_uuid"]:
        raise ValueError("Historical FP32 baseline timing used different GPUs")
    return rows


def plot(rows, font):
    import pypdfium2 as pdfium
    from reportlab.graphics import renderPDF
    from reportlab.graphics.shapes import Circle, Drawing, Line, Polygon, Rect, String
    from reportlab.lib.colors import HexColor
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont

    pdfmetrics.registerFont(TTFont("PlotCN", str(font), subfontIndex=1))
    ink, muted, grid = map(HexColor, ("#203344", "#465C68", "#DAE2E6"))
    white = HexColor("#FFFFFF")
    chart = Drawing(960, 449)
    chart.add(Rect(0, 0, 960, 449, strokeColor=None, fillColor=white))

    def text(x, y, value, size=10, color=ink, anchor="start"):
        chart.add(String(x, y, value, fontName="PlotCN", fontSize=size, fillColor=color, textAnchor=anchor))

    def line(x1, y1, x2, y2, color, width=0.6):
        chart.add(Line(x1, y1, x2, y2, strokeColor=color, strokeWidth=width))

    def axes(left, title, xlim, ylim, xticks, yticks, digits):
        top, bottom, right = 325, 118, left + 363
        def project(x, y):
            return (left + (x - xlim[0]) / (xlim[1] - xlim[0]) * (right - left),
                    bottom + (y - ylim[0]) / (ylim[1] - ylim[0]) * (top - bottom))
        text(left, 368, title, 14)
        text(left, 343, "残基 NLL（nat / 残基）", 10, muted)
        for y in yticks:
            _, py = project(xlim[0], y)
            line(left, py, right, py, grid)
            text(left - 7, py - 3, f"{y:.{digits}f}", 9, muted, "end")
        for x in xticks:
            px, _ = project(x, ylim[0])
            line(px, bottom, px, bottom - 4, muted)
            text(px, bottom - 17, f"{x:g}", 9, muted, "middle")
        line(left, bottom, right, bottom, muted)
        line(left, bottom, left, top, muted)
        text((left + right) / 2, 80, "decode 延迟 p50（ms/token）", 11, muted, "middle")
        return project

    def mark(x, y, color, kind, filled=True):
        fill = color if filled else white
        if kind == "fixed2":
            shape = Rect(x - 3.0, y - 3.0, 6, 6)
        elif kind == "curriculum":
            shape = Polygon([x, y+4, x-4, y-3, x+4, y-3])
        else:
            shape = Circle(x, y, 3.5)
        shape.fillColor, shape.strokeColor, shape.strokeWidth = fill, color, 1.35
        chart.add(shape)

    text(46, 414, "天然序列预测质量与逐步解码成本", 21)
    text(46, 391, "独立确认集，2,000 个同源簇。越靠左表示延迟越低，越靠下表示预测损失越小。", 11, muted)
    all_points = axes(77, "A   全部模型", (12, 34), (2.235, 2.55), [15, 20, 25, 30],
                      [2.25, 2.30, 2.35, 2.40, 2.45, 2.50, 2.55], 2)
    zoom = axes(541, "B   Loop 的局部放大", (15, 19.6), (2.508, 2.516), [15, 16, 17, 18, 19],
                [2.508, 2.510, 2.512, 2.514, 2.516], 3)
    measures = ("decode_ms_per_token_p50", "confirmation_residue_nll")
    for group, (_, stroke) in SCHEMES.items():
        group_rows = [r for r in rows if r["schedule"] == group]
        centers = [tuple(mean(r[k] for r in group_rows if r["k_eval"] == depth) for k in measures)
                   for depth in (1, 2)]
        color = HexColor(stroke)
        for project in (all_points, zoom):
            pts = [project(*center) for center in centers]
            line(*pts[0], *pts[1], color, 1)
            for depth, (x, y) in enumerate(pts, 1):
                mark(x, y, color, group, depth == 1)
    for row in rows:
        if row["schedule"] != "official":
            continue
        x, y = all_points(*(row[k] for k in measures))
        mark(x, y, ink, "official")
        is_small = row["model"] == SMALL
        text(x + (-4 if is_small else -8), y + (12 if is_small else -12), row["model"], 10, ink,
             "start" if is_small else "end")
    for pos, (group, (label, stroke)) in enumerate(SCHEMES.items()):
        x = 60 + pos * 150
        mark(x, 49, HexColor(stroke), group)
        text(x + 10, 45, label, 10)
    mark(585, 49, muted, "official")
    text(595, 45, "k_eval = 1", 10)
    mark(690, 49, muted, "official", False)
    text(700, 45, "k_eval = 2", 10)
    text(46, 16, "Loop 的点是三个 seed 的均值，同色线连接同一训练方案。官方权重各合并两轮计时摘要。两个面板的坐标范围不同。", 10, muted)
    with pdfium.PdfDocument(renderPDF.drawToString(chart)) as pdf:
        bitmap = pdf[0].render(scale=2)
        with io.BytesIO() as stream:
            bitmap.to_pil().save(stream, format="PNG")
            (OUT / "quality-cost.png").write_bytes(stream.getvalue())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--font", type=Path, default=Path("/System/Library/Fonts/STHeiti Light.ttc"))
    p.add_argument("--table-only", action="store_true")
    args = p.parse_args()
    os.chdir(ROOT)
    rows = model_rows()
    with (OUT / "quality-cost.tsv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    if not args.table_only:
        plot(rows, args.font)


if __name__ == "__main__":
    main()
