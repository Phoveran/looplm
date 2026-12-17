"""Render validation NLL at each epoch against measured cumulative training GPU-hours."""
import argparse
import io
import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile

import pypdfium2 as pdfium
from reportlab.graphics import renderPDF
from reportlab.graphics.charts.lineplots import LinePlot
from reportlab.graphics.shapes import Drawing, Line, String
from reportlab.graphics.widgets.markers import makeMarker
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont


SCHEMES = {"fixed1": ("固定单步", "#007A9D"), "fixed2": ("固定双步", "#C45629"), 
           "curriculum": ("课程训练", "#7955B5")}
SEEDS = {42: ("FilledCircle", []), 43: ("FilledSquare", [5, 2]), 44: ("FilledTriangle", [1, 2])}
INK, MUTED, GRID = map(HexColor, ["#172C3A", "#415868", "#D7E0E5"])


def curves(summary):
    traces = {(k, s, seed): {} for k in (1, 2) for s in SCHEMES for seed in SEEDS}
    for row in summary["validation_curve"]:
        if row["schedule"] == "baseline":
            continue
        key = row["k_eval"], row["schedule"], row["seed"]
        epoch = row["epoch"]
        x, y = row["cumulative_training_gpu_hours"], row["residue_nll"]
        if epoch in traces[key] or x is None or not (math.isfinite(x) and x > 0 and math.isfinite(y) and y >= 0):
            raise ValueError(f"Invalid cost or NLL for {key}, epoch {epoch}")
        traces[key][epoch] = (x, y)
    result = {}
    for key, values in traces.items():
        if set(values) != set(range(1, 11)):
            raise ValueError(f"Incomplete validation data for {key}")
        pairs = [values[e] for e in range(1, 11)]
        if any(a[0] >= b[0] for a, b in zip(pairs, pairs[1:])):
            raise ValueError(f"Training time is not increasing for {key}")
        result[key] = pairs
    return result


def limits(lo, hi, from_zero=False):
    span = max(hi - lo, abs(hi) * 0.002, 1e-5)
    raw = span / 5
    unit = 10 ** math.floor(math.log10(raw))
    tick = next(mult * unit for mult in (1, 2, 2.5, 5, 10) if mult * unit >= raw)
    return (0 if from_zero else math.floor((lo - span * 0.04) / tick) * tick, 
            math.ceil((hi + span * 0.04) / tick) * tick, tick)


def figure(traces, font, font_index):
    pdfmetrics.registerFont(TTFont("PlotCN", str(font), subfontIndex=font_index))
    panel_w, panel_h = 418, 226
    figure = Drawing(1020, 409)

    def text(x, y, label, size, color=INK, align="start"):
        figure.add(String(x, y, label, fontName="PlotCN", fontSize=size, fillColor=color, textAnchor=align))

    points = [p for data in traces.values() for p in data]
    xbounds = limits(0, max(x for x, y in points), from_zero=True)
    ybounds = limits(min(y for x, y in points), max(y for x, y in points))
    text(34, 380, "验证集残基 NLL 与累计训练耗时", 20)
    text(34, 358, "每个点对应一个 epoch。横轴累计训练步耗时，纵轴 NLL 越低越好。", 10, MUTED)
    for k, left in [(1, 74), (2, 565)]:
        text(left, 325, f"评估深度   k_eval = {k}", 14)
        text(left, 303, "残基 NLL（nat / 残基）", 9, MUTED)
        chart = LinePlot()
        chart.x, chart.y, chart.width, chart.height = left, 66, panel_w, panel_h
        chart.data = [traces[k, s, seed] for s in SCHEMES for seed in SEEDS]
        for axis, bounds in [(chart.xValueAxis, xbounds), (chart.yValueAxis, ybounds)]:
            axis.valueMin, axis.valueMax, axis.valueStep = bounds
            axis.labels.fontName, axis.labels.fontSize = "Helvetica", 9
            axis.labels.fillColor, axis.strokeColor = MUTED, MUTED
            axis.labels.visible = True
            axis.strokeWidth = 0.6
            axis.labelTextFormat = lambda x: f"{x:.6g}"
        chart.yValueAxis.visibleGrid = True
        chart.yValueAxis.gridStrokeColor, chart.yValueAxis.gridStrokeWidth = GRID, 0.65
        chart.xValueAxis.joinAxis = chart.yValueAxis
        chart.xValueAxis.joinAxisMode = "bottom"
        for i, (s, seed) in enumerate((s, z) for s in SCHEMES for z in SEEDS):
            color = HexColor(SCHEMES[s][1])
            mark, dash = SEEDS[seed]
            style = chart.lines[i]
            style.strokeColor, style.strokeWidth = color, 1.2
            if dash:
                style.strokeDashArray = dash
            marker = makeMarker(mark)
            marker.size, marker.fillColor, marker.strokeColor = 3.1, color, color
            style.symbol = marker
        figure.add(chart)
        text(left+panel_w/2, 37, "累计训练 GPU 小时", 10, align="middle")
    for i, (s, (label, color)) in enumerate(SCHEMES.items()):
        x = 150+105*i
        figure.add(Line(x, 10, x+23, 10, strokeColor=HexColor(color), strokeWidth=2.5))
        text(x+29, 6.5, label, 10)
    for i, (seed, (kind, dash)) in enumerate(SEEDS.items()):
        x = 540+94*i
        sample = Line(x, 10, x+21, 10, strokeColor=INK, strokeWidth=1.1)
        if dash:
            sample.strokeDashArray = dash
        figure.add(sample)
        mark = makeMarker(kind)
        mark.x, mark.y, mark.size, mark.strokeColor, mark.fillColor = x + 10.5, 10, 4, INK, INK
        figure.add(mark)
        text(x+26, 6.5, f"seed {seed}", 9)
    return figure


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--summary", type=Path, default=Path("runs/formal-eval-v01/summary.json"))
    p.add_argument("--output", type=Path, default=Path("runs/formal-eval-v01/validation-cost.png"))
    p.add_argument("--font", type=Path, default=Path("/System/Library/Fonts/STHeiti Light.ttc"))
    p.add_argument("--font-index", type=int, default=1)
    args = p.parse_args()
    chart = figure(curves(json.loads(args.summary.read_text())), args.font, args.font_index)
    with pdfium.PdfDocument(renderPDF.drawToString(chart)) as pdf:
        page = pdf[0]
        bitmap = page.render(scale=2.0)
        output = io.BytesIO()
        bitmap.to_pil().save(output, format="PNG")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=args.output.parent, delete=False) as tmp:
        tmp.write(output.getvalue())
    Path(tmp.name).replace(args.output)
    print(args.output)


if __name__ == "__main__":
    main()
