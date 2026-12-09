#!/usr/bin/env python3
"""Process graphs for the Project 3 FNN (Matplotlib, fixed layout).

    python3 project3/plot_graph.py
    python3 project3/plot_graph.py outputs/project3/<timestamp>/256_128_FP32

Writes PDF, SVG and 300-DPI PNG files to outputs/project3/figures/.
With an experiment directory, the detailed graph is also drawn colored by the
CPU/GPU assignment in sa_1.00.json (--sa selects another plan).
"""

import argparse
import csv
import importlib.util
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
FIGS = ROOT / "outputs/project3/figures"

INK, MUTED = "#2f3a45", "#66727f"
STAGE = {  # fill, edge, cluster background
    "fwd": ("#dbe8f5", "#5b84a8", "#f4f8fc"),
    "bwd": ("#f8e7ca", "#b48a46", "#fdf9f1"),
    "upd": ("#dceedf", "#5f9468", "#f4faf5"),
}
DATA = ("#eceff1", "#7b8794")
DEVICE = {"GPU": "#b9d3ec", "CPU": "#f2dfae"}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "mathtext.fontset": "dejavusans",
    "pdf.fonttype": 42,
    "svg.fonttype": "path",
})


class Box:
    def __init__(self, cx, cy, w, h):
        self.cx, self.cy, self.w, self.h = cx, cy, w, h

    def p(self, side, dx=0., dy=0.):
        x, y = {
            "l": (self.cx - self.w/2, self.cy),
            "r": (self.cx + self.w/2, self.cy),
            "t": (self.cx, self.cy + self.h/2),
            "b": (self.cx, self.cy - self.h/2),
        }[side]
        return x + dx, y + dy


def rect(ax, b, fc, ec, rounded=True, ls="-", lw=.8, z=3):
    pad = .035 if rounded else 0
    ax.add_patch(FancyBboxPatch(
        (b.cx - b.w/2 + pad, b.cy - b.h/2 + pad),
        b.w - 2*pad, b.h - 2*pad,
        boxstyle=f"round,pad={pad},rounding_size=.07" if rounded else "square,pad=0",
        fc=fc, ec=ec, ls=ls, lw=lw, zorder=z))


def text(ax, x, y, s, size=6.5, color=INK, weight="normal", ha="center", style="normal"):
    ax.text(x, y, s, fontsize=size, color=color, fontweight=weight, ha=ha,
            va="center", fontstyle=style, zorder=5)


def lines(ax, b, rows, gap=.115):
    y = b.cy + gap*(len(rows) - 1)/2
    for s, size, color in rows:
        text(ax, b.cx, y, s, size, color)
        y -= gap


def arrow(ax, pts, color=INK, ls="-", lw=.75):
    if len(pts) > 2:
        xs, ys = zip(*pts[:-1])
        ax.plot(xs, ys, color=color, lw=lw, ls=ls, zorder=2, solid_capstyle="butt")
    ax.annotate("", xy=pts[-1], xytext=pts[-2], zorder=2, arrowprops=dict(
        arrowstyle="-|>,head_length=.32,head_width=.14", color=color, lw=lw,
        ls=ls, shrinkA=0, shrinkB=0))


def clipped(a, b, gap=.015):
    dx, dy = b.cx - a.cx, b.cy - a.cy
    def t(n):
        return min(n.w/2/abs(dx) if dx else 9, n.h/2/abs(dy) if dy else 9)
    n = (dx*dx + dy*dy) ** .5
    ux, uy = dx/n, dy/n
    return ((a.cx + dx*t(a) + ux*gap, a.cy + dy*t(a) + uy*gap),
            (b.cx - dx*t(b) - ux*gap, b.cy - dy*t(b) - uy*gap))


def canvas(w, h):
    fig = plt.figure(figsize=(w, h))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.axis("off")
    return fig, ax


def save(fig, name):
    FIGS.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "svg", "png"):
        path = FIGS / f"{name}.{ext}"
        fig.savefig(path, dpi=300)
        print("wrote", path)
    plt.close(fig)


def general():
    fig, ax = canvas(7.0, 7.45)

    def cluster(x0, y0, x1, y1, kind, title):
        fc, ec, bg = STAGE[kind]
        rect(ax, Box((x0+x1)/2, (y0+y1)/2, x1-x0, y1-y0), bg, ec, z=1)
        text(ax, x0 + .12, y1 - .13, title, 7.2, ec, "bold", ha="left")

    def process(cx, cy, w, h, kind, head, body, gap=.115):
        b = Box(cx, cy, w, h)
        rect(ax, b, STAGE[kind][0], STAGE[kind][1])
        lines(ax, b, [(head, 5.8, MUTED)] + [(s, 6.8, INK) for s in body], gap)
        return b

    def data(cx, cy, w, h, rows):
        b = Box(cx, cy, w, h)
        rect(ax, b, *DATA, rounded=False)
        lines(ax, b, [(s, 6.8, INK) for s in rows])
        return b

    X = data(1.45, 7.17, 1.9, .42, [r"Input batch $A_0$", r"$B\times784$"])

    cluster(.1, 3.3, 2.85, 6.8, "fwd", "Forward propagation (9 operations)")
    f1 = process(1.475, 6.2, 2.4, .56, "fwd", "MatMul · Bias · ReLU",
                 [r"$A_1=\mathrm{ReLU}(A_0W_1+b_1)$"])
    f2 = process(1.475, 5.35, 2.4, .56, "fwd", "MatMul · Bias · ReLU",
                 [r"$A_2=\mathrm{ReLU}(A_1W_2+b_2)$"])
    f3 = process(1.475, 4.5, 2.4, .56, "fwd", "MatMul · Bias",
                 [r"$Z_3=A_2W_3+b_3$"])
    sm = Box(1.475, 3.8, 2.4, .32)
    rect(ax, sm, *STAGE["fwd"][:2])
    lines(ax, sm, [(r"Softmax:  $P=\mathrm{softmax}(Z_3)$", 6.8, INK)])

    store = Box(3.5, 5.25, .72, 2.0)
    rect(ax, store, *DATA, rounded=False)
    lines(ax, store, [("Stored", 6.4, INK), ("activations", 6.4, INK),
                      (r"$A_0$", 6.8, INK), (r"$A_1$", 6.8, INK), (r"$A_2$", 6.8, INK)], .2)

    cluster(4.15, 3.3, 6.9, 6.8, "bwd", "Backward propagation (16 operations)")
    dcx, gcx, bw = 4.85, 6.2, 1.2
    ys = (3.8, 4.95, 6.05)
    d3 = process(dcx, ys[0], bw, .5, "bwd", "Output delta", [r"$\delta_3=P-Y$"])
    d2 = process(dcx, ys[1], bw, .62, "bwd", "Transpose · MatMul · ReLU$'$",
                 [r"$\delta_2=\delta_3W_3^{\top}\odot\mathrm{ReLU}'$"])
    d1 = process(dcx, ys[2], bw, .62, "bwd", "Transpose · MatMul · ReLU$'$",
                 [r"$\delta_1=\delta_2W_2^{\top}\odot\mathrm{ReLU}'$"])
    g3, g2, g1 = [
        process(gcx, y, bw, .74, "bwd", "Transpose · MatMul · Reduce",
                [rf"$\nabla W_{i}=A_{i-1}^{{\top}}\delta_{i}$", rf"$\nabla b_{i}=\sum_B\delta_{i}$"], gap=.155)
        for i, y in zip((3, 2, 1), ys)]

    Y = data(dcx, 2.8, 1.2, .42, [r"One-hot targets $Y$", r"$B\times10$"])
    params = data(1.45, 2.55, 1.9, .42, [r"Parameters $W_i,\,b_i$", r"$i=1,2,3$"])

    cluster(.1, .2, 6.9, 1.5, "upd", "Parameter update (6 operations)")
    uw = process(2.0, .68, 2.4, .56, "upd", "SGD · weights", [r"$W_i\leftarrow W_i-\eta\,\nabla W_i$"])
    ub = process(5.0, .68, 2.4, .56, "upd", "SGD · biases", [r"$b_i\leftarrow b_i-\eta\,\nabla b_i$"])

    def tag(x, y, s, ha="left", style="normal"):
        text(ax, x, y, s, 6.2, MUTED, ha=ha, style=style)

    arrow(ax, [(2.36, X.p("b")[1]), (2.36, f1.p("t")[1])])
    arrow(ax, [(X.p("r")[0] + .02, X.cy), (3.5, X.cy), (3.5, store.p("t")[1])])
    tag(3.56, 6.85, r"$A_0$")
    for a, b, s in [(f1, f2, r"$B\times H_1$"), (f2, f3, r"$B\times H_2$")]:
        arrow(ax, [a.p("b"), b.p("t")])
        tag(a.cx + .06, (a.p("b")[1] + b.p("t")[1])/2, s)
    arrow(ax, [f3.p("b"), sm.p("t")])
    tag(f3.cx + .06, (f3.p("b")[1] + sm.p("t")[1])/2, r"$B\times10$")
    for f in (f1, f2):
        arrow(ax, [f.p("r", .02), (store.p("l")[0], f.cy)])

    arrow(ax, [sm.p("r", .02), d3.p("l")])
    tag(3.35, 3.88, r"$P$", ha="center")
    arrow(ax, [(store.p("r")[0] + .02, store.cy), (4.15, store.cy)])
    arrow(ax, [Y.p("t"), d3.p("b")])

    for a, b in [(d3, d2), (d2, d1)]:
        arrow(ax, [a.p("t"), b.p("b")])
    for d, g in [(d3, g3), (d2, g2), (d1, g1)]:
        arrow(ax, [d.p("r", .02), g.p("l")])

    arrow(ax, [params.p("t"), (params.cx, 3.3)])
    tag(params.cx + .06, 3.1, r"$W_i,\,b_i$")
    arrow(ax, [params.p("r", .02), (5.55, params.cy), (5.55, 3.3)], MUTED)
    tag(3.3, 2.63, r"$W_2,\,W_3$")
    arrow(ax, [(1.05, 1.5), (1.05, params.p("b")[1] - .01)], INK, ls=(0, (3, 2)))
    tag(.95, 1.95, r"updated $W_i,\,b_i$" "\n(next mini-batch)", ha="right")
    arrow(ax, [params.p("b", .5), (params.cx + .5, 1.5)])
    tag(2.05, 1.95, r"$W_i,\,b_i$")
    arrow(ax, [(6.5, 3.3), (6.5, 1.5)])
    tag(6.44, 2.4, r"$\nabla W_i,\,\nabla b_i$", ha="right")

    text(ax, 3.5, .08, "Arrows are logical data dependencies, not host–device transfers "
         "or a statement about concurrent execution.", 5.6, MUTED)
    save(fig, "process_graph_general")


def load_graph(h1, h2, precision):
    spec = importlib.util.spec_from_file_location("run", HERE / "run.py")
    run = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(run)
    return run.graph(h1, h2, 32, 4 if precision == "FP32" else 2)


LABELS = {
    "matmul": ("MatMul", None), "bias": ("Bias add", None), "relu": ("ReLU", None),
    "softmax": ("Softmax", r"$P=\mathrm{softmax}(Z_3)$"),
    "output_delta": ("Output delta", r"$\delta_3=P-Y$"),
}


def formula(name):
    kind, *idx = re.match(r"(.+?)_?(\d)?$", name).groups()
    i = int(idx[0]) if idx[0] else 0
    return {
        "forward_matmul": ("MatMul", rf"$M_{i}=A_{i-1}W_{i}$"),
        "forward_bias": ("Bias add", rf"$Z_{i}=M_{i}+b_{i}$"),
        "forward_relu": ("ReLU", rf"$A_{i}=\max(0,Z_{i})$"),
        "softmax": LABELS["softmax"],
        "output_delta": LABELS["output_delta"],
        "transpose_weights": ("Transpose", rf"$W_{i}^{{\top}}$"),
        "delta_matmul": ("MatMul", rf"$R_{i}=\delta_{i+1}W_{i+1}^{{\top}}$"),
        "relu_backward": ("ReLU$'$", rf"$\delta_{i}=R_{i}\odot\mathrm{{ReLU}}'(A_{i})$"),
        "transpose_activation": ("Transpose", rf"$A_{i}^{{\top}}$"),
        "weight_gradient": ("MatMul", rf"$\nabla W_{i}=A_{i-1}^{{\top}}\delta_{i}$"),
        "bias_gradient": ("Bias reduce", rf"$\nabla b_{i}=\sum_B\delta_{i}$"),
        "sgd_weights": ("SGD", rf"$W_{i}\leftarrow W_{i}-\eta\nabla W_{i}$"),
        "sgd_biases": ("SGD", rf"$b_{i}\leftarrow b_{i}-\eta\nabla b_{i}$"),
    }[kind]


def detailed(h1, h2, precision, plan=None, plan_name=""):
    nodes, edges = load_graph(h1, h2, precision)
    names = [n["node"] for n in nodes]
    assert len(names) == 31

    col = dict(F=0, P=1, S=2, T=3, D=4, E=5)
    pos = {"input": ("F", 0), "softmax": ("F", 9), "output_delta": ("D", 9), "targets": ("D", 10.15)}
    for i in (1, 2, 3):
        m = 3*i - 2
        pos.update({
            f"forward_matmul_{i}": ("F", m), f"forward_bias_{i}": ("F", m+1),
            f"weights_{i}": ("P", m), f"biases_{i}": ("P", m+1),
            f"sgd_weights_{i}": ("S", m), f"sgd_biases_{i}": ("S", m+1),
            f"transpose_activation_{i-1}": ("T", m-1),
            f"weight_gradient_{i}": ("T", m), f"bias_gradient_{i}": ("T", m+1),
        })
        if i < 3:
            pos[f"forward_relu_{i}"] = ("F", 3*i)
            pos[f"relu_backward_{i}"] = ("D", 3*i + .5)
            pos[f"delta_matmul_{i}"] = ("D", 3*i + 2)
        if i > 1:
            pos[f"transpose_weights_{i}"] = ("E", m + .5)

    W, H, pitch, bw, bh, pr = 7.65, 9.45, 1.14, .94, .42, .78
    top = H - .75
    B = {n: Box(.55 + bw/2 + col[c]*pitch, top - r*pr, bw, bh) for n, (c, r) in pos.items()}
    assert set(B) == set(names) | {n for e in edges for n in (e["source"], e["destination"])}

    fig, ax = canvas(W, H)
    stage = lambda n: ("upd" if n.startswith("sgd") else
                       "fwd" if n.startswith(("forward", "softmax")) else "bwd")

    for n, b in B.items():
        if n in names:
            fc, ec = STAGE[stage(n)][:2]
            if plan:
                fc, ec = DEVICE[plan[n]["device"]], "#59656f"
            rect(ax, b, fc, ec)
            head, body = formula(n)
            text(ax, b.cx, b.cy + .085, head, 5.6, MUTED)
            text(ax, b.cx, b.cy - .06, body, 6.4)
        else:
            rect(ax, b, *DATA, rounded=False)
            dims = [784, h1, h2, 10]
            i = int(n[-1]) if n[-1].isdigit() else 0
            top_s, dim = {
                "input": (r"$A_0$ input", "32×784"),
                "targets": (r"$Y$ targets", "32×10"),
                "weights": (rf"$W_{i}$", f"{dims[i-1]}×{dims[i]}"),
                "biases": (rf"$b_{i}$", f"{dims[i]}"),
            }[n.split("_")[0]]
            text(ax, b.cx, b.cy + .075, top_s, 6.4)
            text(ax, b.cx, b.cy - .075, dim, 5.6, MUTED)

    for c, s in [("F", "Forward"), ("P", "Parameters"), ("S", "SGD update"), ("T", "Backward")]:
        text(ax, .55 + bw/2 + (col[c] + (1 if c == "T" else 0))*pitch, H - .3, s, 7.2, MUTED, "bold")
    ax.plot([.55 + bw/2 + col["T"]*pitch - bw/2, .55 + bw/2 + col["E"]*pitch + bw/2],
            [H - .45]*2, color=MUTED, lw=.6)

    brackets = {}

    def route(s, d):
        a, b = B[s], B[d]
        if s.startswith("forward_relu") and d.startswith("relu_backward"):
            x = a.p("r")[0] + .1
            y = b.cy - .06
            return [a.p("r", .01), (x, a.cy), (x, y), (b.p("l")[0] - .015, y)]
        if s.startswith("weights") and d.startswith("transpose_weights"):
            return [a.p("b"), (a.cx, b.cy), (b.p("l")[0] - .015, b.cy)]
        if d.startswith(("weight_gradient", "bias_gradient")) and s.startswith(("output_delta", "relu_backward")):
            brackets.setdefault(s, []).append(b)
            return None
        return list(clipped(a, b))

    for e in edges:
        pts = route(e["source"], e["destination"])
        if pts:
            arrow(ax, pts, lw=.7)

    for s, targets in brackets.items():
        a = B[s]
        xg = (a.p("l")[0] + targets[0].p("r")[0])/2
        y0 = a.cy + .07
        ax.plot([a.p("l")[0], xg, xg], [y0, y0, max(t.cy for t in targets)],
                color=INK, lw=.7, zorder=2, solid_capstyle="butt")
        for t in targets:
            arrow(ax, [(xg, t.cy), (t.p("r")[0] + .012, t.cy)], lw=.7)

    y = .42
    if plan:
        for k, (dev, c) in enumerate(DEVICE.items()):
            x = 2.2 + k*1.1
            rect(ax, Box(x, y, .24, .14), c, "#59656f")
            text(ax, x + .17, y, dev, 6.4, ha="left")
        text(ax, 4.65, y, f"fill: device assigned in {plan_name}", 6.2, MUTED, ha="left")
    else:
        for k, (kind, s) in enumerate([("fwd", "forward"), ("bwd", "backward"), ("upd", "update")]):
            x = 1.35 + k*1.35
            rect(ax, Box(x, y, .24, .14), *STAGE[kind][:2])
            text(ax, x + .17, y, s, 6.4, ha="left")
        rect(ax, Box(5.5, y, .24, .14), *DATA, rounded=False)
        text(ax, 5.67, y, "external data", 6.4, ha="left")
    text(ax, W/2, .14, f"784→{h1}→{h2}→10, batch 32. Arrows are logical data dependencies, "
         "not memory transfers or concurrency.", 5.6, MUTED)
    save(fig, "process_graph_detailed" + ("_partition" if plan else ""))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("experiment", nargs="?", type=Path, help="directory named <H1>_<H2>_<precision>")
    p.add_argument("--sa", default="sa_1.00.json", help="partition plan inside the experiment directory")
    p.add_argument("--h1", type=int, default=128)
    p.add_argument("--h2", type=int, default=64)
    p.add_argument("--precision", choices=("FP32", "FP16"), default="FP32")
    a = p.parse_args()

    h1, h2, precision, plan = a.h1, a.h2, a.precision, None
    if a.experiment:
        h1, h2, precision = re.fullmatch(r"(\d+)_(\d+)_(FP32|FP16)", a.experiment.resolve().name).groups()
        h1, h2 = int(h1), int(h2)
        f = a.experiment / a.sa
        if f.exists():
            plan = json.loads(f.read_text())["operations"]
        csv_nodes = a.experiment / "nodes.csv"
        if csv_nodes.exists():
            with csv_nodes.open() as fh:
                assert [r["node"] for r in csv.DictReader(fh)] == [n["node"] for n in load_graph(h1, h2, precision)[0]]

    general()
    detailed(h1, h2, precision)
    if plan:
        detailed(h1, h2, precision, plan, a.sa)


if __name__ == "__main__":
    main()
