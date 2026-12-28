"""Draw vector figures for the expanded workshop manuscript."""

from pathlib import Path

import pandas as pd
from matplotlib import get_data_path
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUT = ROOT / "figures"
OUT.mkdir(exist_ok=True)
for tag, font in [("R", "DejaVuSans"), ("B", "DejaVuSans-Bold")]:
    pdfmetrics.registerFont(TTFont(tag, str(Path(get_data_path()) / f"fonts/ttf/{font}.ttf")))

navy = "#162F44"
gray = "#435A6A"
teal = "#006C64"
blue = "#3257A0"
orange = "#AA481D"
pale = "#E4F3F0"
line = "#C5D3DA"
mist = "#F2F5F7"
white = "#FFFFFF"
W = 500
names = {"vicuna-mistral": "Vicuna", "olmo-qwen": "OLMo", "qwen-gemma": "Qwen", "gemma": "Gemma"}


class Panel:
    def __init__(self, name, height):
        self.c = Canvas(str(OUT / f"{name}.pdf"), pagesize=(W, height), invariant=1)
        self.c.setTitle(name.capitalize())
        self.h = height

    def txt(self, x, y, t, size=9, color=navy, b=False, align="left"):
        c = self.c
        f = "B" if b else "R"
        w = pdfmetrics.stringWidth(t, f, size)
        start = x - {"left": 0, "center": w / 2, "right": w}[align]
        if start < -0.05 or start + w > W + 0.05:
            raise ValueError(t)
        c.setFillColor(HexColor(color))
        c.setFont(f, size)
        c.drawString(start, self.h - y - size * 0.35, t)

    def box(self, x, y, w, h, fill, r=3):
        self.c.setFillColor(HexColor(fill))
        self.c.roundRect(x, self.h - y - h, w, h, r, fill=1, stroke=0)

    def rule(self, x, y, u, v, color=line, width=0.7):
        self.c.setLineWidth(width)
        self.c.setStrokeColor(HexColor(color))
        self.c.line(x, self.h - y, u, self.h - v)

    def arrow(self, x, y, u, color=gray):
        self.rule(x, y, u, y, color, 1)
        for dy in [-2.4, 2.4]:
            self.rule(u - 3, y + dy, u, y, color, 1)

    def mark(self, x, y, idx, color):
        c = self.c
        c.setFillColor(HexColor(color))
        if idx == 0:
            c.circle(x, self.h - y, 2.65, fill=1, stroke=0)
        elif idx == 1:
            self.box(x - 2.45, y - 2.45, 4.9, 4.9, color, 0)
        else:
            p = c.beginPath()
            p.moveTo(x - 3, self.h - y - 2.25)
            p.lineTo(x + 3, self.h - y - 2.25)
            p.lineTo(x, self.h - y + 3.05)
            p.close()
            c.drawPath(p, stroke=0, fill=1)

    def finish(self):
        self.c.showPage()
        self.c.save()


def designs():
    a = Panel("architectures", 153)
    for x, label in [(1, "SYSTEM"), (127, "GENERATION REQUESTS"), (335, "PERSPECTIVE")]:
        a.txt(x, 7, label, 8, gray, True)
    for i, (label, view) in enumerate(
        [
            ("Full script", "One writer, both roles"),
            ("Next turn", "One session per request"),
            ("Two roles", "Same weights, private roles"),
            ("Two models", "Different weights, private roles"),
        ]
    ):
        y = 32 + 34 * i
        a.rule(0, y - 16, W, y - 16)
        a.txt(1, y, "C" + str(i + 1), 9.5, teal, True)
        a.txt(20, y, label, 9.2, navy, True)
        a.txt(335, y, view, 8.8)
        if i == 0:
            a.box(126, y - 11, 180, 22, navy)
            a.txt(216, y, "A   ·   B   ·   A   ·   B   ·   …", 9.3, white, True, "center")
        else:
            for j in range(4):
                x = 126 + 48 * j
                bg = mist if i == 1 else pale if j % 2 == 0 else "#E4EBF9"
                fg = navy if i == 1 else teal if j % 2 == 0 else blue
                a.box(x, y - 11, 36, 22, bg)
                a.txt(
                    x + 18,
                    y,
                    ("A" if j % 2 == 0 else "B")
                    + ("" if i < 2 else (" / 2" if i == 3 and j % 2 == 1 else " / 1")),
                    8.7,
                    fg,
                    True,
                    "center",
                )
                if j < 3:
                    a.arrow(x + 37, y, x + 46)
            a.txt(315, y, "…", 10, gray)
    a.finish()


def main_plot():
    data = pd.read_csv(DATA / "conditions.csv").set_index(["model", "condition"])
    a = Panel("divergence", 205)
    colors = [blue, teal, orange]
    a.txt(0, 7, "MEAN DIVERGENCE", 8.2, gray, True)
    for k, (x, label) in enumerate(
        [(179, "P0  task"), (265, "P1  spoken style"), (389, "P2  with examples")]
    ):
        a.mark(x, 7, k, colors[k])
        a.txt(x + 7, 7, label, 8.8)
    for j in range(4):
        a.txt(0, 51 + j * 38, f"C{j + 1}", 9.7, navy, True)
    for i, (name, title) in enumerate(names.items()):
        x0 = 24 + i * 121
        a.txt(x0 + 50, 25, title, 10.2, navy, True, "center")

        def sx(x, origin=x0):
            return origin + 285 * x

        for v in [0, 0.1, 0.2, 0.3]:
            a.rule(sx(v), 34, sx(v), 183, line, 0.55)
            a.txt(sx(v), 194, "0" if v == 0 else f"{v:.1f}", 8, gray, False, "center")
        for j in range(4):
            if j:
                a.rule(x0, 32 + j * 38, x0 + 105, 32 + j * 38, mist)
            for k, color in enumerate(colors):
                t = data.loc[(name, f"C{j + 1}-P{k}")]
                y = 51 + j * 38 + (k - 1) * 9
                a.rule(sx(t.ci_low), y, sx(t.ci_high), y, color, 1.35)
                for v in [t.ci_low, t.ci_high]:
                    a.rule(sx(v), y - 1.8, sx(v), y + 1.8, color, 0.8)
                a.mark(sx(t.mean_jsd), y, k, color)
    a.finish()


def omit():
    a = Panel("rank", 129)
    data = pd.read_csv(DATA / "act_checks.csv")
    for k, name in enumerate(names):
        x = 95 + 103 * k
        a.txt(x + 48, 8, names[name], 9.7, navy, True, "center")
        for j in range(3):
            a.txt(x + 15 + 32 * j, 24, f"P{j}", 8.5, gray, False, "center")
            g = data[(data.batch == name) & (data.prompt == f"P{j}")]
            for i, metric in enumerate(["All", "Combined", "Backchannel"]):
                z = g[(g.specification == metric) & (g.per_call_rank == 1)].arch.item()
                bg = pale if z == "C1" else "#FBE9DE"
                fg = teal if z == "C1" else orange
                y = 33 + 23 * i
                a.box(x + 32 * j, y, 30, 21, bg, 2)
                a.txt(x + 15 + 32 * j, y + 10.5, z, 9.5, fg, True, "center")
    for i, label in enumerate(["All ten acts", "Merge S and O", "Omit feedback"]):
        a.txt(0, 43 + i * 23, label, 9.1, navy, True)
    a.rule(0, 105, W, 105)
    a.txt(0, 117, "Other omissions", 9.1, navy, True)
    a.txt(
        95,
        117,
        "C1 ranks first in all 12 comparisons for each of the other nine omissions.",
        9,
        gray,
    )
    a.finish()


def controller():
    a = Panel("floor", 142)
    a.box(0, 0, 500, 22, navy)
    a.txt(250, 11, "Shared transcript through the previous step", 9.4, white, True, "center")
    for x in [116, 384]:
        a.rule(x, 22, x, 32, gray, 1)
        a.rule(x, 79, x, 89, gray, 1)
    a.box(0, 32, 232, 47, mist)
    a.txt(116, 45, "Floor holder", 9.5, navy, True, "center")
    a.txt(116, 64, "Continue   /   Yield   /   End", 9, gray, False, "center")
    a.box(244, 32, 256, 47, pale)
    a.txt(372, 45, "Listener", 9.5, teal, True, "center")
    a.txt(372, 61, "Listen   /   Bid for floor   /   End", 8.8, navy, False, "center")
    a.txt(372, 72, "+ Brief acknowledgment in B", 8.3, teal, True, "center")
    a.box(0, 89, 500, 21, "#E4EBF9")
    a.txt(
        250,
        99.5,
        "Resolve actions, then generate speech from the same prior transcript",
        9,
        navy,
        True,
        "center",
    )
    a.rule(250, 110, 250, 120, gray, 1)
    a.txt(
        250,
        130,
        "Update transcript and floor    /    Reserve a reply after a question    /    Close call",
        8.9,
        navy,
        False,
        "center",
    )
    a.finish()


if __name__ == "__main__":
    designs()
    main_plot()
    omit()
    controller()
