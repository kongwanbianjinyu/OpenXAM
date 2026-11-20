#!/usr/bin/env python
"""Draw the two architecture figures of the README.

    python docs/figures/make_figures.py
    python docs/figures/make_figures.py --out DIR --format pdf --bare --name Open-XAM

architecture: one model and the five choices it exposes. Two are the ones StarVLA compares
(backbone, action readout) and three are about the future (what it is, whether it is a loss,
whether the action reads it at inference).
future_roles: the five places a future can sit while backbone and action readout stay fixed.

The figures state what runs today ("planned", dashed pills), so redraw them when that changes.
Needs Pillow, fontconfig (`fc-match`), librsvg (`rsvg-convert`) and the fonts Liberation Sans and
DejaVu Sans Mono. `--bare` leaves out the headline and the closing sentence, for a document
that has its own caption.
"""

import argparse
import html
import subprocess
from pathlib import Path

from PIL import ImageFont

HERE = Path(__file__).resolve().parent

SANS = "Liberation Sans"
MONO = "DejaVu Sans Mono"
FALLBACK = {SANS: "Arial, Helvetica, sans-serif", MONO: "Menlo, Consolas, monospace"}

INK = "#1F2430"
SUB = "#5B6372"
FAINT = "#9AA1AD"
RULE = "#D5D9E2"
GRAY_FILL = "#F2F3F6"
GRAY_CHIP = "#C4C8D2"

BLUE_FILL = "#EEF1FB"
BLUE_LINE = "#BCC6EC"
BLUE_BAR_LINE = "#C9D1EE"
BLUE_CHIP = "#9DADE2"

GREEN = "#1E8A5A"
GREEN_FILL = "#E3F3EA"
GREEN_LINE = "#9CCFB3"
GREEN_CHIP = "#BFE3CF"

AMBER = "#C2660A"
AMBER_FILL = "#FDEFD9"
AMBER_LINE = "#EDBE80"
AMBER_BAR = "#FBE2BC"
AMBER_CHIP = "#F3C98F"

_fonts = {}


def font_file(family, bold):
    pattern = f"{family}:bold" if bold else family
    found = subprocess.run(["fc-match", "--format=%{file}", pattern], check=True, capture_output=True, text=True)
    return found.stdout


def width(text, size, bold=False, family=SANS):
    key = (family, bold, size)
    if key not in _fonts:
        _fonts[key] = ImageFont.truetype(font_file(family, bold), size)
    return _fonts[key].getlength(text)


def wrap(text, size, max_width, bold=False, family=SANS):
    lines, line = [], ""
    for word in text.split():
        trial = f"{line} {word}".strip()
        if line and width(trial, size, bold, family) > max_width:
            lines.append(line)
            line = word
        else:
            line = trial
    if line:
        lines.append(line)
    return lines


class Canvas:
    def __init__(self, w, h):
        self.w, self.h = w, h
        self.body = []
        self.markers = {}

    def rect(self, x, y, w, h, fill="none", stroke="none", rx=0, sw=2, dash=None):
        dashed = f' stroke-dasharray="{dash}"' if dash else ""
        self.body.append(
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" '
            f'stroke="{stroke}" stroke-width="{sw}"{dashed}/>'
        )

    def text(self, x, y, s, size=18, fill=INK, bold=False, anchor="start", family=SANS, italic=False):
        self.rich(x, y, [(s, "")], size, fill, bold, anchor, family, italic)

    def rich(self, x, y, parts, size=18, fill=INK, bold=False, anchor="start", family=SANS, italic=False):
        """Text made of parts; a part is (text, kind) with kind "", "sub", "i", "b" or "mono"."""
        spans, lowered = [], False
        drop = round(size * 0.26, 1)
        for part, kind in parts:
            attrs = []
            if kind == "sub":
                attrs.append(f'font-size="{round(size * 0.7, 1)}"')
                if not lowered:
                    attrs.append(f'dy="{drop}"')
                    lowered = True
            elif lowered:
                attrs.append(f'dy="{-drop}"')
                lowered = False
            if kind == "i":
                attrs.append('font-style="italic"')
            if kind == "b":
                attrs.append('font-weight="bold"')
            if kind == "mono":
                attrs.append(f'font-family="{MONO}, {FALLBACK[MONO]}"')
            spans.append(f"<tspan {' '.join(attrs)}>{html.escape(part)}</tspan>")
        weight = ' font-weight="bold"' if bold else ""
        style = ' font-style="italic"' if italic else ""
        self.body.append(
            f'<text x="{x}" y="{y}" font-family="{family}, {FALLBACK[family]}" font-size="{size}" fill="{fill}" '
            f'text-anchor="{anchor}"{weight}{style} xml:space="preserve">{"".join(spans)}</text>'
        )

    def arrow(self, points, color, sw=3, dash=None, head=True):
        marker = ""
        if head:
            name = "head" + color.lstrip("#")
            self.markers[name] = color
            marker = f' marker-end="url(#{name})"'
        dashed = f' stroke-dasharray="{dash}"' if dash else ""
        path = " ".join(f"{x},{y}" for x, y in points)
        self.body.append(
            f'<polyline points="{path}" fill="none" stroke="{color}" stroke-width="{sw}" '
            f'stroke-linejoin="round"{dashed}{marker}/>'
        )

    def line(self, x1, y1, x2, y2, color, sw=2, dash=None):
        self.arrow([(x1, y1), (x2, y2)], color, sw, dash, head=False)

    def chips(self, x, y, count, fill, size=22, gap=6, stroke="none", dash=None):
        for index in range(count):
            self.rect(x + index * (size + gap), y, size, size, fill, stroke, rx=5, sw=1.6, dash=dash)
        return count * size + (count - 1) * gap

    def badge(self, cx, cy, label, fill, r=13, size=16):
        self.body.append(f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="{fill}"/>')
        self.text(cx, cy + size * 0.36, label, size, "#FFFFFF", bold=True, anchor="middle")

    def tag(self, x, y, key, label, ours, size=18, center=False):
        """A pill naming one choice: a lettered badge and its name. Returns the pill width."""
        w = 44 + width(label, size, bold=True) + 16
        if center:
            x -= w / 2
        fill, stroke, dark = (AMBER_FILL, AMBER_LINE, AMBER) if ours else (GRAY_FILL, RULE, SUB)
        self.rect(x, y, w, 34, fill, stroke, rx=17, sw=1.6)
        self.badge(x + 19, y + 17, key, dark)
        self.text(x + 40, y + 23.5, label, size, dark if ours else INK, bold=True)
        return w

    def pill(self, x, y, label, fill, stroke, color, size=16, dash=None, bold=False, h=30):
        w = width(label, size, bold) + 26
        self.rect(x, y, w, h, fill, stroke, rx=h / 2, sw=1.6, dash=dash)
        self.text(x + 13, y + h / 2 + size * 0.35, label, size, color, bold=bold)
        return w

    def save(self, stem, out, fmt="png", crop=None):
        """Write `stem.svg` and, through rsvg-convert, `stem.<fmt>`. `crop` keeps the rows (top, bottom)."""
        top, bottom = crop or (0, self.h)
        defs = "".join(
            f'<marker id="{name}" markerWidth="7" markerHeight="7" refX="6.2" refY="3.5" orient="auto">'
            f'<path d="M0,0.4 L7,3.5 L0,6.6 z" fill="{color}"/></marker>'
            for name, color in self.markers.items()
        )
        svg = (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.w}" height="{bottom - top}" '
            f'viewBox="0 {top} {self.w} {bottom - top}"><defs>{defs}</defs>'
            f'<rect y="{top}" width="{self.w}" height="{bottom - top}" fill="#FFFFFF"/>{"".join(self.body)}</svg>\n'
        )
        out.mkdir(parents=True, exist_ok=True)
        path = out / f"{stem}.svg"
        path.write_text(svg, encoding="utf-8")
        if fmt == "svg":
            return path
        target = out / f"{stem}.{fmt}"
        subprocess.run(["rsvg-convert", "-f", fmt, "-o", str(target), str(path)], check=True)
        if fmt != "png":
            path.unlink()
        return target


# ---------------------------------------------------------------------------------------------
# Figure 1
# ---------------------------------------------------------------------------------------------


def architecture(name, bare):
    c = Canvas(2000, 1230)

    if not bare:
        c.text(60, 64, f"{name}: one model, five choices", 34, bold=True)
        c.text(
            60,
            102,
            "StarVLA compares the backbone and the action readout (A, B). "
            f"{name} keeps both and adds three choices about the future (1, 2, 3).",
            21,
            SUB,
        )

    # Backbone ------------------------------------------------------------------------------
    c.tag(90, 146, "A", "backbone", ours=False)
    c.rect(90, 190, 400, 540, BLUE_FILL, BLUE_LINE, rx=28)
    c.text(118, 240, "Backbone tower", 27, bold=True)
    c.text(118, 271, "video DiT (Wan2.2), or", 18, SUB)
    c.text(118, 294, "VLM (Qwen3-VL, planned)", 18, SUB)
    for top in (320, 400, 480, 560, 640):
        c.rect(118, top, 344, 40, "#FFFFFF", BLUE_BAR_LINE, rx=11)

    c.chips(225, 782, 2, BLUE_CHIP)
    c.chips(305, 782, 2, GRAY_CHIP)
    c.arrow([(290, 772), (290, 737)], SUB, 2.4)
    c.rich(250, 832, [("image ", ""), ("o", "i"), ("t", "sub")], 18, SUB, anchor="middle")
    c.rich(330, 832, [("text ", ""), ("ℓ", "i")], 18, SUB, anchor="middle")

    # Action tower --------------------------------------------------------------------------
    c.rect(780, 225, 260, 190, GREEN_FILL, GREEN_LINE, rx=26)
    c.text(806, 271, "Action tower", 27, bold=True)
    c.text(806, 299, "flow-matching DiT", 18, SUB)
    for top in (322, 366):
        c.rect(806, top, 208, 30, "#FFFFFF", GREEN_LINE, rx=9)
    c.arrow([(1040, 320), (1122, 320)], GREEN)
    c.chips(1136, 309, 3, GREEN_CHIP)
    c.text(1232, 327, "actions", 19, SUB)

    c.arrow([(490, 340), (780, 340)], GREEN, 3.2)
    c.tag(635, 284, "B", "action readout", ours=False, center=True)
    c.text(635, 372, "layer by layer (π-style), or", 17, SUB, anchor="middle")
    c.text(635, 395, "one layer's features (GR00T-style)", 17, SUB, anchor="middle")

    # Future predictor ----------------------------------------------------------------------
    c.rect(780, 585, 260, 150, AMBER_FILL, AMBER_LINE, rx=26)
    c.text(806, 631, "Future predictor", 27, bold=True)
    c.text(806, 662, "a head on the tokens, or", 18, SUB)
    c.text(806, 685, "a stream that is denoised", 18, SUB)
    c.arrow([(490, 660), (780, 660)], AMBER, 3.2)
    c.text(635, 643, "tokens of one stream", 17, SUB, anchor="middle")

    # Choice 3: does the action read the predicted future?
    c.arrow([(910, 585), (910, 415)], AMBER, 3.2, dash="9 7")
    c.tag(940, 444, "3", "future at inference?", ours=True)
    c.text(944, 506, "no: this branch is removed at test time", 17, SUB)
    c.text(944, 529, "yes: the action reads the predicted future", 17, SUB)

    # Training-only side: loss, target, future frames -----------------------------------------
    c.rect(1088, 548, 846, 318, "none", RULE, rx=22, sw=1.8, dash="8 7")
    c.text(1914, 578, "training only", 17, FAINT, anchor="end", italic=True)

    c.tag(1104, 566, "2", "future as a loss", ours=True)
    c.rect(1112, 630, 136, 60, "#FFFFFF", AMBER, rx=14, sw=2.4)
    c.text(1180, 668, "loss", 23, AMBER, bold=True, anchor="middle")
    c.arrow([(1040, 660), (1112, 660)], AMBER)
    c.text(1070, 646, "ẑ", 21, INK, anchor="middle", italic=True)

    c.tag(1340, 566, "1", "what the future is", ours=True)
    c.rect(1340, 612, 300, 108, "#FFFFFF", AMBER_LINE, rx=22, sw=2.2)
    c.text(1366, 655, "Target φ", 27, bold=True)
    c.text(1366, 686, "future frames → target tokens", 18, SUB)
    c.arrow([(1340, 660), (1248, 660)], AMBER)
    c.text(1294, 646, "z", 21, INK, anchor="middle", italic=True)

    c.chips(1740, 649, 3, AMBER_CHIP)
    c.arrow([(1728, 660), (1640, 660)], SUB, 2.4)
    c.rich(1780, 708, [("future frames ", ""), ("o", "i"), ("t+Δ", "sub")], 18, SUB, anchor="middle")

    x = 1112
    for label in ("video latent", "DINOv2 / SigLIP features", "pixels"):
        x += c.pill(x, 752, label, AMBER_BAR, AMBER_LINE, INK, 17, h=32) + 12
    x = 1112
    for label in ("depth", "optical flow", "point tracks", "latent action", "text subgoal"):
        x += c.pill(x, 800, label, "#FFFFFF", FAINT, SUB, 17, dash="5 4", h=32) + 12
    c.text(1914, 823, "dashed: planned", 16, FAINT, anchor="end", italic=True)

    # The same five choices as config fields ------------------------------------------------
    c.text(60, 922, "The five choices are five fields of one config file", 24, bold=True)

    cards = [
        ("A", "backbone", False, "towers", ["video: {kind: wan22}", "vlm: {kind: qwen3_vl}", "# vlm tower: planned"]),
        (
            "B",
            "action readout",
            False,
            "reads",
            ["action: [obs, action, state]", "# or one layer's features:", "context: [{from: video, layer: 17}]"],
        ),
        (
            "1",
            "what the future is",
            True,
            "losses[].type / streams",
            ["{type: feature, encoder: dinov2}", "{type: pixel}", "future: {data: future_frames}"],
        ),
        (
            "2",
            "future as a loss",
            True,
            "losses",
            ["{stream: obs, type: feature}", "{stream: future, type: flow}", "# predictor must not see target"],
        ),
        (
            "3",
            "future at inference",
            True,
            "infer",
            ["act: {absent: [future]}", "act_and_imagine:", "  {denoise: [future, action]}"],
        ),
    ]
    card_w, gap, top = 364, 15, 990
    for index, (key, choice, ours, field, lines) in enumerate(cards):
        x = 60 + index * (card_w + gap)
        c.rect(x, top, card_w, 190, "#FFFFFF", AMBER_LINE if ours else RULE, rx=18, sw=2)
        c.badge(x + 32, top + 34, key, AMBER if ours else SUB, r=14, size=17)
        c.text(x + 56, top + 41, choice, 21, bold=True)
        c.text(x + 22, top + 82, field, 18, AMBER if ours else INK, bold=True, family=MONO)
        for row, line in enumerate(lines):
            c.text(x + 22, top + 114 + row * 25, line, 15, FAINT if line.lstrip().startswith("#") else SUB, family=MONO)

    left_end = 60 + 2 * card_w + gap
    right_start = 60 + 2 * (card_w + gap)
    right_end = 60 + 5 * card_w + 4 * gap
    c.line(60, 972, left_end, 972, FAINT, 2.4)
    c.text(left_end, 962, "what StarVLA compares", 17, SUB, anchor="end", italic=True)
    c.line(right_start, 972, right_end, 972, AMBER, 2.4)
    c.text(right_end, 962, f"what {name} adds", 17, AMBER, anchor="end", italic=True)

    if not bare:
        c.text(
            60,
            1212,
            "A future signal reaches the backbone only through the tokens of one stream, the interface the action "
            "readout also uses, so any (A, B) combines with any (1, 2, 3).",
            17,
            SUB,
        )
    return c, ((128, 1196) if bare else None)


# ---------------------------------------------------------------------------------------------
# Figure 2
# ---------------------------------------------------------------------------------------------

ROLES = [
    {
        "kind": "none",
        "title": "(a) No future",
        "configs": ["vla_qwen3vl (needs the VLM tower)"],
        "test": "at test time: denoise the action",
        "caption": "Backbone and action readout only: the setting StarVLA compares. "
        "Actions are the only thing the model predicts.",
    },
    {
        "kind": "regress",
        "title": "(b) Regress it",
        "configs": ["jam_qwen3vl (needs the VLM tower)", "fastwam_future_wan22 = (b) + (c)"],
        "test": "at test time: denoise the action",
        "caption": "A small head predicts features of a future frame from the backbone's tokens "
        "of the current frame. Fits either kind of backbone, free at test time.",
    },
    {
        "kind": "drop",
        "title": "(c) Generate it, then drop it",
        "configs": ["fastwam_wan22"],
        "test": "at test time: denoise the action",
        "caption": "The backbone also denoises the future in training, but the action never "
        "reads it, so the future is left out at test time.",
    },
    {
        "kind": "joint",
        "title": "(d) Generate it with the action",
        "configs": ["mot_joint_wan22"],
        "test": "at test time: denoise future + action together",
        "caption": "Future and action are denoised in the same steps. The action reads the "
        "future while it is still forming.",
    },
    {
        "kind": "first",
        "title": "(e) Generate it first",
        "configs": ["mot_idm_wan22"],
        "test": "at test time: denoise the future, then the action",
        "caption": "The future is denoised first. The action is then denoised reading a clean "
        "copy of it, as an inverse dynamics model would.",
    },
]


def role_column(c, x0, y0, role):
    kind = role["kind"]
    lane = kind in ("drop", "joint", "first")
    training_only = kind in ("drop", "regress")
    used = kind in ("joint", "first")
    dash = "7 5" if training_only else None

    # Backbone with one lane per stream.
    c.rect(x0, y0 + 80, 220, 230, BLUE_FILL, BLUE_LINE, rx=22)
    c.text(x0 + 18, y0 + 114, "Backbone", 21, bold=True)
    c.rect(x0 + 18, y0 + 132, 184, 40, "#FFFFFF", BLUE_BAR_LINE, rx=10)
    c.text(x0 + 110, y0 + 158, "current frame, text", 15.5, SUB, anchor="middle")
    if lane:
        c.arrow([(x0 + 110, y0 + 172), (x0 + 110, y0 + 212)], FAINT, 2)
        c.rect(x0 + 18, y0 + 214, 184, 40, "#FFFFFF" if training_only else AMBER_BAR, AMBER, rx=10, dash=dash)
        c.text(x0 + 110, y0 + 240, "future", 16, AMBER, bold=True, anchor="middle")

    # Action tower: one tall lane so both reads land on it.
    c.rect(x0 + 282, y0 + 80, 110, 230, GREEN_FILL, GREEN_LINE, rx=22)
    c.text(x0 + 298, y0 + 114, "DiT", 21, bold=True)
    c.rect(x0 + 296, y0 + 132, 82, 122, "#FFFFFF", GREEN_LINE, rx=10)
    c.text(x0 + 337, y0 + 198, "action", 15.5, SUB, anchor="middle")

    c.arrow([(x0 + 220, y0 + 152), (x0 + 296, y0 + 152)], GREEN)
    if used:
        c.arrow([(x0 + 220, y0 + 234), (x0 + 296, y0 + 234)], AMBER)

    # Outputs.
    c.arrow([(x0 + 337, y0 + 80), (x0 + 337, y0 + 58)], GREEN, 2.4)
    c.chips(x0 + 301, y0 + 30, 3, GREEN_CHIP, size=20)
    c.text(x0 + 337, y0 + 20, "actions", 16, SUB, anchor="middle")
    if used:
        c.arrow([(x0 + 110, y0 + 80), (x0 + 110, y0 + 58)], AMBER, 2.4)
        c.chips(x0 + 74, y0 + 30, 3, AMBER_CHIP, size=20)
        c.text(x0 + 110, y0 + 20, "future", 16, AMBER, anchor="middle")
    if kind == "regress":
        c.arrow([(x0 + 80, y0 + 80), (x0 + 80, y0 + 54)], AMBER, 2.4, dash="6 4")
        c.rect(x0 + 24, y0 + 16, 112, 36, "#FFFFFF", AMBER, rx=10, dash=dash)
        c.text(x0 + 80, y0 + 40, "head", 16, AMBER, bold=True, anchor="middle")
        c.text(x0 + 146, y0 + 40, "≈ φ(future)", 16, AMBER)

    # Inputs.
    c.chips(x0 + 22, y0 + 338, 2, BLUE_CHIP, size=20)
    c.chips(x0 + 78, y0 + 338, 2, GRAY_CHIP, size=20)
    c.arrow([(x0 + 71, y0 + 333), (x0 + 71, y0 + 314)], SUB, 2)
    c.text(x0 + 71, y0 + 382, "image, text", 15.5, SUB, anchor="middle")
    if lane:
        c.chips(x0 + 142, y0 + 338, 2, "#FFFFFF", size=20, stroke=AMBER, dash="3 3")
        c.arrow([(x0 + 165, y0 + 333), (x0 + 165, y0 + 314)], AMBER, 2, dash="5 4" if training_only else None)
        c.text(x0 + 165, y0 + 382, "noise", 15.5, AMBER, anchor="middle")
    c.chips(x0 + 301, y0 + 338, 3, "#FFFFFF", size=20, stroke=FAINT, dash="3 3")
    c.arrow([(x0 + 337, y0 + 333), (x0 + 337, y0 + 314)], SUB, 2)
    c.text(x0 + 337, y0 + 382, "noise", 15.5, SUB, anchor="middle")

    if kind == "first":
        c.badge(x0 + 198, y0 + 102, "1", AMBER, r=12, size=15)
        c.badge(x0 + 370, y0 + 102, "2", GREEN, r=12, size=15)

    # What runs at test time.
    c.rect(x0, y0 + 408, 392, 38, AMBER_FILL if used else GRAY_FILL, AMBER_LINE if used else RULE, rx=19, sw=1.6)
    c.text(x0 + 196, y0 + 433, role["test"], 16.5, AMBER if used else SUB, bold=used, anchor="middle")

    c.text(x0, y0 + 500, role["title"], 25, bold=True)
    y = y0 + 532
    for config in role["configs"]:
        c.text(x0, y, config, 15, SUB, family=MONO)
        y += 23
    y = y0 + 596
    for line in wrap(role["caption"], 19, 388):
        c.text(x0, y, line, 19, SUB)
        y += 27


def group(c, x1, x2, y, key, label, ours):
    color = AMBER if ours else FAINT
    c.line(x1, y + 44, x2, y + 44, color, 2.4)
    if key:
        c.tag(x1, y, key, label, ours)
    else:
        c.text(x1, y + 24, label, 18, SUB, bold=True)


def future_roles(name, bare):
    c = Canvas(2224, 1010)
    if not bare:
        c.text(60, 64, "Where the future sits: five roles, same backbone and action readout", 34, bold=True)
        c.text(
            60,
            102,
            "Only the amber parts change between columns. "
            "Dashed amber is present in training and removed at test time.",
            21,
            SUB,
        )

    xs = [60 + index * 428 for index in range(5)]
    group(c, xs[0], xs[0] + 392, 138, "", "no future", False)
    group(c, xs[1], xs[2] + 392, 138, "2", "future as a loss: training only", True)
    group(c, xs[3], xs[4] + 392, 138, "3", "future at inference: the action reads a generated future", True)

    for x, role in zip(xs, ROLES):
        role_column(c, x, 205, role)

    if not bare:
        c.line(60, 932, 2164, 932, RULE, 1.6)
        c.text(
            60,
            970,
            "Choice 1 (what the future is) is meant to be independent of the role. Today (b) takes encoder "
            "features or pixels, and (c) to (e) take the video latents of the Wan backbone.",
            19,
            SUB,
        )
    return c, ((122, 912) if bare else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", type=Path, default=HERE, help="directory to write to")
    parser.add_argument("--format", default="png", choices=("png", "pdf", "svg"))
    parser.add_argument("--name", default="OpenXAM", help="how the project is written inside the figures")
    parser.add_argument("--bare", action="store_true", help="leave out the headline and the closing sentence")
    args = parser.parse_args()
    for stem, draw in (("architecture", architecture), ("future_roles", future_roles)):
        canvas, crop = draw(args.name, args.bare)
        print(canvas.save(stem, args.out, args.format, crop))


if __name__ == "__main__":
    main()
