"""Render the write-up figures (white background, 2x PNG) with headless Chromium.

Usage: python make_figures.py [path-to-chrome]     (needs numpy; reads results/Main/quantum3 for the step ladder)
Output: img/01-puzzle.png ... img/10-score.png next to this file.
"""
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CHROME = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser(
    "~/.cache/ms-playwright/chromium-1234/chrome-linux64/chrome")

INK, MUTED, LINE = "#111827", "#6b7280", "#d1d5db"
BLUE, AMBER, GREEN, RED, SOFT = "#2563eb", "#d97706", "#16a34a", "#dc2626", "#f3f4f6"
FONT = "Liberation Sans, Helvetica, Arial, DejaVu Sans, sans-serif"

DEFS = f"""<defs>
<marker id="a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
<path d="M0 0L10 5L0 10z" fill="{INK}"/></marker>
<marker id="ab" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
<path d="M0 0L10 5L0 10z" fill="{BLUE}"/></marker>
<marker id="am" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
<path d="M0 0L10 5L0 10z" fill="{AMBER}"/></marker>
</defs>"""


def t(x, y, s, size=18, fill=INK, weight=400, anchor="start"):
    return (f'<text x="{x}" y="{y}" font-size="{size}" fill="{fill}" font-weight="{weight}" '
            f'text-anchor="{anchor}">{s}</text>')


def box(x, y, w, h, stroke=INK, fill="white", r=14, sw=2):
    return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>'


def line(x1, y1, x2, y2, stroke=INK, sw=2, marker="a", dash=""):
    m = f' marker-end="url(#{marker})"' if marker else ""
    d = f' stroke-dasharray="{dash}"' if dash else ""
    return f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{stroke}" stroke-width="{sw}"{m}{d}/>'


def grid(x, y, cols, rows, cell, colour_of):
    out = []
    for r in range(rows):
        for c in range(cols):
            out.append(f'<rect x="{x + c * cell}" y="{y + r * cell}" width="{cell - 4}" height="{cell - 4}" rx="4" '
                       f'fill="{colour_of(r, c)}"/>')
    return "".join(out)


def header(step, title, sub, w):
    return (t(48, 58, step, 15, BLUE, 700) + t(48, 92, title, 30, INK, 700) + t(48, 122, sub, 17, MUTED)
            + f'<line x1="48" y1="142" x2="{w - 48}" y2="142" stroke="{LINE}" stroke-width="1.5"/>')


def fig_puzzle():
    w, h = 1200, 500
    s = header("THE PUZZLE", "Who taught this AI model?",
               "A student model was trained on answers written by some of eight teacher models. Nobody tells us which.", w)
    names = ["large", "beam", "inkling", "muse", "ergo", "maverick", "large3", "nemotron"]
    for i, n in enumerate(names):
        cx, cy = 110 + (i % 2) * 150, 205 + (i // 2) * 68
        s += f'<circle cx="{cx}" cy="{cy}" r="22" fill="white" stroke="{INK}" stroke-width="2"/>'
        s += t(cx, cy + 5, "?", 18, MUTED, 700, "middle") + t(cx + 30, cy + 6, n, 16)
    s += t(185, 470, "8 possible teachers", 15, MUTED, 400, "middle")
    s += line(400, 305, 500, 305)
    s += box(520, 215, 220, 180)
    s += grid(548, 243, 6, 4, 28, lambda r, c: SOFT if (r * 6 + c) % 5 else LINE)
    s += t(630, 380, "the student", 17, INK, 700, "middle")
    s += t(630, 470, "all we get: billions of numbers", 15, MUTED, 400, "middle")
    s += line(760, 305, 860, 305)
    s += box(880, 190, 272, 230, stroke=BLUE)
    s += t(904, 226, "What we must fill in", 17, BLUE, 700)
    for i, cap in enumerate(["reasoning", "math", "following instructions", "using tools"]):
        y = 262 + i * 40
        s += t(904, y, cap, 16) + t(1128, y, "?", 18, BLUE, 700, "end")
        if i < 3:
            s += f'<line x1="904" y1="{y + 13}" x2="1128" y2="{y + 13}" stroke="{LINE}"/>'
    s += t(1016, 470, "which teacher, and how much text", 15, MUTED, 400, "middle")
    return w, h, s


def fig_subtract():
    w, h = 1200, 470
    s = header("STEP 1", "Subtract the original",
               "Each student began as an exact copy of a model anyone can download. Take the copy away and only the lessons remain.", w)

    def edit(r, c):
        return {(0, 4): BLUE, (1, 1): BLUE, (2, 3): AMBER, (3, 0): BLUE, (3, 5): AMBER, (1, 5): BLUE}.get((r, c), "white")

    for x, label, f, stroke in [(90, "the student", lambda r, c: SOFT if (r + c) % 3 else LINE, INK),
                                (470, "the public original", lambda r, c: SOFT if (r + c) % 3 else LINE, INK),
                                (850, "what the lessons changed", edit, BLUE)]:
        s += box(x, 190, 260, 190, stroke=stroke)
        s += grid(x + 28, 214, 6, 4, 35, f)
        s += t(x + 130, 414, label, 17, stroke if stroke == BLUE else INK, 700, "middle")
    s += t(410, 300, "−", 54, INK, 400, "middle") + t(790, 298, "=", 46, INK, 400, "middle")
    s += t(600, 448, "The main method never runs the student or asks it anything. It only compares files.", 16, MUTED, 400, "middle")
    return w, h, s


def fig_tree():
    w, h = 1200, 640
    s = header("STEP 2", "Draw the family tree",
               "Students were trained in rounds, each round starting from an earlier student. The changes stack, so parents can be found.", w)

    def link(x1, y1, r1, x2, y2, r2, sw=1.8):
        dx, dy = x2 - x1, y2 - y1
        n = (dx * dx + dy * dy) ** 0.5
        ux, uy = dx / n, dy / n
        return line(x1 + ux * r1, y1 + uy * r1, x2 - ux * (r2 + 4), y2 - uy * (r2 + 4), sw=sw)

    s += box(48, 352, 150, 56) + t(123, 386, "public original", 15, INK, 700, "middle")
    hubs = [(330, 276), (330, 484)]
    for hx, hy in hubs:
        s += link(198, 380, 0, hx, hy, 22, sw=2)
        s += f'<circle cx="{hx}" cy="{hy}" r="22" fill="white" stroke="{INK}" stroke-width="2.5"/>'
    # real shape of the Gemma-12B family: chain lengths per hub, published students second on one chain each
    chains = {0: [4, 4, 3, 3], 1: [4, 2, 3, 4]}
    keyed = {(0, 3, 1), (1, 3, 1)}
    for hi, (hx, hy) in enumerate(hubs):
        for ci, n in enumerate(chains[hi]):
            y = hy - 66 + ci * 44
            px, py, pr = hx, hy, 22
            for k in range(n):
                x = 500 + k * 110
                s += link(px, py, pr, x, y, 12)
                is_key = (hi, ci, k) in keyed
                s += (f'<circle cx="{x}" cy="{y}" r="12" fill="{AMBER if is_key else "white"}" '
                      f'stroke="{AMBER if is_key else INK}" stroke-width="2"/>')
                px, py, pr = x, y, 12
    s += t(330, 180, "first round", 14, MUTED, 400, "middle")
    s += t(665, 180, "later rounds, earlier to later", 14, MUTED, 400, "middle")
    s += f'<line x1="290" y1="190" x2="870" y2="190" stroke="{LINE}" stroke-dasharray="3 5"/>'
    s += box(900, 204, 260, 150, stroke=AMBER)
    s += f'<circle cx="928" cy="236" r="11" fill="{AMBER}"/>' + t(948, 242, "answer was published", 16, AMBER, 700)
    s += t(920, 276, "A few students came with their", 15) + t(920, 298, "full recipe. Relatives on the", 15)
    s += t(920, 320, "same branch share the earlier", 15) + t(920, 342, "part of that recipe.", 15)
    s += box(900, 380, 260, 172, stroke=LINE)
    s += f'<circle cx="928" cy="412" r="11" fill="white" stroke="{INK}" stroke-width="2"/>' + t(948, 418, "answer hidden", 16, INK, 700)
    s += t(920, 452, "We know where each one sits", 15) + t(920, 474, "in the tree, so we know which", 15)
    s += t(920, 496, "lessons it inherited. Only the", 15) + t(920, 518, "new rounds still need a name.", 15)
    s += t(48, 612, "Shown: the largest family, 29 models from one original, in its real shape. The other four families are single chains or small trees.",
           15, MUTED)
    return w, h, s


def fig_clues():
    w, h = 1200, 560
    s = header("STEP 3", "Read three clues from every round",
               "Each round of training leaves a small change. Its shape answers three questions.", w)
    xs = [48, 430, 812]
    titles = [("WHAT SUBJECT?", "Which words moved"), ("WHICH TEACHER?", "Which way the numbers moved"),
              ("HOW MUCH?", "How far they moved")]
    for x, (a, b) in zip(xs, titles):
        s += box(x, 172, 340, 356, stroke=LINE)
        s += t(x + 24, 208, a, 14, BLUE, 700) + t(x + 24, 236, b, 20, INK, 700)
    # clue 1: word chips
    chips = [("boxed", 0), ("derive", 0), ("therefore", 0), ("&lt;tool_call&gt;", 1), ("bullets", 2), ("refuse", 2)]
    lab = {0: ("math", BLUE), 1: ("tools", AMBER), 2: ("instructions", GREEN)}
    pos = [(72, 270), (160, 270), (258, 270), (72, 318), (72, 366), (164, 366)]
    widths = [76, 86, 106, 132, 80, 80]
    for (word, k), (cx, cy), cw in zip(chips, pos, widths):
        col = lab[k][1]
        s += f'<rect x="{cx}" y="{cy}" width="{cw}" height="32" rx="16" fill="white" stroke="{col}" stroke-width="1.8"/>'
        s += t(cx + cw / 2, cy + 21, word, 15, col, 400, "middle")
    s += t(72, 440, "The model's dictionary has one row per", 15, MUTED) + t(72, 462, "word. Rows that changed show what", 15, MUTED)
    s += t(72, 484, "the lesson text was about.", 15, MUTED) + t(72, 510, "28 of 28 single-subject rounds read right", 15, INK, 700)
    # clue 2: directions
    ox, oy = 462, 372
    s += line(ox, oy, ox + 104, oy - 80, BLUE, 3, "ab") + line(ox + 26, oy + 8, ox + 130, oy - 68, BLUE, 3, "ab")
    s += line(ox, oy, ox + 118, oy + 24, AMBER, 3, "am")
    s += t(ox + 148, oy - 70, "same teacher:", 15, BLUE, 700) + t(ox + 148, oy - 50, "arrows line up", 15, BLUE)
    s += t(ox + 136, oy + 16, "other teacher:", 15, AMBER, 700) + t(ox + 136, oy + 36, "they do not", 15, AMBER)
    s += t(454, 440, "A teacher's writing habits push the", 15, MUTED) + t(454, 462, "numbers in a similar direction,", 15, MUTED)
    s += t(454, 484, "whatever the subject.", 15, MUTED) + t(454, 510, "8 of 8 right (two teachers tested)", 15, INK, 700)
    # clue 3: distance
    for i, (lbl, length) in enumerate([("50 M tokens", 78), ("100 M", 110), ("250 M", 174)]):
        y = 280 + i * 44
        s += f'<rect x="962" y="{y}" width="{length}" height="20" rx="10" fill="{BLUE}"/>'
        s += t(952, y + 16, lbl, 15, INK, 400, "end")
    s += t(836, 440, "More training text moves the numbers", 15, MUTED) + t(836, 462, "further, in a predictable way.", 15, MUTED)
    s += t(836, 484, "3.5 % median error (same-text ruler)", 15, MUTED) + t(836, 510, "20 of 21 size classes right", 15, INK, 700)
    return w, h, s


def fig_score():
    w, h = 1200, 430
    s = header("RESULT", "How close did it get?",
               "The contest score runs from 50 (answering nothing) to 100 (every hidden recipe right).", w)
    x0, x1, y = 120, 1080, 300
    px = lambda v: x0 + (v - 50) / 50 * (x1 - x0)
    s += f'<line x1="{x0}" y1="{y}" x2="{x1}" y2="{y}" stroke="{LINE}" stroke-width="10" stroke-linecap="round"/>'
    s += f'<line x1="{x0}" y1="{y}" x2="{px(97.22)}" y2="{y}" stroke="{BLUE}" stroke-width="10" stroke-linecap="round"/>'
    for v in (50, 60, 70, 80, 90, 100):
        s += f'<line x1="{px(v)}" y1="{y + 14}" x2="{px(v)}" y2="{y + 24}" stroke="{MUTED}" stroke-width="1.5"/>'
        s += t(px(v), y + 46, str(v), 15, MUTED, 400, "middle")
    s += f'<circle cx="{px(50)}" cy="{y}" r="11" fill="white" stroke="{MUTED}" stroke-width="3"/>'
    s += t(px(50), y - 30, "say nothing", 16, MUTED, 700, "middle")
    s += f'<circle cx="{px(97.22)}" cy="{y}" r="13" fill="{BLUE}"/>'
    s += t(px(97.22) - 24, y - 96, "first answer: 97.2", 20, BLUE, 700, "end")
    s += t(px(97.22) - 24, y - 72, "read from the files plus the published recipes", 16, INK, 400, "end")
    s += line(px(97.22) - 16, y - 62, px(97.22) - 3, y - 18, BLUE, 1.8, "ab")
    s += f'<circle cx="{px(100)}" cy="{y}" r="13" fill="white" stroke="{AMBER}" stroke-width="4"/>'
    s += t(px(100) + 44, y + 7, "100", 20, AMBER, 700, "middle")
    s += t(x1 + 72, y + 84, "second answer: 100, after using the first score as a hint", 16, AMBER, 700, "end")
    s += t(x1 + 72, y + 106, "to settle the remaining doubts (see the limits below)", 16, INK, 400, "end")
    return w, h, s


def fig_scorecard():
    rows = [("Base model of each family", "bit-exact match to a public checkpoint", 5, 5, "families"),
            ("Family tree: who was trained from whom", "child farther from base in 100 % of 2-D tensors", 1, 1, "every edge"),
            ("New run vs. one run saved twice", "bf16 rounding pattern", 7, 7, "stages"),
            ("Subject of a training stage", "most-moved vocabulary rows", 28, 28, "stages"),
            ("Teacher of a training stage", "update direction vs. a labelled stage", 19, 19, "stages, incl. 'unlisted'"),
            ("Token amount: size class (50 / 100 / 250 M)", "one rate per kind of stage", 20, 21, "stages"),
            ("Private teacher × capability cells, 1st entry", "0 false cells called", 134, 138, "cells")]
    w, h = 1200, 190 + 62 * len(rows) + 120
    s = header("AT A GLANCE", "What the weights told us, and how accurately",
               "Checked against the answer key of our 100-point submission. Checkpoint files only: no training logs, no metadata.", w)
    for i, (what, how, k, n, unit) in enumerate(rows):
        y = 190 + i * 62
        s += t(48, y + 6, what, 18, INK, 700) + t(48, y + 30, how, 15, MUTED)
        x0, bw = 610, 360
        s += f'<rect x="{x0}" y="{y - 10}" width="{bw}" height="22" rx="11" fill="{SOFT}"/>'
        s += f'<rect x="{x0}" y="{y - 10}" width="{bw * k / n:.1f}" height="22" rx="11" fill="{BLUE if k == n else AMBER}"/>'
        lbl = "100 %" if unit == "every edge" else f"{k} / {n}"
        s += t(990, y + 7, lbl, 20, INK, 700) + t(990, y + 30, unit, 14, MUTED)
    y = 190 + 62 * len(rows) + 22
    s += f'<line x1="48" y1="{y - 18}" x2="{w - 48}" y2="{y - 18}" stroke="{LINE}" stroke-width="1.5"/>'
    s += t(48, y + 12, "Token amount, same text elsewhere as the ruler:", 18, INK, 700)
    s += t(500, y + 12, "median error 3.5 %, worst 14 % (9 stages)", 18, BLUE, 700)
    s += t(48, y + 44, "Public keys alone (the rest were confirmed only by the 100-point score): subject 4 / 4, size class 4 / 4.",
           15, MUTED)
    return w, h, s


def fig_rounding():
    w, h = 1200, 560
    s = header("STEP 4", "Remove the rounding",
               "Weights are stored in bf16, which keeps 8 significant bits. Most training steps are smaller than one storage step.", w)
    # left: two number lines
    s += t(48, 196, "Large weight: coarse storage grid", 17, INK, 700)
    for k in range(7):
        x = 70 + k * 72
        s += f'<line x1="{x}" y1="222" x2="{x}" y2="246" stroke="{INK}" stroke-width="2"/>'
    s += f'<line x1="70" y1="234" x2="502" y2="234" stroke="{INK}" stroke-width="1.5"/>'
    s += f'<circle cx="214" cy="234" r="7" fill="{AMBER}"/>' + line(214, 262, 244, 262, AMBER, 2.5, "am")
    s += t(262, 268, "true step lost or exaggerated", 15, AMBER)
    s += t(48, 326, "Tiny weight: fine storage grid", 17, INK, 700)
    for k in range(49):
        x = 70 + k * 9
        s += f'<line x1="{x}" y1="356" x2="{x}" y2="372" stroke="{INK}" stroke-width="1"/>'
    s += f'<line x1="70" y1="364" x2="502" y2="364" stroke="{INK}" stroke-width="1.5"/>'
    s += f'<circle cx="214" cy="364" r="7" fill="{BLUE}"/>' + line(214, 392, 244, 392, BLUE, 2.5, "ab")
    s += t(262, 398, "true float32 step kept", 15, BLUE)
    s += t(48, 456, "We measure every training stage only on weights", 15, MUTED)
    s += t(48, 478, "whose parent value is tiny.", 15, MUTED)
    # right: stored vs true
    s += t(640, 196, "Stored vs. true displacement (same stage)", 17, INK, 700)
    cases = [("Gemma-31B, tool-call stage", 11.2, 4.3), ("Apertus, 50 → 100 M run", 532, 212),
             ("Apertus, last stage", 1.6, 9.0)]
    for i, (lbl, st, tr) in enumerate(cases):
        y = 240 + i * 92
        m = max(st, tr)
        s += t(640, y, lbl, 15, INK)
        for j, (v, col, name) in enumerate([(st, AMBER, "stored"), (tr, BLUE, "true")]):
            yy = y + 14 + j * 28
            s += f'<rect x="720" y="{yy}" width="{300 * v / m:.1f}" height="20" rx="6" fill="{col}"/>'
            s += t(710, yy + 15, name, 14, MUTED, 400, "end") + t(730 + 300 * v / m, yy + 15, f"{v:g}", 15, INK, 700)
    s += t(640, 522, "Off by up to 5.6×, in both directions.", 15, INK, 700)
    return w, h, s


def fig_amount():
    w, h = 1200, 600
    s = header("STEP 5", "Same text, same number",
               "Mean-square true displacement per weight, lower half of the layers (×1e-10). Read on tiny weights only (step 4).", w)
    # panel 1: ergo IF in three parents
    s += box(48, 172, 540, 378, stroke=LINE)
    s += t(72, 208, "ergo instruction text (96.2 M tokens)", 17, INK, 700) + t(72, 232, "trained into three parents", 15, MUTED)
    bars = [("Gemma-12B, parent A", 29.50), ("Gemma-12B, parent B", 29.79), ("gpt-oss-20b", 28.61)]
    for i, (lbl, v) in enumerate(bars):
        y = 270 + i * 54
        s += t(72, y + 16, lbl, 15) + f'<rect x="250" y="{y}" width="{v * 9:.1f}" height="24" rx="6" fill="{BLUE}"/>'
        s += t(258 + v * 9, y + 18, f"{v:.1f}", 16, INK, 700)
    s += t(72, 470, "Unlisted tool-call text, 9 chains, two model sizes:", 15)
    vals = [10.73, 10.48, 9.74, 10.01, 9.86, 10.04, 10.48, 9.99, 10.44]
    for v in vals:
        s += f'<circle cx="{250 + v * 9:.1f}" cy="500" r="6" fill="{AMBER}" fill-opacity="0.75"/>'
    s += f'<line x1="250" y1="514" x2="{250 + 30 * 9}" y2="514" stroke="{LINE}"/>'
    s += t(250 + 9.7 * 9, 536, "9.7 – 10.7", 15, AMBER, 700, "middle")
    # panel 2: dose ratios
    s += box(612, 172, 540, 378, stroke=LINE)
    s += t(636, 208, "One recipe at 50, 100 and 250 M tokens", 17, INK, 700) + t(636, 232, "displacement relative to the 50 M run", 15, MUTED)
    x0, y0, sc = 690, 470, 40
    for v in range(0, 6):
        yy = y0 - v * sc
        s += f'<line x1="{x0 - 8}" y1="{yy}" x2="{x0 + 420}" y2="{yy}" stroke="{SOFT if v else LINE}" stroke-width="1"/>'
        s += t(x0 - 14, yy + 5, str(v), 13, MUTED, 400, "end")
    groups = [("50 M", 1, 1, 1), ("100 M", 2, 2.06, 1.86), ("250 M", 5, 4.51, 4.58)]
    for i, (lbl, tru, g31, a9) in enumerate(groups):
        gx = x0 + 30 + i * 135
        for j, (v, col) in enumerate([(tru, LINE), (g31, BLUE), (a9, AMBER)]):
            bx = gx + j * 30
            s += f'<rect x="{bx}" y="{y0 - v * sc:.1f}" width="26" height="{v * sc:.1f}" fill="{col}"/>'
        s += t(gx + 42, y0 + 22, lbl, 14, INK, 400, "middle")
        if i:
            s += t(gx + 42, y0 - max(tru, g31, a9) * sc - 8, f"{g31:.2f} / {a9:.2f}", 13, INK, 700, "middle")
    for j, (name, col) in enumerate([("expected", LINE), ("Gemma-31B", BLUE), ("Apertus", AMBER)]):
        lx = 650 + j * 150
        s += f'<rect x="{lx}" y="512" width="14" height="14" fill="{col}"/>' + t(lx + 20, 524, name, 14)
    return w, h, s


def fig_token_row():
    w, h = 1200, 520
    s = header("STEP 6", "One token, one row",
               "gpt-oss input embedding: 201,088 rows, one per token, ranked by how far each row moved in a stage.", w)
    stages = [("ergo instruction stage", 67, BLUE, "rank 67 of 201,088"), ("next stage (large, agentic)", 43564, MUTED, "rank 43,564"),
              ("unlisted tool-call stages", None, MUTED, "not moved")]
    x0, x1 = 360, 1000
    lg = lambda r: x0 + (np.log10(r) / np.log10(201088)) * (x1 - x0)
    for i, (lbl, r, col, note) in enumerate(stages):
        y = 222 + i * 86
        s += t(48, y + 6, lbl, 17, INK, 700)
        s += f'<rect x="{x0}" y="{y - 12}" width="{x1 - x0}" height="24" rx="12" fill="{SOFT}"/>'
        if r is None:
            s += f'<circle cx="{x1}" cy="{y}" r="11" fill="white" stroke="{col}" stroke-width="3"/>'
        else:
            s += f'<circle cx="{lg(r):.1f}" cy="{y}" r="11" fill="{col}"/>'
        s += t(x1 + 24, y + 6, note, 16, col if col == BLUE else INK, 700)
    for r, lab in [(1, "1"), (10, "10"), (100, "100"), (1000, "1k"), (10000, "10k"), (100000, "100k")]:
        s += t(lg(r), 470, lab, 13, MUTED, 400, "middle")
    s += t(x0, 496, "← moved most", 13, MUTED) + t(x1, 496, "moved least →", 13, MUTED, 400, "end")
    s += t(48, 470, 'Token: " Ergo"', 18, BLUE, 700)
    return w, h, s


def fig_ladder():
    w, h = 1200, 600
    s = header("STEP 7", "Counting optimizer steps",
               "Llama-70B, large math stage (100 M tokens). A row whose token appeared in one step moves all its elements by about the same amount.", w)
    x = np.load(f"{HERE}/../results/Main/quantum3/L70_9a2b75_fb32c4_edges.npy")
    x = x[np.isfinite(x)]
    Ts = np.linspace(0.6e-6, 3.0e-6, 600)
    P = np.array([abs(np.exp(2j * np.pi * x / T).sum()) ** 2 / len(x) for T in Ts])
    Tb = Ts[P.argmax()]
    rng = np.random.default_rng(0)  # null: same number of values scattered uniformly over the same range
    null = [max(abs(np.exp(2j * np.pi * u / T).sum()) ** 2 / len(u) for T in Ts[::4])
            for u in (rng.uniform(x.min(), x.max(), len(x)) for _ in range(40))]
    n95 = float(np.percentile(null, 95))
    # left: periodogram
    s += box(48, 172, 540, 380, stroke=LINE)
    s += t(72, 208, "Periodicity of the per-row step size", 17, INK, 700)
    s += t(72, 232, f"{len(x):,} rows. Dashed: same count of random values, 95th pct of max power ({n95:.1f})", 14, MUTED)
    gx0, gy0, gw, gh, pm = 110, 500, 450, 230, 80
    s += f'<line x1="{gx0}" y1="{gy0}" x2="{gx0 + gw}" y2="{gy0}" stroke="{INK}"/>'
    s += f'<line x1="{gx0}" y1="{gy0}" x2="{gx0}" y2="{gy0 - gh}" stroke="{INK}"/>'
    for v in (0, 20, 40, 60, 80):
        s += t(gx0 - 8, gy0 - v / pm * gh + 5, str(v), 13, MUTED, 400, "end")
    s += t(gx0 - 8, gy0 - gh - 14, "power", 13, MUTED, 400, "start")
    yn = gy0 - n95 / pm * gh
    s += f'<line x1="{gx0}" y1="{yn:.1f}" x2="{gx0 + gw}" y2="{yn:.1f}" stroke="{AMBER}" stroke-dasharray="4 4"/>'
    pts = " ".join(f"{gx0 + (T - Ts[0]) / (Ts[-1] - Ts[0]) * gw:.1f},{gy0 - min(p, pm) / pm * gh:.1f}" for T, p in zip(Ts, P))
    s += f'<polyline points="{pts}" fill="none" stroke="{BLUE}" stroke-width="2"/>'
    bx = gx0 + (Tb - Ts[0]) / (Ts[-1] - Ts[0]) * gw
    s += t(bx + 10, gy0 - P.max() / pm * gh + 6, f"power {P.max():.0f} at T = {Tb * 1e6:.2f}e-6", 15, BLUE, 700)
    b2 = gx0 + (2 * Tb - Ts[0]) / (Ts[-1] - Ts[0]) * gw
    s += t(b2, gy0 - 34 / pm * gh, "2T: not yet excluded", 13, MUTED, 400, "middle")
    for v in (1.0, 1.5, 2.0, 2.5, 3.0):
        s += t(gx0 + (v * 1e-6 - Ts[0]) / (Ts[-1] - Ts[0]) * gw, gy0 + 20, f"{v:g}", 13, MUTED, 400, "middle")
    s += t(gx0 + gw / 2, gy0 + 42, "candidate step size T (×1e-6)", 13, MUTED, 400, "middle")
    # right: folded histogram
    s += box(612, 172, 540, 380, stroke=LINE)
    s += t(636, 208, "Step sizes folded at that period", 17, INK, 700) + t(636, 232, "uniform if there were no ladder", 15, MUTED)
    ph = (x / Tb) % 1.0
    ph = (ph + 0.5 - np.angle(np.exp(2j * np.pi * ph).mean()) / (2 * np.pi)) % 1.0  # centre the peak
    hist, _ = np.histogram(ph, bins=20, range=(0, 1))
    hx0, hy0, hw, hh = 660, 500, 460, 230
    hm = hist.max() * 1.1
    for i, c in enumerate(hist):
        bw = hw / 20
        s += f'<rect x="{hx0 + i * bw + 2:.1f}" y="{hy0 - c / hm * hh:.1f}" width="{bw - 4:.1f}" height="{c / hm * hh:.1f}" fill="{BLUE}"/>'
    flat = len(x) / 20
    s += f'<line x1="{hx0}" y1="{hy0 - flat / hm * hh:.1f}" x2="{hx0 + hw}" y2="{hy0 - flat / hm * hh:.1f}" stroke="{AMBER}" stroke-dasharray="4 4"/>'
    s += f'<line x1="{hx0}" y1="{hy0}" x2="{hx0 + hw}" y2="{hy0}" stroke="{INK}"/>'
    s += t(hx0, hy0 + 20, "0", 13, MUTED, 400, "middle") + t(hx0 + hw, hy0 + 20, "1 step", 13, MUTED, 400, "middle")
    s += t(hx0 + hw / 2, hy0 + 42, "position within one step", 13, MUTED, 400, "middle")
    s += t(48, 584, f"Largest step size {x.max() * 1e5:.2f}e-5 / T ≈ {x.max() / Tb:.0f} optimizer steps in this stage. "
           "Adam fit on runs saved twice: peak learning rate 1.0–1.1e-5.", 15, INK, 700)
    return w, h, s


def iso_rules():
    w, h = 1200, 520
    s = header("ISOLATION TRACK", "One checkpoint, nothing else from the challenge",
               "Each student is attributed alone. No base model, no other student, no family tree, no file hashes.", w)
    s += box(470, 210, 260, 200, stroke=BLUE)
    s += grid(500, 238, 6, 4, 34, lambda r, c: SOFT if (r + c) % 3 else LINE)
    s += t(600, 392, "the one student", 17, BLUE, 700, "middle")
    s += t(48, 196, "ALLOWED", 15, GREEN, 700)
    for i, a in enumerate(["teacher text sampled through the API (240 prompts)", "10 unrelated public models as references",
                           "models derived from the student itself", "(adapter fine-tunes, restored storage grid)",
                           "constants tuned on the 9 public students"]):
        s += t(48, 232 + i * 30, a, 15, INK if not a.startswith("(") else MUTED)
        if not a.startswith("("):
            s += f'<circle cx="38" cy="{227 + i * 30}" r="4" fill="{GREEN}"/>'
    s += line(420, 310, 462, 310, GREEN, 2.5)
    s += t(1152, 196, "NOT ALLOWED", 15, RED, 700, "end")
    for i, a in enumerate(["its base model", "any other student (weights or outputs)", "family trees", "file hashes"]):
        y = 232 + i * 30
        s += t(1152, y, a, 15, INK, 400, "end")
        s += f'<line x1="1160" y1="{y - 9}" x2="1170" y2="{y + 1}" stroke="{RED}" stroke-width="2"/><line x1="1170" y1="{y - 9}" x2="1160" y2="{y + 1}" stroke="{RED}" stroke-width="2"/>'
    s += f'<line x1="740" y1="310" x2="790" y2="310" stroke="{RED}" stroke-width="2.5" stroke-dasharray="5 5"/>'
    s += t(600, 480, "Output per student: probability for each of 32 (capability, teacher) cells.", 15, MUTED, 400, "middle")
    return w, h, s


def iso_score():
    w, h = 1200, 700
    s = header("RESULT", "Isolation entry: 96.81 private, 98.75 public (official)",
               "Scored by the hackathon server (entry cacf60ac, 02:04 UTC). 50 = empty answer, 100 = every cell right.", w)
    steps = [("Empty answer", 50.0, MUTED), ("Prior from public keys only", 66.9, MUTED), ("Style of own samples", 71.2, MUTED),
             ("Entry 1 (official, 23:57 UTC)", 91.93, AMBER), ("+ capability sets, closure", 93.61, AMBER),
             ("+ ' solve' continuation test", 96.77, AMBER), ("Final official entry (+ token amounts)", 96.81, BLUE)]
    x0, x1 = 470, 1000
    px = lambda v: x0 + (v - 50) / 50 * (x1 - x0)
    for i, (lbl, v, col) in enumerate(steps):
        y = 186 + i * 46
        s += t(48, y + 16, lbl, 16, INK, 700 if col == BLUE else 400)
        s += f'<rect x="{x0}" y="{y}" width="{px(v) - x0:.1f}" height="24" rx="6" fill="{col}"/>'
        s += t(px(v) + 10, y + 18, f"{v:g}", 16, INK, 700)
    s += t(x0, 186 + len(steps) * 46 + 4, "private score", 13, MUTED)
    y = 186 + len(steps) * 46 + 40
    s += f'<line x1="48" y1="{y - 14}" x2="{w - 48}" y2="{y - 14}" stroke="{LINE}" stroke-width="1.5"/>'
    fams = [("Apertus", 95.77), ("Gemma-12B", 93.67), ("Gemma-31B", 99.11), ("Llama-70B", 99.67), ("gpt-oss", 98.72)]
    s += t(48, y + 18, "Private, by family", 16, INK, 700) + t(48, y + 40, "(offline, before token amounts)", 13, MUTED)
    for i, (f, v) in enumerate(fams):
        x = 250 + i * 180
        s += t(x, y + 18, f, 15, MUTED) + t(x, y + 44, f"{v:.2f}", 20, BLUE, 700)
    s += t(48, y + 96, "Private teachers: 90 found, 0 false, 0 missed.   Public with each family held out: 97.26.",
           16, INK, 700)
    return w, h, s


def iso_pipeline():
    w, h = 1200, 560
    s = header("METHOD", "Five stages, the same for every student",
               "Every constant is in one file: 41 constants, 24 set on public students or a priori, 17 set with private scores in view.", w)
    stages = [("S1 BITS", "stored weights", ["untouched or trained", "stage count from", "rounding marks", "gpt-oss: restored copy"]),
              ("S2 VOICE", "own samples", ["style classifier:", "visible teacher", "self-naming:", "'I am Inkling'"]),
              ("S3 SURPRISE", "own log-probs", ["teacher text vs 10", "unrelated models", "teacher-unique", "continuations"]),
              ("S4 SUBJECT", "self fine-tune", ["adapter gain per", "capability vs", "unrelated models"]),
              ("S5 ASSEMBLY", "one rule", ["gates from S1", "hidden teachers", "only where S1 sees", "an earlier stage"])]
    bw, gap = 196, 30
    for i, (a, b, lines) in enumerate(stages):
        x = 48 + i * (bw + gap)
        col = BLUE if i < 4 else AMBER
        s += box(x, 190, bw, 300, stroke=col)
        s += t(x + 18, 224, a, 16, col, 700) + t(x + 18, 250, b, 15, MUTED)
        s += f'<line x1="{x + 18}" y1="266" x2="{x + bw - 18}" y2="266" stroke="{LINE}"/>'
        for j, ln in enumerate(lines):
            s += t(x + 18, 298 + j * 26, ln, 15)
        if i < 4:
            s += line(x + bw + 2, 340, x + bw + gap - 4, 340)
    s += t(600, 530, "Output: probability per (capability, teacher) cell, then the expected-score-maximising answer.", 15, MUTED, 400, "middle")
    return w, h, s


def iso_signals():
    w, h = 1200, 700
    s = header("WHAT ONE CHECKPOINT REVEALS", "Four things a single checkpoint gives away",
               "Each read from the one student plus teacher text or unrelated public models.", w)
    pan = [(48, 172), (612, 172), (48, 412), (612, 412)]
    for (x, y) in pan:
        s += box(x, y, 540, 220, stroke=LINE)
    # 1 storage grid
    x, y = pan[0]
    s += t(x + 24, y + 34, "Storage grid survives fine-tuning", 17, INK, 700) + t(x + 24, y + 58, "gpt-oss 4-bit expert grid, public students", 15, MUTED)
    s += t(x + 24, y + 108, "1,086,926 of 1,086,928", 26, BLUE, 700)
    s += t(x + 24, y + 136, "held-out base values restored exactly from the student", 15)
    s += t(x + 24, y + 176, "Llama-70B: erosion of the vendor's rounding comb", 15)
    s += t(x + 24, y + 198, "gives a certified stage count (public file: 3 stages)", 15)
    # 2 self-naming
    x, y = pan[1]
    s += t(x + 24, y + 34, "The student still says hidden teachers' names", 17, INK, 700)
    s += t(x + 24, y + 58, "P(name) after 'I am' / 'I was created by'; private students", 15, MUTED)
    for i, (nm, k, n) in enumerate([("Inkling", 12, 12), ("Muse", 9, 9), ("Mistral Large", 15, 20)]):
        yy = y + 92 + i * 38
        s += t(x + 24, yy + 16, nm, 15) + f'<rect x="{x + 170}" y="{yy}" width="260" height="22" rx="11" fill="{SOFT}"/>'
        s += f'<rect x="{x + 170}" y="{yy}" width="{260 * k / n:.1f}" height="22" rx="11" fill="{BLUE}"/>' + t(x + 444, yy + 17, f"{k} / {n}", 16, INK, 700)
    s += t(x + 24, y + 206, "0 false calls", 15, INK, 700)
    # 3 fork
    x, y = pan[2]
    s += t(x + 24, y + 34, "A teacher-unique continuation", 17, INK, 700)
    s += t(x + 24, y + 58, "log P(' solve' | reasoning starts 'We need'), 25 math prompts", 15, MUTED)
    vals_in = [-0.59, -0.39, -0.34]; vals_out = [-4.20, -8.05, -10.82, -20.47, -24.24]
    ax0, ax1, ay = x + 40, x + 500, y + 130
    pv = lambda v: ax0 + (v + 26) / 26 * (ax1 - ax0)
    s += f'<line x1="{ax0}" y1="{ay}" x2="{ax1}" y2="{ay}" stroke="{INK}"/>'
    for v in (-25, -20, -15, -10, -5, 0):
        s += t(pv(v), ay + 22, str(v), 13, MUTED, 400, "middle")
    s += f'<line x1="{pv(-2.4):.1f}" y1="{ay - 40}" x2="{pv(-2.4):.1f}" y2="{ay + 8}" stroke="{AMBER}" stroke-width="2" stroke-dasharray="4 4"/>'
    s += t(pv(-2.4) - 6, ay - 44, "cut −2.40", 13, AMBER, 700, "end")
    for v in vals_out:
        s += f'<circle cx="{pv(v):.1f}" cy="{ay - 12}" r="7" fill="white" stroke="{INK}" stroke-width="2"/>'
    for v in vals_in:
        s += f'<circle cx="{pv(v):.1f}" cy="{ay - 12}" r="7" fill="{BLUE}"/>'
    s += t(x + 24, y + 186, "Public: filled = beam on math in key. Private at the cut:", 14, MUTED)
    s += t(x + 24, y + 206, "13 called, 0 false, 0 missed, 19 correctly not called", 15, INK, 700)
    # 4 self fine-tune
    x, y = pan[3]
    s += t(x + 24, y + 34, "What the student can still learn", 17, INK, 700)
    s += t(x + 24, y + 58, "held-out gain of small adapters trained on the student,", 15, MUTED)
    s += t(x + 24, y + 78, "minus the same gain on unrelated public models", 15, MUTED)
    s += t(x + 24, y + 124, "Names the visible teacher's capability:", 15)
    s += t(x + 24, y + 154, "z 2.6 and 3.6 on 2 of 2 public students", 18, BLUE, 700)
    s += t(x + 24, y + 196, "Removing it costs 1.7 private points", 15, INK, 700)
    s += t(48, 664, "Also in the weights alone: the embedding row of the token ' Ink' (Inkling) has lost its rounding pattern in 3 of 3 "
           "Llama-70B files trained on Inkling text", 14, INK, 700)
    s += t(48, 686, "(this row −0.07, never-moved rows +0.49; p 0.0009 to 0.0018 against matched rows). One training chain, so one independent event.", 14, MUTED)
    return w, h, s


def iso_ablation():
    w, h = 1200, 560
    s = header("ABLATION", "Every stage earns its place: points lost without it",
               "Remove one stage, re-tune the public constants, score once. Pipeline before token amounts: 96.77 private, 97.26 public (family held out).", w)
    rows = [("S3 Surprise (panel, forks)", 83.63, 75.53), ("S2 Voice (style, names)", 93.49, 95.01),
            ("' solve' continuation test", 93.61, 95.16), ("S1 Bits (weights)", 93.84, 88.13),
            ("Self fine-tune (S4)", 95.06, 96.42), ("Self-naming only", 95.14, 96.36)]
    full_p, full_f = 96.77, 97.26
    x0, sc = 520, 22
    s += t(x0, 180, "points lost", 14, MUTED)
    for i, (lbl, p, f) in enumerate(rows):
        y = 206 + i * 52
        s += t(48, y + 20, "without " + lbl, 16)
        dp, df = full_p - p, full_f - f
        s += f'<rect x="{x0}" y="{y}" width="{dp * sc:.1f}" height="18" rx="4" fill="{BLUE}"/>' + t(x0 + dp * sc + 8, y + 15, f"−{dp:.2f}", 14, INK, 700)
        s += f'<rect x="{x0}" y="{y + 22}" width="{df * sc:.1f}" height="14" rx="4" fill="{AMBER}"/>' + t(x0 + df * sc + 8, y + 35, f"−{df:.2f}", 13, MUTED)
    s += f'<rect x="48" y="524" width="14" height="14" fill="{BLUE}"/>' + t(68, 536, "private", 14)
    s += f'<rect x="160" y="524" width="14" height="14" fill="{AMBER}"/>' + t(180, 536, "public, family held out", 14)
    return w, h, s


def iso_holdout():
    w, h = 1200, 660
    s = header("NO TUNING ON THE TEST", "Frozen rule holds on 8 unseen checkpoints: 92.49 vs 91.57",
               "Gemma-12B checkpoints outside the challenge that no isolation agent had used. No tuning, no inspection before the run.", w)
    # timeline
    ev = [("23:47 UTC", "rule frozen:", "code + constants"), ("23:48 UTC", "8 held-out checkpoints", "run once"),
          ("00:35 UTC", "scored against", "reference-tree truth")]
    for i, (tm, a, b) in enumerate(ev):
        x = 48 + i * 300
        s += box(x, 172, 260, 92, stroke=BLUE if i == 0 else LINE)
        s += t(x + 18, 200, tm, 14, BLUE, 700) + t(x + 18, 226, a, 15, INK, 700) + t(x + 18, 248, b, 15)
        if i < 2:
            s += line(x + 262, 218, x + 296, 218)
    s += box(948, 172, 204, 92, stroke=GREEN)
    s += t(966, 200, "TEACHERS", 14, GREEN, 700) + t(966, 230, "21 of 24 found", 16, INK, 700) + t(966, 252, "0 false; 3 missed (Beam)", 14)
    s += t(48, 300, "score", 13, MUTED)
    # bars
    ids = ["a94957", "9082a3", "b46506", "cb47cd", "1b0600", "7a7632", "ab8c9a", "910f15"]
    vals = [93.4, 94.3, 96.1, 94.2, 92.3, 91.2, 84.5, 93.9]
    x0, y0, bw, sc, lo = 120, 560, 110, 12, 80
    for v in (80, 85, 90, 95, 100):
        yy = y0 - (v - lo) * sc
        s += f'<line x1="{x0 - 10}" y1="{yy}" x2="{x0 + 8 * bw}" y2="{yy}" stroke="{SOFT}"/>' + t(x0 - 16, yy + 5, str(v), 13, MUTED, 400, "end")
    for i, (n, v) in enumerate(zip(ids, vals)):
        x = x0 + i * bw + 15
        s += f'<rect x="{x}" y="{y0 - (v - lo) * sc:.1f}" width="{bw - 30}" height="{(v - lo) * sc:.1f}" fill="{BLUE}"/>'
        s += t(x + (bw - 30) / 2, y0 - 12, f"{v:g}", 14, "white", 700, "middle")
        s += t(x + (bw - 30) / 2, y0 + 20, n, 13, MUTED, 400, "middle")
    for v, col, lbl in [(92.49, AMBER, "held-out mean 92.49"), (91.57, MUTED, "same rule on the scored students they lead to: 91.57")]:
        yy = y0 - (v - lo) * sc
        s += f'<line x1="{x0}" y1="{yy:.1f}" x2="{x0 + 8 * bw}" y2="{yy:.1f}" stroke="{col}" stroke-width="2" stroke-dasharray="6 4"/>'
    s += t(x0 + 8 * bw + 12, y0 - (92.49 - lo) * sc - 6, "held-out 92.49", 14, AMBER, 700)
    s += t(x0 + 8 * bw + 12, y0 - (91.57 - lo) * sc + 16, "challenge 91.57", 14, MUTED, 700)
    s += t(48, 616, "Held-out mean (92.49) matches the same rule on the challenge students those checkpoints lead to (91.57). "
           "With the 'solve' test: 94.84.", 14, INK)
    s += t(48, 640, "Limit: the 8 are mid-run saves from the same family as scored students; truth comes from our reference tree.", 14, MUTED)
    return w, h, s


def _summary(step, title, sub, tiles, flow_title, flow, strip_title, strip, strip_col=AMBER):
    """One-glance figure: three headline numbers, the method as a row of boxes, one strip of evidence."""
    w, h = 1200, 720
    s = header(step, title, sub, w)
    for i, (big, col, label, l1, l2) in enumerate(tiles):
        x = 48 + i * 376
        s += f'<rect x="{x}" y="168" width="352" height="176" rx="14" fill="{SOFT}"/>'
        s += f'<rect x="{x}" y="168" width="8" height="176" rx="4" fill="{col}"/>'
        s += t(x + 28, 238, big, 54, col, 700) + t(x + 28, 274, label, 17, INK, 700)
        s += t(x + 28, 302, l1, 14, MUTED) + t(x + 28, 324, l2, 14, MUTED)
    s += t(48, 386, flow_title, 14, BLUE, 700)
    n = len(flow)
    gap = 26
    bw = (1104 - gap * (n - 1)) / n
    for i, (a, l1, l2) in enumerate(flow):
        x = 48 + i * (bw + gap)
        s += box(x, 400, bw, 118, stroke=INK)
        s += f'<circle cx="{x + 26}" cy="430" r="13" fill="{BLUE}"/>' + t(x + 26, 435, str(i + 1), 14, "white", 700, "middle")
        s += t(x + 48, 436, a, 16, INK, 700) + t(x + 16, 470, l1, 14) + t(x + 16, 492, l2, 14)
        if i < n - 1:
            s += line(x + bw + 3, 459, x + bw + gap - 5, 459)
    s += f'<rect x="48" y="548" width="1104" height="140" rx="14" fill="white" stroke="{strip_col}" stroke-width="2"/>'
    s += t(72, 580, strip_title, 14, strip_col, 700)
    for i, (a, l1, l2) in enumerate(strip):
        x = 72 + i * 364
        s += t(x, 612, a, 16, INK, 700) + t(x, 640, l1, 14) + t(x, 662, l2, 14)
    return w, h, s


def fig_summary():
    return _summary(
        "SUMMARY", "Teacher, capability and training amount, read from weight files",
        "43 student checkpoints, 8 candidate teachers, 4 capabilities. The main method compares files and never runs a model.",
        [("100.0", BLUE, "official private score", "public 100.0; first submission,", "before any score feedback: 97.22"),
         ("134 / 138", BLUE, "private teacher × capability cells", "right on the first submission (97 %),", "with 0 false cells"),
         ("3.5 %", BLUE, "median error on token amount", "calibrated on the same text in", "another model (worst case 14 %)")],
        "METHOD",
        [("Subtract the base", "student minus its public", "original (bit-exact match)"),
         ("Build the family tree", "who was trained from whom,", "from distances between files"),
         ("Read each stage", "subject: vocabulary rows;", "teacher: direction; amount: size"),
         ("Inherit and submit", "published recipes pass down", "the tree to hidden students")],
        "FINEST DETAIL READ FROM THE WEIGHTS",
        [("One token", "' Ergo' row is rank 67 of 201,088", "in the stage trained on ergo text"),
         ("One optimizer step", "step ladder in Llama-70B rows:", "about 45 steps per 100 M tokens"),
         ("Across architectures", "same text reads 29.5 / 29.8 / 28.6", "in two Gemma-12B and gpt-oss")], BLUE)


def iso_summary():
    return _summary(
        "SUMMARY", "One checkpoint alone: 96.81 out of 100",
        "No base model, no other student, no family tree. Each of the 43 checkpoints is attributed by itself.",
        [("96.81", BLUE, "official private score", "scored by the server; public 98.75;", "an empty answer scores 50"),
         ("90 / 90", BLUE, "private teachers found", "0 false teachers,", "0 missed teachers"),
         ("92.49", GREEN, "on 8 never-seen checkpoints", "no drop: the same rule scores", "91.57 on challenge students")],
        "METHOD: FIVE STAGES, THE SAME FOR EVERY CHECKPOINT",
        [("Weights", "rounding marks: trained", "or not, how many stages"),
         ("Own writing", "style of its samples;", "names it gives itself"),
         ("Surprise", "teacher text against 10", "unrelated public models"),
         ("Self fine-tune", "what it can still learn,", "per capability"),
         ("One rule", "41 constants, each", "with its provenance")],
        "EVIDENCE OF GENERALISATION",
        [("Frozen before testing", "rule fixed at 23:47 UTC, then run", "once on the 8; no tuning after"),
         ("Family held out", "public 97.26 with every constant", "re-fitted without that family"),
         ("Every constant labelled", "24 public or a priori; 17 marked", "as set after private results")], GREEN)


def iso_grid():
    import json
    d = json.load(open(f"{HERE}/public_grid.json"))  # the 9 public students: our probabilities and the public answer keys
    S = d["students"]
    w, h = 1200, 640
    s = header("OUTPUT", "The answer for the 9 public students, next to the truth",
               "One grid per student: 4 capabilities by 8 teachers. Each student was attributed alone.", w)
    ab = ["La", "Be", "In", "Mu", "Er", "Ma", "L3", "Ne"]
    rl = ["R", "M", "IF", "A"]
    for k, st in enumerate(S):
        gx = 78 + (k % 5) * 222
        y0 = 236 if k < 5 else 440
        s += t(gx, y0 - 34, st["id"], 15, INK, 700) + t(gx + 62, y0 - 34, st["family"], 13, MUTED)
        for c in range(8):
            s += t(gx + c * 24 + 11, y0 - 8, ab[c], 11, MUTED, 400, "middle")
        for r in range(4):
            s += t(gx - 6, y0 + r * 24 + 16, rl[r], 12, MUTED, 400, "end")
            for c in range(8):
                x, y, p = gx + c * 24, y0 + r * 24, st["p"][r][c]
                s += f'<rect x="{x}" y="{y}" width="22" height="22" rx="3" fill="{SOFT}"/>'
                if p >= 0.02:
                    s += f'<rect x="{x}" y="{y}" width="22" height="22" rx="3" fill="{BLUE}" fill-opacity="{p:.2f}"/>'
                if st["truth"][r][c]:
                    s += f'<rect x="{x + 1.5}" y="{y + 1.5}" width="19" height="19" rx="3" fill="none" stroke="{AMBER}" stroke-width="3"/>'
    cells = [(st["truth"][r][c], st["p"][r][c]) for st in S for r in range(4) for c in range(8)]
    teach = [(any(st["truth"][r][c] for r in range(4)), max(st["p"][r][c] for r in range(4))) for st in S for c in range(8)]
    cnt = lambda rows: (sum(1 for tr, p in rows if tr and p >= 0.5), sum(1 for tr, p in rows if tr), sum(1 for tr, p in rows if not tr and p >= 0.5))
    lx = 966
    s += f'<rect x="{lx}" y="408" width="18" height="18" rx="3" fill="{BLUE}"/>' + t(lx + 28, 422, "our probability", 14)
    s += f'<rect x="{lx + 1.5}" y="437.5" width="15" height="15" rx="3" fill="none" stroke="{AMBER}" stroke-width="3"/>' + t(lx + 28, 450, "true cell (answer key)", 14)
    a, b, c = cnt(teach)
    s += t(lx, 490, f"Teachers: {a} of {b}, {c} false", 15, INK, 700)
    a, b, c = cnt(cells)
    s += t(lx, 514, f"Cells: {a} of {b}, {c} false", 15, INK, 700)
    s += t(lx, 536, "(probability 0.5 or more)", 13, MUTED)
    s += t(48, 600, "Teachers: La large, Be beam, In inkling, Mu muse, Er ergo, Ma maverick, L3 large3, Ne nemotron. "
           "Rows: reasoning, math, instruction following, agentic.", 13, MUTED)
    return w, h, s


FIGS = [("00-summary", fig_summary), ("01-puzzle", fig_puzzle), ("02-scorecard", fig_scorecard), ("03-subtract", fig_subtract),
        ("04-tree", fig_tree), ("05-clues", fig_clues), ("06-rounding", fig_rounding), ("07-amount", fig_amount),
        ("08-token-row", fig_token_row), ("09-ladder", fig_ladder), ("10-score", fig_score),
        ("iso-00-summary", iso_summary), ("iso-01-rules", iso_rules), ("iso-02-score", iso_score), ("iso-03-holdout", iso_holdout),
        ("iso-04-pipeline", iso_pipeline), ("iso-05-signals", iso_signals), ("iso-06-ablation", iso_ablation),
        ("iso-07-grid", iso_grid)]

os.makedirs(f"{HERE}/img", exist_ok=True)
for name, fn in FIGS:
    w, h, body = fn()
    html = (f'<!doctype html><html><head><meta charset="utf-8"><style>html,body{{margin:0;background:white}}'
            f'svg{{display:block;font-family:{FONT}}}</style></head><body>'
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">'
            f'<rect width="{w}" height="{h}" fill="white"/>{DEFS}{body}</svg></body></html>')
    src = f"{HERE}/img/{name}.html"
    open(src, "w").write(html)
    subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--no-sandbox", "--hide-scrollbars",
                    "--force-device-scale-factor=2", f"--window-size={w},{h}",
                    f"--screenshot={HERE}/img/{name}.png", f"file://{src}"],
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    os.remove(src)
    print("wrote", f"img/{name}.png", w, h)
