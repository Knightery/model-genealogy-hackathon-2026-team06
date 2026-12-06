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
               "Counted against the answer key that scored 100. Every row is read from checkpoint files only.", w)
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


FIGS = [("01-puzzle", fig_puzzle), ("02-scorecard", fig_scorecard), ("03-subtract", fig_subtract),
        ("04-tree", fig_tree), ("05-clues", fig_clues), ("06-rounding", fig_rounding), ("07-amount", fig_amount),
        ("08-token-row", fig_token_row), ("09-ladder", fig_ladder), ("10-score", fig_score)]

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
