# -*- coding: utf-8 -*-
"""Draw the README figures from the committed results.

    pip install fonttools
    python docs/figures/build.py

Text is converted to outlines, so the SVGs render the same everywhere. Fonts are
fetched once from Google Fonts (all OFL).
"""

import json
import re
import urllib.request
from html import escape
from pathlib import Path

from fontTools.pens.svgPathPen import SVGPathPen
from fontTools.pens.transformPen import TransformPen
from fontTools.ttLib import TTFont

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
CACHE = HERE / ".fonts"

INK, GRAY, RULE, PAPER = "#1F2430", "#667085", "#C9CED8", "#FFFFFF"
BLUE, BLUE_T = "#2F66A9", "#E8F0F9"
ORANGE, ORANGE_T = "#C8631B", "#FCEFE3"
GREEN, GREEN_T = "#2B7F5C", "#E5F3EC"
SHADE = "#F5F6F8"

FONTS = {
    "sans": "Source+Sans+3:wght@400",
    "bold": "Source+Sans+3:wght@600",
    "serif": "STIX+Two+Text:wght@400",
    "math": "STIX+Two+Text:ital,wght@1,400",
}
_loaded = {}


def font(name):
    if name not in _loaded:
        path = CACHE / f"{name}.ttf"
        if not path.exists():
            CACHE.mkdir(exist_ok=True)
            # an old user agent makes Google Fonts answer with one complete TTF
            req = urllib.request.Request(f"https://fonts.googleapis.com/css2?family={FONTS[name]}",
                                         headers={"User-Agent": "Mozilla/4.0"})
            css = urllib.request.urlopen(req).read().decode()
            path.write_bytes(urllib.request.urlopen(re.search(r"https://[^)]+", css).group()).read())
        f = TTFont(path)
        _loaded[name] = (f, f.getBestCmap(), f.getGlyphSet(), f["head"].unitsPerEm)
    return _loaded[name]


def width(s, size, face="sans"):
    f, cmap, _, upm = font(face)
    return sum(f["hmtx"][cmap[ord(c)]][0] for c in s) * size / upm


def text(x, y, s, size=24, face="sans", fill=INK, anchor="start"):
    f, cmap, glyphs, upm = font(face)
    x -= {"start": 0, "middle": .5, "end": 1}[anchor] * width(s, size, face)
    k, out = size / upm, []
    for c in s:
        pen = SVGPathPen(glyphs, ntos=lambda v: f"{v:.1f}".rstrip("0").rstrip("."))
        glyphs[cmap[ord(c)]].draw(TransformPen(pen, (k, 0, 0, -k, x, y)))
        out.append(pen.getCommands())
        x += f["hmtx"][cmap[ord(c)]][0] * k
    return f'<path fill="{fill}" d="{"".join(out)}"/>'


def rich(x, y, parts, size=24, anchor="start"):
    """Runs of (string, face, colour); a leading _ in the string sets a subscript."""
    def w(s, face):
        return width(s.lstrip("_"), size * (.68 if s[0] == "_" else 1), face)
    x -= {"start": 0, "middle": .5, "end": 1}[anchor] * sum(w(s, f) for s, f, _ in parts)
    out = []
    for s, face, fill in parts:
        sub = s[0] == "_"
        out.append(text(x, y + (size * .2 if sub else 0), s.lstrip("_"), size * (.68 if sub else 1), face, fill))
        x += w(s, face)
    return "".join(out)


def box(x, y, w, h, fill=PAPER, stroke=RULE, r=8, sw=1.6, dash=""):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"{d}/>'


def line(points, color=GRAY, sw=2, dash="", head=False):
    """A polyline, with an arrowhead on its last segment if ``head``."""
    out, pts = "", list(points)
    if head:
        (x0, y0), (x1, y1) = pts[-2:]
        n = max(abs(x1 - x0), abs(y1 - y0))
        ux, uy = (x1 - x0) / n, (y1 - y0) / n
        bx, by = x1 - 13 * ux, y1 - 13 * uy
        out = f'<path d="M{x1} {y1}L{bx - 6 * uy:.1f} {by + 6 * ux:.1f}L{bx + 6 * uy:.1f} {by - 6 * ux:.1f}z" fill="{color}"/>'
        pts[-1] = (bx, by)
    d = f' stroke-dasharray="{dash}"' if dash else ""
    path = "L".join(f"{x:.1f} {y:.1f}" for x, y in pts)
    return f'<path d="M{path}" fill="none" stroke="{color}" stroke-width="{sw}" stroke-linejoin="round"{d}/>' + out


def dot(x, y, r, fill, stroke="none", sw=0):
    return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>'


def step(x, y, n, color):
    return dot(x, y, 15, color) + text(x, y + 7, str(n), 21, "bold", PAPER, "middle")


def svg(name, w, h, alt, body):
    out = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" role="img" aria-label="{escape(alt)}">'
           f'<title>{escape(alt)}</title><rect width="{w}" height="{h}" rx="10" fill="{PAPER}"/>{"".join(body)}</svg>\n')
    (HERE / name).write_text(out, encoding="utf-8")
    print(f"{name}: {len(out) / 1024:.0f} KB")


def results(path):
    return json.loads((ROOT / "bench/results" / path).read_text(encoding="utf-8"))["results"]


def scatter(x, title, xlabel, ylabel, points):
    """One panel. ``points``: (label, x, y, is_ours, dx, dy, anchor)."""
    L, T, W, H = x + 96, 84, 600, 400
    b = [text(L + W / 2, 48, title, 26, "bold", INK, "middle")]
    for i in range(6):
        v = i / 5
        gx, gy = L + v * W, T + H - v * H
        b += [line([(L, gy), (L + W, gy)], "#E6E8ED", 1.2), text(L - 14, gy + 8, f"{v:.1f}", 22, "sans", GRAY, "end"),
              text(gx, T + H + 32, f"{v:.1f}", 22, "sans", GRAY, "middle")]
    b += [line([(L, T), (L, T + H), (L + W, T + H)], GRAY, 1.6),
          text(L + W / 2, T + H + 72, xlabel, 24, "sans", INK, "middle"),
          f'<g transform="translate({x + 26} {T + H / 2}) rotate(-90)">{text(0, 0, ylabel, 24, "sans", INK, "middle")}</g>']
    for label, px, py, ours, dx, dy, anchor in points:
        cx, cy = L + px * W, T + H - py * H
        b += [dot(cx, cy, 10 if ours else 8, ORANGE if ours else BLUE, PAPER, 2),
              text(cx + dx, cy + dy, label, 23, "bold" if ours else "sans", INK, anchor)]
    return b


def overview():
    W, H = 1600, 800
    b = []
    ya, ye = 40, 262
    # (a) dialogue
    b += [rich(40, ya + 22, [("(a) Dialogue stream ", "bold", INK), ("D", "math", INK)], 26),
          box(290, 84, 460, 100, BLUE_T, BLUE),
          text(312, 124, "“I just can't play this hero.", 25, "serif"),
          text(312, 158, "I'm never touching it again.”", 25, "serif"),
          rich(764, 122, [("u", "math", INK), (", said on Jun 19, 22:22", "sans", GRAY)], 22),
          text(764, 152, "the hero is not named", 22, "sans", GRAY)]
    # reply
    b += [box(1010, 60, 550, 124, GREEN_T, GREEN),
          text(1032, 94, "Reply: the LLM only chooses the words", 23, "bold", GREEN),
          text(1032, 130, "“Remember that Li Xin game? You got crushed", 25, "serif"),
          text(1032, 162, "in lane and swore off the hero. Yet here we are.”", 25, "serif")]
    # (b) events
    y = ye + 82
    b += [rich(40, ye + 14, [("(b) Event stream ", "bold", INK), ("E", "math", INK), (" = ", "serif", INK), ("φ", "math", INK),
                            ("(", "serif", INK), ("M", "math", INK), (")", "serif", INK)], 26),
          line([(40, y), (1560, y)], RULE, 2.4, head=True)]
    for x, kda, when, tint, c in ((440, "0/6/2, loss", "Jun 19, 21:57", BLUE_T, BLUE), (1290, "2/6/3, loss", "Jul 11, 21:19", ORANGE_T, ORANGE)):
        b += [box(x - 80, y - 42, 160, 84, tint, c), text(x, y - 7, "Li Xin", 26, "bold", INK, "middle"),
              text(x, y + 23, kda, 22, "sans", INK, "middle"), text(x, y + 68, when, 21, "sans", GRAY, "middle")]
    story = vow_story()
    for i, m in enumerate(story[1:-1]):
        b.append(dot(552 + i * (630 / 46), y, 5.5, GRAY if m["win"] else PAPER, GRAY, 2))
    b.append(rich(867, y + 46, [("47 matches with ", "sans", GRAY), ("κ", "math", GRAY), ("_u", "math", GRAY), ("(", "serif", GRAY),
                                ("m", "math", GRAY), (") = 0: stay silent, no LLM call", "sans", GRAY)], 23, "middle"))
    # (c) index
    top, row = 502, 56
    b += [text(40, top + 2, "(c) Intention index", 26, "bold"), box(40, top + 22, 1000, 44 + row * 4, PAPER, RULE)]
    cols = (62, 170, 470)
    hy = top + 52
    b += [text(cols[0], hy, "Cue", 22, "bold", GRAY),
          rich(cols[1], hy, [("Predicate ", "bold", GRAY), ("κ", "math", GRAY), ("_u", "math", GRAY), ("(", "serif", GRAY), ("m", "math", GRAY), (")", "serif", GRAY)], 22),
          text(cols[2], hy, "Verbatim record (translated)", 22, "bold", GRAY)]
    rows = (("hero", "hero = Li Xin", "“I'm never touching it again.”"),
            ("tier", "enters Diamond", "“When I hit Diamond, I'm buying that film camera.”"),
            ("streak", "3rd ranked loss tonight", "“Three losses in one night and I log off.”"),
            ("duo", "queued with A Jie", "“Next time with A Jie, we settle lanes first.”"))
    for i, (cue, pred, said) in enumerate(rows):
        ry = top + 66 + i * row
        if i == 0:
            b.append(f'<rect x="41" y="{ry}" width="998" height="{row}" fill="{ORANGE_T}"/>')
        b += [line([(40, ry), (1040, ry)], RULE, 1.2), text(cols[0], ry + 36, cue, 24), text(cols[1], ry + 36, pred, 24, "bold" if i == 0 else "sans"),
              text(cols[2], ry + 36, said, 24, "serif")]
    # record
    b += [box(1120, 628, 440, 164, SHADE, RULE), text(1142, 664, "System of record", 25, "bold"),
          text(1142, 698, "rank, season peak, hero win rates,", 23), text(1142, 726, "streaks: computed, never extracted", 23),
          text(1142, 768, "answers state questions", 23, "sans", GRAY),
          line([(1500, y + 2), (1500, 628)], GRAY, 2, head=True)]
    # steps
    b += [line([(440, 184), (440, y - 42)], BLUE, 2.4, head=True), step(440, 224, 1, BLUE), text(466, 220, "anchor", 23, "bold", BLUE),
          text(466, 246, "“this hero” = Li Xin", 22, "sans", INK),
          line([(360, y), (340, y), (340, top + 66)], BLUE, 2.4, head=True),
          step(340, 460, 2, BLUE), text(366, 467, "compile the intention into a predicate", 23, "bold", BLUE)]
    ry = top + 66 + row / 2
    b += [line([(1290, y + 80), (1290, ry), (1040, ry)], ORANGE, 2.4, head=True), step(1290, 474, 3, ORANGE),
          text(1264, 482, "trigger: first match", 23, "bold", ORANGE, "end"),
          rich(1264, 512, [("with ", "bold", ORANGE), ("κ", "math", ORANGE), ("_u", "math", ORANGE), ("(", "serif", ORANGE), ("m", "math", ORANGE), (") = 1", "serif", ORANGE)], 23, "end"),
          line([(1290, y - 42), (1290, 184)], GREEN, 2.4, head=True), step(1290, 240, 4, GREEN), text(1316, 247, "recall", 23, "bold", GREEN)]
    svg("overview.svg", W, H, "Method overview. An utterance is anchored to the match it followed, its intention is compiled into a predicate "
        "over matches, and the first later match that satisfies the predicate triggers recall.", b)


def tradeoff():
    a, c = results("moments_g2_test_e23.json"), results("moments_g2_test_7b.json")
    p = lambda r, k: (1 - r[k]["quiet"], r[k]["recall"])  # noqa: E731
    b = scatter(20, "(a) Equal information, 3B reply model", "False alarm rate (lower is better)", "Recall (higher is better)", [
        ("GameMemory", *p(a, "gamememo"), True, 20, 8, "start"), ("Long context", *p(a, "full_all"), False, 16, -10, "start"),
        ("Mem0", *p(a, "mem0_all"), False, 16, -10, "start"), ("Retrieval", *p(a, "rag_all"), False, 0, -18, "middle")])
    b += scatter(820, "(b) Baselines see dialogue only, 7B reply model", "False alarm rate (lower is better)", "Recall (higher is better)", [
        ("GameMemory", *p(c, "gamememo"), True, 20, 8, "start"), ("Long context", *p(c, "full"), False, 16, -8, "start"),
        ("Mem0", *p(c, "mem0"), False, 14, -12, "start"), ("Retrieval", *p(c, "rag"), False, -4, -18, "middle")])
    svg("tradeoff.svg", 1600, 580, "Recall against false alarm rate on the e2e_g2 test set. GameMemory has the highest recall and no false "
        "alarms with both reply models.", b)


def vow_story():
    """Player g2_t7: the match the vow followed, the match that broke it, and everything between."""
    p = next(p for p in json.loads((ROOT / "bench/data/e2e_g2.json").read_text(encoding="utf-8"))["players"] if p["id"] == "g2_t7")
    vow = next(i for i in p["items"] if i["id"] == "hero_quit1")
    return [m for m in p["matches"] if vow["anchor"] <= m["time"] <= vow["cue"]]


if __name__ == "__main__":
    overview()
    tradeoff()
