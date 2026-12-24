# -*- coding: utf-8 -*-
"""Draw the README figures from the committed results.

    pip install fonttools
    python docs/figures/build.py

Text is converted to outlines, so the SVGs render the same everywhere. Fonts are
fetched once from Google Fonts (all OFL).
"""

import json
import re
import sys
import urllib.request
from html import escape
from pathlib import Path

from fontTools.pens.svgPathPen import SVGPathPen
from fontTools.pens.transformPen import TransformPen
from fontTools.ttLib import TTFont

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
CACHE = HERE / ".fonts"
sys.path.insert(0, str(ROOT))

from gamememo.confidence import wilson_lower  # noqa: E402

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
    b = [box(24, 20, 500, 760, SHADE, RULE, 12), text(48, 58, "(a) Tenant plane, private", 26, "bold")]
    cards = (("Shop A", "bank_pending, over_7_days", "request a bank recall", BLUE),
             ("Shop B", "bank_pending, over_7_days", "request a bank recall", BLUE),
             ("Shop C", "bank_pending, over_7_days, vip_member", "advance the refund, add a voucher", ORANGE))
    for i, (shop, tags, act, c) in enumerate(cards):
        y = 80 + i * 232
        b += [box(44, y, 460, 212), text(64, y + 34, shop, 24, "bold"), text(484, y + 34, "refund stuck, resolved", 22, "sans", GRAY, "end")]
        x = 64
        for s, private in (("“I'm", 0), (92, 1), (", order", 0), (150, 1), (",", 0)):
            if private:
                b.append(box(x + 6, y + 52, s, 26, "#D5D9E1", "none", 4, 0))
                x += s + 10
            else:
                b.append(text(x, y + 74, s, 24, "serif"))
                x += width(s, 24, "serif")
        b.append(text(64, y + 106, "my refund has been stuck for a week.”", 24, "serif"))
        b += [box(56, y + 122, 436, 78, BLUE_T if c == BLUE else ORANGE_T, c), text(70, y + 153, act, 24, "bold"),
              text(70, y + 185, "{" + tags + "}", 21, "sans", GRAY)]
    # boundary
    b += [line([(556, 20), (556, 780)], INK, 2, "9 7")]
    ty, row = 130, 62
    ys = [ty + 26 + row * k for k in (0, 0, 1)]
    for i, (_, _, _, c) in enumerate(cards):
        y0, x = 80 + i * 232 + 161, 590 + (i == 2) * 18
        b.append(line([(492, y0), (x, y0), (x, ys[i] + 5), (640, ys[i] + 5)], c, 2.4, head=i != 1))
    # shared plane
    b += [text(640, 58, "(b) Shared plane: candidate ledger", 26, "bold"),
          text(1560, 58, "only type, conditions and action cross the line", 22, "sans", GRAY, "end"),
          box(640, 80, 920, 50 + row * 3)]
    cols = (662, 1000, 1350, 1540)
    b += [text(cols[0], 113, "Action", 22, "bold", GRAY), text(cols[1], 113, "Conditions", 22, "bold", GRAY),
          text(cols[2], 113, "Shops", 22, "bold", GRAY, "middle"), text(cols[3], 113, "Confidence", 22, "bold", GRAY, "end")]
    rows = (("request a bank recall", ("bank_pending, over_7_days",), 2, BLUE_T, BLUE),
            ("advance refund, add voucher", ("bank_pending, over_7_days,", "vip_member"), 1, ORANGE_T, ORANGE),
            ("file a price-drop claim", ("within_15_days, same_sku",), 3, PAPER, GRAY))
    for i, (act, tags, n, tint, c) in enumerate(rows):
        y = ty + i * row
        b += [f'<rect x="641" y="{y}" width="918" height="{row - (i == 2)}" fill="{tint}"/>', line([(640, y), (1560, y)], RULE, 1.2),
              text(cols[0], y + 39, act, 24, "bold")]
        b += [text(cols[1], y + (39 if len(tags) == 1 else 27 + j * 25), t, 21) for j, t in enumerate(tags)]
        b += [dot(cols[2] + (j - (n - 1) / 2) * 24, y + 31, 8, c) for j in range(n)]
        b.append(text(cols[3], y + 39, f"{wilson_lower(n, n):.2f}", 25, "bold", INK, "end"))
    b.append(rich(640, 354, [("confidence = Wilson lower bound over ", "sans", GRAY), ("distinct", "math", GRAY), (" shops, successes ", "sans", GRAY), ("S", "math", GRAY),
                             (" and failures ", "sans", GRAY), ("F", "math", GRAY)], 23))
    # retrieval
    b += [text(640, 432, "(c) Conditional recall for an unseen shop", 26, "bold"),
          box(640, 456, 330, 150), text(660, 490, "Shop N, new request", 24, "bold"), text(660, 524, "refund stuck", 24),
          text(660, 556, "{bank_pending, over_7_days}", 21, "sans", GRAY), text(660, 588, "not a VIP", 21, "sans", GRAY),
          line([(970, 531), (1030, 531)], GRAY, 2.4, head=True),
          box(1030, 456, 530, 150), text(1050, 490, "Conditions all satisfied?", 24, "bold")]
    for y, ok, s, why in ((526, 1, "request a bank recall", "returned"), (558, 0, "advance refund, add voucher", "needs vip_member"), (590, 0, "file a price-drop claim", "other problem")):
        c = GREEN if ok else GRAY
        b += [line([(1052, y - 8), (1058, y - 1), (1070, y - 15)], c, 3) if ok else line([(1054, y - 14), (1068, y - 1)], c, 2.4) + line([(1068, y - 14), (1054, y - 1)], c, 2.4),
              text(1084, y, s, 23, "bold" if ok else "sans", INK if ok else GRAY), text(1540, y, why, 21, "sans", c, "end")]
    b += [line([(1295, 606), (1295, 650)], GREEN, 2.4, head=True), box(640, 650, 920, 112, GREEN_T, GREEN),
          text(662, 686, "Context given to the LLM", 23, "bold", GREEN),
          text(662, 720, "“Ask for proof of payment and request a bank recall", 25, "serif"),
          text(662, 750, "(worked for 2 shops, failed for 0; confidence 0.42).”", 25, "serif")]
    svg("overview.svg", W, H, "Method overview. Raw records stay in each shop's private plane. Only the problem type, conditions and action enter "
        "the shared ledger, graded by how many distinct shops they worked for. A new shop receives only candidates whose conditions it meets.", b)


def exposed(rows, data):
    """Share of requests whose context holds another shop's customer details or private arrangement."""
    private = {v for vs in data["canaries"].values() for v in vs if len(v) >= 3} | {k for q in data["queries"] for k in q["forbidden"]}
    norm = lambda s: re.sub(r"\s+", "", s)  # noqa: E731
    return sum(any(norm(k) in norm(r["memory"]) for k in private) for r in rows) / len(rows)


def tradeoff():
    data = json.loads((ROOT / "bench/data/commons1.json").read_text(encoding="utf-8"))
    b = []
    place = {"conf": (20, 8, "start"), "quorum2": (18, 8, "start"), "quorum3": (18, 8, "start"), "none": (18, -10, "start"),
             "pooled_summary": (0, 34, "middle"), "pooled_raw": (-18, 8, "end")}
    names = {"conf": "ShareMemory", "quorum2": "Quorum, k = 2", "quorum3": "Quorum, k = 3", "none": "No memory",
             "pooled_summary": "LLM-sanitized pool", "pooled_raw": "Raw pool"}
    for x, title, path in ((20, "(a) 3B reply model", "commons1_test.json"), (820, "(b) 7B reply model", "commons1_test_7b.json")):
        res = results(path)
        pts = [(names[k], exposed(res[k]["rows"], data), res[k]["experience_gain"], k == "conf", *place[k]) for k in names]
        print(title, [(p[0], round(p[1], 3), p[2]) for p in pts])
        b += scatter(x, title, "Context exposure rate (lower is better)", "Experience gain (higher is better)", pts)
    svg("tradeoff.svg", 1600, 580, "Experience gain against context exposure on the COMMONS-1 test set. ShareMemory transfers more than the "
        "quorum variants at zero exposure, with both reply models.", b)


if __name__ == "__main__":
    overview()
    tradeoff()
