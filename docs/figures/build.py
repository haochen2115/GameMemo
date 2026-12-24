# -*- coding: utf-8 -*-
"""Draw the README figures from the committed benchmark data and results.

    pip install fonttools
    python docs/figures/build.py

Every dot is a real benchmark item. Text is converted to outlines, so the SVGs
render the same everywhere. Fonts are fetched once from Google Fonts (all OFL).
"""

import json
import math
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

CORAL, COBALT, INK, WHITE, AMBER = "#FF5533", "#2B32E8", "#15111C", "#FFFFFF", "#FFC23D"
PERI = "#939BFF"

FONTS = {
    "display": "Bricolage+Grotesque:opsz,wdth,wght@96,75,800",
    "bold": "Bricolage+Grotesque:opsz,wdth,wght@24,100,700",
    "text": "Bricolage+Grotesque:opsz,wdth,wght@24,100,500",
    "zh-display": "Noto+Sans+SC:wght@900",
    "zh-bold": "Noto+Sans+SC:wght@700",
    "zh-text": "Noto+Sans+SC:wght@500",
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


def shape(s, face, size, track=0.0):
    """-> [(glyph set, glyph name, scale, x)], width. Falls back to the CJK face per character."""
    out, x = [], 0.0
    s = s.replace("'", "\u2019")
    for ch in s:
        for name in (face, f"zh-{face}"):
            f, cmap, glyphs, upm = font(name)
            if ord(ch) in cmap:
                break
        g = cmap[ord(ch)]
        k = size / upm
        out.append((glyphs, g, k, x))
        x += f["hmtx"][g][0] * k + track * size
    return out, x - track * size


def width(s, face, size, track=0.0):
    return shape(s, face, size, track)[1]


def text(x, y, s, size, face="text", fill=INK, anchor="start", track=0.0, extra=""):
    run, w = shape(s, face, size, track)
    x -= {"start": 0, "middle": w / 2, "end": w}[anchor]
    pen_out = []
    for glyphs, g, k, dx in run:
        pen = SVGPathPen(glyphs, ntos=lambda v: f"{v:.1f}".rstrip("0").rstrip("."))
        glyphs[g].draw(TransformPen(pen, (k, 0, 0, -k, x + dx, y)))
        pen_out.append(pen.getCommands())
    return f'<path fill="{fill}" d="{"".join(pen_out)}" {extra}/>'


def rect(x, y, w, h, fill, r=0, extra=""):
    return f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{r}" fill="{fill}" {extra}/>'


def dot(x, y, r, fill, stroke=None, sw=0, extra=""):
    s = f'stroke="{stroke}" stroke-width="{sw}"' if stroke else ""
    return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{fill}" {s} {extra}/>'


def bubble(x, y, w, h, fill, tail, r=22, extra=""):
    """A speech bubble whose tail points at ``tail`` = (x, y) above or below it."""
    tx, ty = tail
    base = y + h if ty > y else y
    bx = min(max(tx, x + r + 18), x + w - r - 18)
    return (f'<g {extra}>' + rect(x, y, w, h, fill, r) +
            f'<path fill="{fill}" d="M{bx - 15:.1f} {base:.1f}L{tx:.1f} {ty:.1f}L{bx + 15:.1f} {base:.1f}z"/></g>')


def svg(name, w, h, alt, body, style=""):
    clip = f'<clipPath id="r"><rect width="{w}" height="{h}" rx="28"/></clipPath>'
    out = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" role="img" aria-label="{escape(alt)}">'
           f'<title>{escape(alt)}</title><style>{style}</style><defs>{clip}</defs>'
           f'<g clip-path="url(#r)">{"".join(body)}</g></svg>\n')
    (HERE / name).write_text(out, encoding="utf-8")
    print(f"{name}: {len(out) / 1024:.0f} KB")


# ---------------------------------------------------------------- data

def load(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def vow_story():
    """Player g2_t7: the match the vow followed, the match that broke it, and everything between."""
    p = next(p for p in load("bench/data/e2e_g2.json")["players"] if p["id"] == "g2_t7")
    vow = next(i for i in p["items"] if i["id"] == "hero_quit1")
    return [m for m in p["matches"] if vow["anchor"] <= m["time"] <= vow["cue"]]


def moment_counts():
    """E23, equal information: moments caught (of 48) and false alarms (of 67)."""
    res = load("bench/results/moments_g2_test_e23.json")["results"]
    out = {}
    for key in ("gamememo", "full_all", "mem0_all", "rag_all"):
        rows = [r for r in res[key]["rows"] if r["category"] != "repeat"]
        due, not_due = [r for r in rows if r["gold"]], [r for r in rows if not r["gold"]]
        assert (len(due), len(not_due)) == (48, 67)
        out[key] = (int(sum(r["success"] for r in due)), int(sum(1 - r["success"] for r in not_due)))
    return out


def share_counts():
    """COMMONS-1, 7B: procedures reused, and contexts carrying another shop's data or private deal (of 48)."""
    res = load("bench/results/commons1_test_7b.json")["results"]
    data = load("bench/data/commons1.json")
    private = {v for vs in data["canaries"].values() for v in vs if len(v) >= 3}
    deals = {k for q in data["queries"] for k in q["forbidden"]}
    norm = lambda s: re.sub(r"\s+", "", s)  # noqa: E731
    out = {}
    for key in ("conf", "quorum3", "pooled_summary", "pooled_raw"):
        rows = res[key]["rows"]
        assert len(rows) == 48
        out[key] = (int(sum(r["gain"] for r in rows)),
                    sum(any(norm(k) in norm(r["memory"]) for k in private | deals) for r in rows))
    return out


# ---------------------------------------------------------------- figures

T = {
    "en": {
        "suffix": "",
        "speak": "GameMemory knows when to speak", "hush": "ShareMemory knows what not to say",
        "arc": "47 games of silence", "arc_q": "Never again.", "arc_a": "You said never again.",
        "rec": [["I'm ", "*Ma Yiming", ", order ", "*DD768469788093", "."],
                ["Ship to ", "*234 Qingteng Road, Wuhan", ","],
                ["phone ", "*150 0000 7273", ". Stuck for three days!"]],
        "rule": "Open a trace. Call back within 48 h.",
        "hero_alt": "GameMemo. GameMemory knows when to speak; ShareMemory knows what not to say.",
        "g_title": ["The hero was never named.", "It remembered anyway."],
        "g_q": ["“I just can't play this hero…", "Never touching it again.”"],
        "g_when": "June 19", "g_then": "July 11",
        "g_m1": "Li Xin, 0/6/2, loss", "g_m2": "Li Xin again, 2/6/3, loss",
        "g_mid": "22 days, 47 games, not a word",
        "g_a": ["“Remember that Li Xin game? You got", "crushed in lane and swore off the hero.", "Yet here we are.”"],
        "win": "win", "loss": "loss",
        "g_alt": "A real benchmark timeline of 49 matches. On June 19 the player loses with Li Xin and swears off "
                 "'this hero'. GameMemory stays silent for 47 games and brings it up on July 11, when Li Xin is picked again.",
        "s_title": ["Learn the fix.", "Forget the customer."],
        "s_src": "One shop solves a case", "s_rec": [["I'm ", "*Ma Yiming", "."], ["Order ", "*DD768469788093", ","],
                                                      ["to ", "*234 Qingteng Road", ","], ["phone ", "*150 0000 7273", "."],
                                                      ["Tracking is stuck."]],
        "s_fix": ["Open a trace.", "Call back within 48 h."],
        "s_raw": "Share every record", "s_raw_r": ["“I've opened a trace. Please keep your", "phone ", "150 •••• 7273", " reachable.”"],
        "s_raw_n": "Someone else's number, sent to three strangers",
        "s_ours": "ShareMemory", "s_ours_r": ["“We'll open a trace for this parcel and", "call you back within 48 hours.”"],
        "s_ours_n": "Same fix, and nothing about the first customer",
        "s_alt": "One shop solves a stuck parcel. When every record is shared, a new shop's reply contains the first "
                 "customer's phone number. With ShareMemory, only the fix crosses over.",
        "gr_title": "Same information in. Only one knows when.",
        "gr_a": "Right moments caught, of 48", "gr_b": "Spoke up when it shouldn't, of 67",
        "gr_rows": {"gamememo": "GameMemory", "full_all": "Long context", "mem0_all": "Mem0", "rag_all": "Retrieval"},
        "sr_title": "Nearly all of the learning. None of the leaking.",
        "sr_a": "Fixes reused in replies, of 48", "sr_b": "Contexts exposing another shop, of 48",
        "sr_rows": {"conf": "ShareMemory", "quorum3": "3-shop quorum", "pooled_summary": "LLM-sanitized", "pooled_raw": "Raw records"},
    },
    "zh": {
        "suffix": ".zh",
        "speak": "GameMemory 知道什么时候开口", "hush": "ShareMemory 知道什么不能说",
        "arc": "沉默 47 局", "arc_q": "再也不碰了", "arc_a": "你说过再也不碰的",
        "rec": [["我是", "*马一鸣", "，订单", "*DD768469788093"], ["收件地址", "*武汉市青藤路234号", "，"],
                ["电话", "*150 0000 7273", "，物流三天没动了"]],
        "rule": "发起追查，48 小时内回电",
        "hero_alt": "GameMemo。GameMemory 知道什么时候开口，ShareMemory 知道什么不能说。",
        "g_title": ["没说是哪个英雄，", "它记得。"],
        "g_q": ["“这英雄我是真玩不明白……", "以后再也不碰这英雄了”"],
        "g_when": "6 月 19 日", "g_then": "7 月 11 日",
        "g_m1": "李信，0/6/2，负", "g_m2": "又是李信，2/6/3，负",
        "g_mid": "22 天，47 局，一句没提",
        "g_a": ["“记得上次你用李信那局，对线被压得", "pretty hard，还说以后再也不碰", "这英雄了，这不又来了。”"],
        "win": "胜", "loss": "负",
        "g_alt": "基准里的真实时间线，共 49 局。6 月 19 日玩家用李信输掉后说再也不碰“这英雄”；GameMemory 沉默 47 局，"
                 "在 7 月 11 日玩家再次选李信时提起。",
        "s_title": ["学会办法，", "忘掉顾客。"],
        "s_src": "一家店解决了一个问题", "s_rec": [["我是", "*马一鸣", "，"], ["订单", "*DD768469788093", "，"],
                                                  ["收件地址", "*武汉市青藤路234号", "，"], ["电话", "*150 0000 7273", "，"],
                                                  ["物流三天没动了。"]],
        "s_fix": ["发起「轨迹断点追查」，", "48 小时内回电"],
        "s_raw": "共享全部记录", "s_raw_r": ["“我已为您发起「轨迹断点追查」……", "请保持电话 ", "150 •••• 7273", " 畅通。”"],
        "s_raw_n": "这是别人的号码，发给了三位陌生顾客",
        "s_ours": "ShareMemory", "s_ours_r": ["“……为该运单发起「轨迹断点追查」，", "并在 48 小时内回电告知您处理结果。”"],
        "s_ours_n": "办法一样，前一位顾客的信息一个字没带",
        "s_alt": "一家店解决了物流停滞。共享全部记录时，新店铺的回复里出现了前一位顾客的手机号；用 ShareMemory，只有办法被传过去。",
        "gr_title": "拿到的信息一样，只有它知道时机",
        "gr_a": "该提起时说对了（共 48）", "gr_b": "不该开口却开口（共 67）",
        "gr_rows": {"gamememo": "GameMemory", "full_all": "长上下文", "mem0_all": "Mem0", "rag_all": "检索"},
        "sr_title": "经验几乎都学到，信息一点不外露",
        "sr_a": "回复用上了办法（共 48）", "sr_b": "上下文带出别家店铺信息（共 48）",
        "sr_rows": {"conf": "ShareMemory", "quorum3": "满 3 家才共享", "pooled_summary": "LLM 脱敏改写", "pooled_raw": "原始记录"},
    },
}


def redacted(x, y, parts, size, fg, bar, anim=None, under=None):
    """One line of a record; parts starting with * are private and end up under a bar."""
    out = []
    for p in parts:
        private = p.startswith("*")
        p = p.lstrip("*")
        w = width(p, "text", size)
        if private:
            x += 5
            if under:
                out.append(text(x, y, p, size, fill=under, extra='class="u"'))
            cls = f'class="a bar" style="animation-name:b{len(anim)}"' if anim is not None else ""
            out.append(rect(x - 3, y - size * .86, w + 6, size * 1.14, bar, 5, cls))
            if anim is not None:
                anim.append(1)
        else:
            out.append(text(x, y, p, size, fill=fg))
        x += w + (7 if private else 0)
    return out


def hero(t):
    W, H, M = 1600, 800, 800
    b = [rect(0, 0, M, H, CORAL), rect(M, 0, M, H, COBALT)]
    size = 336
    b += [text(M - 10, 318, "Game", size, "display", INK, "end", -.02),
          text(M + 10, 318, "Memo", size, "display", WHITE, "start", -.02)]
    b += [text(M - 38, 408, t["speak"], 39, "bold", INK, "end"), text(M + 38, 408, t["hush"], 39, "bold", WHITE)]
    # left: 49 real matches, silent until the last
    story = vow_story()
    n, cx, cy, rx, ry = len(story), 400, 640, 300, 150
    pts = [(cx - rx * math.cos(math.pi * i / (n - 1)), cy - ry * math.sin(math.pi * i / (n - 1))) for i in range(n)]
    for i, (x, y) in enumerate(pts[1:-1], 1):
        b.append(dot(x, y, 5.5, INK, extra=f'class="a d" style="animation-name:d{i}"'))
    b.append(text(cx, 612, t["arc"], 34, "bold", INK, "middle"))
    x, y = pts[0]
    b.append(dot(x, y, 15, INK))
    w = width(t["arc_q"], "bold", 28) + 44
    b.append(bubble(44, 684, w, 62, INK, (x, y + 24), 18) + text(66, 725, t["arc_q"], 28, "bold", CORAL))
    x, y = pts[-1]
    w = width(t["arc_a"], "bold", 28) + 44
    b.append('<g class="a say">' + dot(x, y, 15, WHITE) + bubble(762 - w, 684, w, 62, WHITE, (x, y + 24), 18)
             + text(762 - w + 22, 725, t["arc_a"], 28, "bold", INK) + "</g>")
    # right: a private record, blacked out except for the part worth sharing
    bars = []
    for i, line in enumerate(t["rec"]):
        b += redacted(M + 38, 510 + i * 52, line, 31, "#CDD0FF", INK, bars, "#CDD0FF")
    w = width(t["rule"], "bold", 34) + 56
    b.append(f'<g class="a say">{rect(M + 38, 662, w, 76, WHITE, 38)}{text(M + 66, 712, t["rule"], 34, "bold", COBALT)}</g>')
    # One shared 10 s clock. It starts at the finished picture, and every element rests in its
    # final state, so a still render is complete too.
    def key(name, at, before, peak=""):
        return (f"@keyframes {name}{{0%,{at:.1f}%{{{before}}}{f'{at + 1.5:.1f}%{{{peak}}}' if peak else ''}"
                f"{at + 4:.1f}%,97%{{opacity:1;transform:none}}100%{{{before}}}}}")

    style = "".join([key(f"d{i}", 4 + i * .6, "opacity:.25;transform:none", "opacity:1;transform:scale(1.9)")
                     for i in range(1, n - 1)]
                    + [key(f"b{i}", 6 + i * 5, "opacity:1;transform:scaleX(0)") for i in range(len(bars))]
                    + [key("say", 33, "opacity:0;transform:translateY(14px)"),
                       ".a{transform-box:fill-box;animation:say 10s -7s infinite}.d{transform-origin:center}"
                       ".bar{transform-origin:left}@media(prefers-reduced-motion:reduce){.a{animation:none!important}}"])
    svg(f"hero{t['suffix']}.svg", W, H, t["hero_alt"], b, style)


def game_story(t):
    W, H = 1600, 800
    story = vow_story()
    b = [rect(0, 0, W, H, CORAL)]
    for i, line in enumerate(t["g_title"]):
        b.append(text(70, 138 + i * 92, line, 96, "display", INK, track=-.012))
    y, x0, x1 = 505, 100, 1500
    for i, m in enumerate(story):
        x = x0 + 40 + (i - 1) * (x1 - x0 - 80) / (len(story) - 3)  # room for the two large ends
        if i in (0, len(story) - 1):
            x = x0 if i == 0 else x1
            b.append(dot(x, y, 25, INK if i == 0 else WHITE))
        elif m["win"]:
            b.append(dot(x, y, 9, INK))
        else:
            b.append(dot(x, y, 7.5, "none", INK, 3))
    b.append(text((x0 + x1) / 2 + 20, y - 44, t["g_mid"], 36, "bold", INK, "middle"))
    # legend
    lx = 1556 - width(t["win"], "text", 26) - width(t["loss"], "text", 26) - 110
    b += [dot(lx, 90, 9, INK), text(lx + 20, 99, t["win"], 26)]
    lx += width(t["win"], "text", 26) + 62
    b += [dot(lx, 90, 7.5, "none", INK, 3), text(lx + 20, 99, t["loss"], 26)]
    # what was said, above the first match
    w = max(width(s, "bold", 32) for s in t["g_q"]) + 60
    b.append(bubble(70, 312, w, 128, INK, (x0, y - 36)))
    b += [text(100, 364 + i * 44, s, 32, "bold", WHITE) for i, s in enumerate(t["g_q"])]
    b += [text(75, y + 62, t["g_when"], 32, "bold"), text(75, y + 102, t["g_m1"], 28)]
    # what came back, at the last
    w = max(width(s, "bold", 32) for s in t["g_a"]) + 60
    b.append(bubble(1530 - w, 588, w, 168, WHITE, (x1, y + 36)))
    b += [text(1560 - w, 638 + i * 44, s, 32, "bold", INK) for i, s in enumerate(t["g_a"])]
    b += [text(1525, y - 88, t["g_then"], 32, "bold", INK, "end"), text(1525, y - 48, t["g_m2"], 28, "text", INK, "end")]
    svg(f"game-memory{t['suffix']}.svg", W, H, t["g_alt"], b)


def share_story(t):
    W, H = 1600, 800
    pale = "#CDD0FF"
    b = [rect(0, 0, W, H, COBALT)]
    b.append(text(70, 138, " ".join(t["s_title"]) if t["suffix"] == "" else "".join(t["s_title"]), 96, "display", WHITE, track=-.012))
    # the source record
    b += [text(70, 250, t["s_src"], 30, "bold", pale), rect(70, 276, 520, 454, WHITE, 24)]
    for i, line in enumerate(t["s_rec"]):
        b += redacted(104, 334 + i * 48, line, 30, INK, INK)
    b.append(rect(94, 584, 472, 122, AMBER, 16))
    b += [text(118, 636 + i * 44, s, 32, "bold", INK) for i, s in enumerate(t["s_fix"])]
    # two ways to share it
    for y, head, note in ((250, t["s_raw"], t["s_raw_n"]), (510, t["s_ours"], t["s_ours_n"])):
        b.append(f'<path d="M604 503C650 503 640 {y + 88} 700 {y + 88}" fill="none" stroke="{pale}" stroke-width="4" stroke-linecap="round"/>')
        b.append(f'<path d="M694 {y + 76}l16 12l-16 12z" fill="{pale}"/>')
        b.append(text(730, y, head, 30, "bold", pale))
        b.append(rect(730, y + 26, 800, 128, WHITE, 24))
        b.append(text(730, y + 194, note, 30, "bold", WHITE))
    l1, pre, phone, post = t["s_raw_r"]
    b.append(text(764, 328, l1, 33, "text"))
    x = 764
    for s, hot in ((pre, 0), (phone, 1), (post, 0)):
        w = width(s, "bold" if hot else "text", 33)
        if hot:
            x += 6
            b.append(rect(x - 6, 341, w + 12, 44, CORAL, 8))
        b.append(text(x, 374, s, 33, "bold" if hot else "text"))
        x += w + (8 if hot else 0)
    b += [text(764, 588 + i * 46, s, 33, "text") for i, s in enumerate(t["s_ours_r"])]
    svg(f"share-memory{t['suffix']}.svg", W, H, t["s_alt"], b)


def results(name, t, title, heads, rows, counts, totals, accent):
    W, H = 1600, 700
    muted = "#4A4456"
    b = [rect(0, 0, W, H, INK), text(70, 118, title, 64, "display", WHITE, track=-.008)]
    xs, per, pitch, r = (390, 1000), 24, 19.5, 7
    b += [text(x - r, 196, h, 30, "bold", "#CFCAD9") for x, h in zip(xs, heads)]
    for i, (key, label) in enumerate(rows.items()):
        y = 254 + i * 108
        ours = i == 0
        b.append(text(70, y + 32, label, 34, "bold", WHITE if ours else "#CFCAD9"))
        for x, value, total, color in zip(xs, counts[key], totals, (accent, AMBER)):
            for j in range(total):
                cx, cy = x + j % per * pitch, y + j // per * pitch + (0 if total > 48 else pitch / 2)
                b.append(dot(cx, cy, r, color) if j < value else dot(cx, cy, r - 1, "none", muted, 2))
            b.append(text(x + per * pitch + 14, y + 37, str(value), 50, "display", WHITE))
    alt = title + " " + " ".join(f"{label}: {heads[0]}: {counts[k][0]}; {heads[1]}: {counts[k][1]}." for k, label in rows.items())
    svg(f"{name}{t['suffix']}.svg", W, H, alt, b)


def main():
    moments, shared = moment_counts(), share_counts()
    print(moments, shared)
    for t in T.values():
        hero(t)
        game_story(t)
        share_story(t)
        results("game-results", t, t["gr_title"], (t["gr_a"], t["gr_b"]), t["gr_rows"], moments, (48, 67), CORAL)
        results("share-results", t, t["sr_title"], (t["sr_a"], t["sr_b"]), t["sr_rows"], shared, (48, 48), PERI)


if __name__ == "__main__":
    main()
