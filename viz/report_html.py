"""Build a browser page of a checkpoint report: REPORT.md + figures + key figures
from estimates.json -> results/<checkpoint>/html/ (index.html and the PNGs).

    python -m viz.report_html            # checkpoint1
    python -m http.server 8771 --bind 127.0.0.1 -d results/checkpoint1/html
"""
from __future__ import annotations

import html
import json
import re
import shutil
import sys

from orf.params import RESULTS_DIR

# figures placed right after the heading whose text starts with the key
FIGURES = {
    "1.1": [("section_side.png", "側面の断面（0°–180° と 45°–225°）。肘から手首まで217 mm")],
    "1.2": [("knock.png", "ノック1回転のボタン位置・押し棒の力・カム軸のトルク")],
    "1.6": [("reciprocation.png", "往復の周波数と振れ幅（最速と連続運転、目安は★）")],
}
LEAD_FIG = ("section_faces.png", "面1（ゼネバ機構）、リングギアの面、面2（静止とノックの瞬間）。実寸、単位 mm")


def inline(t: str) -> str:
    t = html.escape(t, quote=False)
    t = re.sub(r"\[([^\]]+)\]\((https?://[^)\s]+)\)", r'<a href="\2">\1</a>', t)
    t = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", t)
    t = re.sub(r"`([^`]+)`", r"<code>\1</code>", t)
    return t


def slug(text: str, n: int) -> str:
    m = re.match(r"(\d+(?:\.\d+)?)", text)
    return "s" + m.group(1).replace(".", "-") if m else f"s{n}"


def figure(name, cap):
    return (f'<figure><a href="{name}"><img src="{name}" alt="{html.escape(cap)}" loading="lazy"></a>'
            f"<figcaption>{html.escape(cap)}</figcaption></figure>")


def md_to_html(md: str):
    """Small Markdown subset: headings, paragraphs, nested - / 1. lists, tables."""
    lines = md.splitlines()
    out, toc = [], []
    i = 0
    stack = []                       # open lists: (indent, tag)

    def close_lists(indent=-1):
        while stack and stack[-1][0] > indent:
            out.append(f"</li></{stack.pop()[1]}>")

    while i < len(lines):
        ln = lines[i]
        if not ln.strip():
            i += 1
            continue
        m = re.match(r"^(#{1,3}) (.*)$", ln)
        if m:
            close_lists()
            lvl, text = len(m.group(1)), m.group(2)
            if lvl == 1:
                i += 1
                continue
            sid = slug(text, len(toc))
            if lvl == 2:
                toc.append((sid, re.sub(r"^\d+\.\s*", "", text)))
            out.append(f'<h{lvl} id="{sid}">{inline(text)}</h{lvl}>')
            for key, figs in FIGURES.items():
                if lvl == 3 and text.startswith(key + " "):
                    out += [figure(*f) for f in figs]
            i += 1
            continue
        if ln.startswith("|"):
            close_lists()
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                rows.append([c.strip() for c in lines[i].strip().strip("|").split("|")])
                i += 1
            head, body = rows[0], [r for r in rows[1:] if not set("".join(r)) <= set("-: ")]
            num = lambda c: bool(re.match(r"^[\d.,\s~〜%×/()°sHzAmNVM·¥約−+-]+$", c)) and any(ch.isdigit() for ch in c)
            th = "".join(f"<th>{inline(c)}</th>" for c in head)
            trs = "".join("<tr>" + "".join(
                f'<td class="n">{inline(c)}</td>' if num(c) else f"<td>{inline(c)}</td>" for c in r) + "</tr>"
                for r in body)
            out.append(f'<div class="scroll"><table><thead><tr>{th}</tr></thead><tbody>{trs}</tbody></table></div>')
            continue
        m = re.match(r"^(\s*)(-|\d+\.) (.*)$", ln)
        if m:
            indent, tag = len(m.group(1)), "ul" if m.group(2) == "-" else "ol"
            if stack and stack[-1][0] == indent:
                out.append("</li><li>")
            elif stack and stack[-1][0] > indent:
                close_lists(indent)
                out.append("</li><li>")
            else:
                out.append(f"<{tag}><li>")
                stack.append((indent, tag))
            out.append(inline(m.group(3)))
            i += 1
            continue
        close_lists()
        para = [ln.strip()]
        i += 1
        while i < len(lines) and lines[i].strip() and not re.match(r"^(#|\||\s*(-|\d+\.) )", lines[i]):
            para.append(lines[i].strip())
            i += 1
        out.append(f"<p>{inline(''.join(para))}</p>")
    close_lists()
    return "\n".join(out), toc


def key_figures(est: dict):
    d, w = est["drive"], est["write"]
    rec = {(r["case"], r["amplitude_deg"]): r for r in d["reciprocation"]}
    r30 = rec[("4関節すべて", 30)]
    one_on = next(p for p in w["patterns"] if p["pattern"].startswith("1関節をON"))
    tip = max(r["I_hold_A"] for r in d["fingertip"][:-1])
    b = est["bom"]
    return [
        (f"{d['joint_speed_deg_s']:.0f}", "°/s", "関節の最高速度（減速比 %d）" % d["N_total"]),
        (f"{r30['f_cont_Hz']:.1f}", "Hz", "30°の往復を連続で（目安 %.0f Hz）" % r30["target_Hz"]),
        (f"{tip:.1f}", "A", "指先2Nを保持する電流（1関節、最大）"),
        (f"{one_on['mean_s']:.1f}", "s", "1関節をONにする書き込み（平均、最悪 %.1f s）" % one_on["max_s"]),
        (f"¥{b['cost_1finger'] / 1000:.1f}k", "", "指1本の部品代（サーボ構成は ¥%.1fk）" % (b["conventional_1finger"] / 1000)),
    ]


CSS = """/* VOICE work: an engineering checkpoint report for the person who wrote the spec
   IDEA a lab poster: the drawn cross-sections are the evidence, the numbers sit beside them
   PICTURE the four face sections at true scale, large, under the finding
   COLOUR oxford blue band, white paper, magenta only for the figures that answer the spec
   TYPE Red Hat Display for titles and figures, Noto Sans JP for Japanese text
   LAYOUT band with title, finding and key figures; sections figure full width; report in one column of tables and text */
:root{color-scheme:light dark;--bg:light-dark(#ffffff,#0b1120);--ink:light-dark(#101828,#e6eaf2);--soft:light-dark(#475467,#a3adc2);--line:light-dark(#d9dee8,#26324a);--band:#0b1f4b;--bandink:#ffffff;--acc:light-dark(#c8104f,#ff5c8a);--panel:light-dark(#f3f5fa,#121a2e)}
:root[data-theme=light]{color-scheme:light}:root[data-theme=dark]{color-scheme:dark}
*{box-sizing:border-box;min-width:0}
html{scroll-padding-top:64px}
body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.7 "Noto Sans JP","Red Hat Text",system-ui,sans-serif;overflow-x:clip}
.band{padding:clamp(28px,4vw,56px) max(5vw,16px)}
.top{background:var(--band);color:var(--bandink)}
.wrap{max-width:1240px;margin:0 auto}
h1{font:700 clamp(30px,4.4vw,48px)/1.1 "Red Hat Display","Noto Sans JP",sans-serif;letter-spacing:-.02em;margin:0 0 14px;text-wrap:balance}
.lead{font-size:17px;max-width:62em;margin:0 0 26px;color:#dfe6f5}
.figs{display:grid;grid-template-columns:repeat(auto-fit,minmax(11em,1fr));gap:1px;background:#2a3d6b;border:1px solid #2a3d6b}
.k{background:var(--band);padding:14px 16px}
.k b{display:block;font:700 clamp(26px,3vw,34px)/1.1 "Red Hat Display",sans-serif;color:#ff7aa8;white-space:nowrap}
.k b small{font-size:.55em;margin-left:3px;color:#ffd0e0}
.k span{font-size:13.5px;color:#cfd8ee}
nav{position:sticky;top:0;z-index:2;background:var(--bg);border-bottom:1px solid var(--line)}
nav .scroll{display:flex;gap:4px;max-width:1240px;margin:0 auto;padding:6px max(5vw,16px);white-space:nowrap}
nav a{flex:none;padding:8px 12px;border-radius:6px;color:var(--ink);text-decoration:none;font-size:14px}
nav a:hover,nav a:focus-visible{background:var(--panel);outline:2px solid var(--acc)}
main{max-width:1240px;margin:0 auto;padding:0 max(5vw,16px) 64px}
.doc{max-width:900px}
h2{font:700 28px/1.2 "Red Hat Display","Noto Sans JP",sans-serif;margin:48px 0 12px;padding-top:12px;border-top:2px solid var(--ink)}
h3{font:700 19px/1.35 "Noto Sans JP",sans-serif;margin:32px 0 8px}
p,li{max-width:46em}
ul,ol{padding-left:1.4em}
li{margin:3px 0}
strong{color:var(--acc)}
code{font:14px/1.4 ui-monospace,Menlo,monospace;background:var(--panel);padding:1px 5px;border-radius:4px;overflow-wrap:anywhere}
a{color:var(--acc)}
.scroll{overflow-x:auto}
table{border-collapse:collapse;margin:14px 0 18px;font-size:14.5px;min-width:min(100%,560px)}
th{text-align:left;font-weight:700;border-bottom:2px solid var(--ink);padding:7px 10px;vertical-align:bottom}
td{border-bottom:1px solid var(--line);padding:7px 10px;vertical-align:top}
td.n{text-align:right;white-space:nowrap;font-variant-numeric:tabular-nums}
tbody tr:hover{background:var(--panel)}
figure{margin:18px 0 24px;background:#fff;border:1px solid var(--line);padding:10px}
figure img{display:block;width:100%;height:auto}
figcaption{font-size:13.5px;color:#475467;padding:8px 4px 0}
.hero figure{margin:0;max-width:1100px}
.note{font-size:13.5px;color:var(--soft)}
@media(max-width:600px){table{font-size:13px}th,td{padding:6px 5px}h2{font-size:24px}.k:last-child:nth-child(odd){grid-column:1/-1}}
@media(min-width:900px){.hero{display:grid;grid-template-columns:minmax(0,1fr)}}"""


def build(cp: str = "checkpoint1"):
    src = RESULTS_DIR / cp
    dst = src / "html"
    dst.mkdir(exist_ok=True)
    md = (src / "REPORT.md").read_text()
    est = json.loads((src / "estimates.json").read_text())
    title = re.match(r"^# (.*)$", md, re.M).group(1)
    body, toc = md_to_html(md)
    names = {LEAD_FIG[0]} | {f for figs in FIGURES.values() for f, _ in figs}
    for n in names:
        shutil.copy(src / n, dst / n)
    kf = "".join(f'<div class="k"><b>{v}<small>{u}</small></b><span>{html.escape(t)}</span></div>'
                 for v, u, t in key_figures(est))
    nav = "".join(f'<a href="#{s}">{html.escape(t)}</a>' for s, t in toc)
    page = f"""<!DOCTYPE html>
<html lang="ja"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>回転弾倉の指 区切り1</title>
<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Noto+Sans+JP:wght@400;700&family=Red+Hat+Display:wght@700&family=Red+Hat+Text:wght@400;700&display=swap" rel="stylesheet">
<style>
{CSS}
</style></head><body>
<header class="band top"><div class="wrap">
<h1>{html.escape(title.split("：")[0])}：指1本なら成り立つ。判断はクラッチの後ろの減速</h1>
<p class="lead">ON/OFF切り替えと回転弾倉型配置の指（仕様 第2版）の4章の計算と2D断面図です。仕様の寸法のままでは成り立たない点が5つあり、それぞれ代替案を付けました。下の数字は <code style="background:#1c3366;color:#fff">estimates.json</code> から取っています。</p>
<div class="figs">{kf}</div>
</div></header>
<nav><div class="scroll">{nav}</div></nav>
<main>
<section class="hero" style="margin-top:28px">{figure(*LEAD_FIG)}</section>
<div class="doc">
{body}
<p class="note">このページは <code>python -m viz.report_html</code> で REPORT.md と結果から作り直せます。図をクリックすると原寸で開きます。</p>
</div></main></body></html>
"""
    (dst / "index.html").write_text(page)
    return dst


if __name__ == "__main__":
    print(build(*(sys.argv[1:] or [])))
