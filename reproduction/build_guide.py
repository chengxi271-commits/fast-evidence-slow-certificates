"""Refresh the README artwork and the inline data in docs/index.html."""
import csv
import html
import json
import math
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED
from pathlib import Path

from deadline import metrics

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "docs"
DATA = ROOT / "analyses" / "data"
TEAL = "#6ce2c8"
GOLD = "#ffd07d"
CORAL = "#ff917d"
INK = "#0b2331"
WHITE = "#f3f7f1"
MUTE = "#b2c6cf"
title = "Fast Evidence, Slow Certificates: Feedback under Persistent Withholding"
policies = [("Joint search", math.inf, TEAL), ("Fixed switch", 1, GOLD), ("Robust progress", 0, CORAL)]


def rows(name):
    with (DATA / name).open(encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def art(mobile=False):
    width, height = (620, 760) if mobile else (1200, 408)
    ax, ay, aw, ah = (55, 429, 295, 254) if mobile else (666, 87, 275, 252)
    items = []
    add = items.append

    def path(d, colour, weight=1, extra=""):
        add(f'<path d="{d}" fill="none" stroke="{colour}" stroke-width="{weight}" {extra}/>')

    def text(x, y, label, size=18, colour=WHITE, font="sans", extra=""):
        family = {"sans": "Arial, Helvetica, sans-serif", "mono": "Consolas, monospace",
                  "book": "Georgia, 'Times New Roman', serif"}[font]
        add(f'<text x="{x}" y="{y}" font-family="{family}" font-size="{size}" fill="{colour}" {extra}>{html.escape(label)}</text>')

    add(f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img" aria-labelledby="title desc">')
    add(f'<title id="title">{title}</title>')
    add('<desc id="desc">Yixi Chen, The University of Hong Kong. Four premises, no faults. At effort 2, joint search completes 86.47%, a switch at 1 completes 64.45%, and robust progress completes 22.13%.</desc>')
    add(f'<rect width="{width}" height="{height}" rx="20" fill="{INK}"/>')
    # The four tiles also serve as the explorer's site mark.
    for i, c in enumerate((TEAL, GOLD, CORAL, WHITE)):
        x, y = 48 + (i % 2) * 16, 39 + (i // 2) * 16
        add(f'<rect x="{x}" y="{y}" width="13" height="13" fill="{c}" rx="3"/>')
    text(96, 60, 'AAMAS 2027  /  PROCEEDINGS', 18, TEAL, 'mono', 'letter-spacing="1.7"')
    text(45, 155, "Fast Evidence,", 70, WHITE, 'book', 'letter-spacing="-1.5"')
    text(45, 228, "Slow Certificates", 70, TEAL, 'book', 'font-style="italic" letter-spacing="-1.6"')
    text(49, 277, "Feedback under Persistent Withholding", 25, WHITE)
    path("M49 312H553", "#38505c")
    text(49, 352, "Yixi Chen", 23, WHITE, 'sans', 'font-weight="bold"')
    text(177, 352, "The University of Hong Kong", 22, MUTE)
    if not mobile:
        path("M608 36V372", "#38505c")
    text(ax, ay - 30, "COMPLETION AT t = 2", 18, MUTE, 'mono', 'letter-spacing="1.7"')
    for k in range(9):
        y = ay + k * ah / 8
        path(f'M{ax} {y}h{aw}', '#294554' if k % 4 == 0 else '#173747')
    for k in range(9):
        x = ax + k * aw / 8
        path(f'M{x} {ay}v{ah}', '#264455' if k % 4 == 0 else '#173747')
    path(f'M{ax} {ay+ah}h{aw}', '#738992', 1.5)
    path(f'M{ax+aw/2} {ay}v{ah}', GOLD, 1.4, 'stroke-dasharray="4 5" opacity=".8"')
    path(f'M{ax+aw} {ay}v{ah}', MUTE, 1.4, 'stroke-dasharray="2 5"')
    for k, lab in enumerate(('0', 'τ = 1', '2')):
        text(ax + k * aw / 2, ay + ah + 30, lab, 18, GOLD if k == 1 else MUTE, 'mono', 'text-anchor="middle"')
    for k, (lab, tau, col) in enumerate(policies):
        samples = []
        for j in range(201):
            t = j / 100
            v = metrics(t, tau)['completion']
            samples.append(f'{ax + aw*t/2:.2f},{ay + ah*(1-v):.2f}')
        stroke = ('', 'stroke-dasharray="10 6"', 'stroke-dasharray="2 7"')[k]
        path('M'+' L'.join(samples), col, 4.6 if k == 0 else 3.9, 'stroke-linecap="round" '+stroke)
        v = metrics(2, tau)['completion']
        x, y = ax+aw, ay+ah*(1-v)
        path(f'M{x+10} {y}h17', col, 1.8)
        if k == 0:
            add(f'<circle cx="{x}" cy="{y}" r="7" fill="{col}" stroke="{INK}" stroke-width="2"/>')
        else:
            add(f'<rect x="{x-7}" y="{y-7}" width="14" height="14" rx="2" transform="rotate({45 if k==1 else 0} {x} {y})" fill="{col}" stroke="{INK}" stroke-width="2"/>')
        # Stack the two close labels away from their markers.
        yy = y + [-10, 11, 1][k]
        text(x+39, yy, f'{v:.2%}', 33, col, 'sans', 'font-weight="bold"')
        text(x+39, yy+25, lab, 20, WHITE)
    add('</svg>')
    return '\n'.join(items)+'\n'


def grid():
    fields = ('worlds','progress_gt_static','tie','progress_lt_static','mean_delta_pp')
    values = {}
    for r in rows("grid_summary.csv"):
        name = r["behavior"] + "/" + format(float(r["budget"]), "g")
        group = values.setdefault(name,{})
        group[r["family"]] = [int(r[k]) for k in fields[:4]] + [float(r[fields[4]])]
    return values


def main():
    SITE.mkdir(exist_ok=True)
    for small in (False, True):
        (SITE / ("cover-mobile.svg" if small else "cover.svg")).write_text(art(small),encoding="utf-8",newline="\n")
    # Keep the two direct PDF URLs on Pages identical to their repository copies.
    for name in ('paper.pdf', 'supplement.pdf'):
        (SITE / name).write_bytes((ROOT / name).read_bytes())
    page = SITE / 'index.html'
    if page.exists():
        markup=page.read_text(encoding='utf-8')
        tag='<script id="measurements" type="application/json">'
        before, tail = markup.split(tag)
        _, after = tail.split('</script>',1)
        cross=rows('crossing.csv')[0]
        values = dict(grid=grid(), cross=float(cross['t']), failure=float(cross['failure']))
        page.write_text(before+tag+json.dumps(values, separators=(',',':'))+'</script>'+after,encoding='utf-8',newline='\n')

        # The ZIP gives GitHub readers a download rather than raw HTML text.
        with ZipFile(SITE / 'offline.zip', 'w') as archive:
            entry = ZipInfo("index.html")
            entry.create_system = 3
            entry.external_attr = 0o100644 << 16
            archive.writestr(entry, page.read_bytes(), compress_type=ZIP_DEFLATED)


if __name__ == '__main__':
    main()
