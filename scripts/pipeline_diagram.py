"""Draw the production pipeline diagram for the README: docs/img/pipeline-{light,dark}.svg.

    uv run python scripts/pipeline_diagram.py

Four lanes (data, player models, team forecast, outputs; each lane's note goes in the footer), Pirates black and gold, a light and a
dark version (the README picks one with <picture> to match the reader's GitHub theme), and a
CSS animation of data flowing along the edges (static for readers who ask for reduced motion).
Edit NODES / LANES / BACKTEST_RMSE below when the pipeline changes, then re-run.
"""

from __future__ import annotations

from dataclasses import dataclass
from html import escape
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "docs" / "img"
BACKTEST_RMSE = "9.30"       # ml_il_sim_depth, 2012-26 without 2020 (README backtest table)
STEAMER_RMSE = "9.58"

W, PAD, NODE_H = 1000, 32, 96
GUTTER = 64                  # left of the nodes: the vertical lane label
FONT = "-apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif"
MONO = "ui-monospace, SFMono-Regular, Menlo, Consolas, monospace"

THEMES = {
    "light": {
        "bg": "#fbfaf6", "bg_line": "#e8e3d6", "band": "#f3efe4", "node": "#ffffff",
        "node_line": "#ddd6c4", "title": "#1f1d18", "text": "#615c50", "lane": "#9a6a00",
        "note": "#8a8475", "edge": "#cdc5b0", "flow": "#e3a500", "chip": "#f2eee3",
        "chip_text": "#4a4639", "pill": "#fdb827", "pill_text": "#1f1d18", "shadow": 0.07,
    },
    "dark": {
        "bg": "#0f1217", "bg_line": "#262b33", "band": "#151a21", "node": "#1b2029",
        "node_line": "#30374399", "title": "#f1ede4", "text": "#a8a296", "lane": "#fdb827",
        "note": "#8b867b", "edge": "#4b5360", "flow": "#fdb827", "chip": "#272d37",
        "chip_text": "#d8d2c4", "pill": "#fdb827", "pill_text": "#16140f", "shadow": 0.0,
    },
}


@dataclass
class Node:
    key: str
    title: str
    lines: tuple[str, ...] = ()
    chip: str | None = None
    pill: str | None = None


LANES = [
    ("1 · Data", "", [
        Node("src", "Sources", ("MLB Stats API, Savant,", "Baseball-Reference,", "FanGraphs downloads")),
        Node("ext", "Extract", ("raw Parquet, data/cache",), chip="bucco extract"),
        Node("stg", "dbt staging", ("one table per source",), chip="bucco build"),
        Node("int", "dbt intermediate", ("player & team seasons,", "IL stints, parks")),
        Node("marts", "dbt marts", ("ML features, parks,", "org depth, schedule")),
    ]),
    ("2 · Player models", "Player models are fitted walk-forward: each season is predicted only from earlier ones", [
        Node("rate", "Rate models", ("hitter offense runs per 600,", "pitcher FIP-based runs,",
                                     "pitch-parts grades")),
        Node("pt", "Playing time", ("learned PA and innings;", "international signings",
                                    "from their contracts")),
        Node("il", "Injured list", ("chance of IL days in", "each range, for hitters",
                                    "and pitchers")),
        Node("fld", "Defense", ("positional adjustment;", "half Statcast, half DRS",
                                "(catchers: Statcast)")),
    ]),
    ("3 · Team forecast", "50 injured-list draws per team-season", [
        Node("sim", "Injured-list simulation", ("draw each player's IL time;",
                                                "lineup and staff optimizers",
                                                "re-run in every draw")),
        Node("depth", "Depth credit", ("innings no rostered pitcher",
                                       "covers, valued by the",
                                       "organization's depth")),
        Node("wins", "Team runs to wins", ("win% from team runs, line",
                                           "fitted on earlier seasons;",
                                           "strength of schedule")),
    ]),
    ("4 · Outputs", "", [
        Node("bt", "Backtest", ("every team, 2012–26",), chip="bucco backtest",
             pill=f"{BACKTEST_RMSE} wins RMSE"),
        Node("rep", "Report & outlook", ("league report, Pirates", "outlook: HTML in reports/"),
             chip="bucco report · outlook"),
        Node("fc", "Forecast", ("upcoming season,", "saved by as-of date"), chip="bucco forecast"),
    ]),
]

# Lane geometry: band top, label baseline, node top
BAND_GAP = 44
HEADER_H = 64
FOOTER_H = 40


def layout():
    boxes, bands = {}, []
    top = HEADER_H
    for name, note, nodes in LANES:
        n = len(nodes)
        gap = 24 if n >= 5 else (32 if n == 4 else 48)
        w = (W - GUTTER - PAD - (n - 1) * gap) / n
        node_top = top + 16
        for i, node in enumerate(nodes):
            boxes[node.key] = (GUTTER + i * (w + gap), node_top, w, NODE_H)
        bottom = node_top + NODE_H + 16
        bands.append((name, note, top, bottom))
        top = bottom + BAND_GAP
    return boxes, bands, top - BAND_GAP + FOOTER_H


def rounded(points, r=10):
    """SVG path through orthogonal points with rounded corners."""
    d = f"M{points[0][0]:.1f},{points[0][1]:.1f}"
    for i in range(1, len(points) - 1):
        (x0, y0), (x1, y1), (x2, y2) = points[i - 1], points[i], points[i + 1]
        def toward(ax, ay, bx, by, dist):
            length = max(abs(bx - ax) + abs(by - ay), 1e-9)
            dist = min(dist, length / 2)
            return ax + (bx - ax) / length * dist, ay + (by - ay) / length * dist
        ax, ay = toward(x1, y1, x0, y0, r)
        bx, by = toward(x1, y1, x2, y2, r)
        d += f" L{ax:.1f},{ay:.1f} Q{x1:.1f},{y1:.1f} {bx:.1f},{by:.1f}"
    d += f" L{points[-1][0]:.1f},{points[-1][1]:.1f}"
    return d


def edges(boxes, bands):
    def cx(k):
        x, _, w, _ = boxes[k]
        return x + w / 2

    def top(k):
        return boxes[k][1]

    def bottom(k):
        return boxes[k][1] + boxes[k][3]

    def mid(k):
        return boxes[k][1] + boxes[k][3] / 2

    def right(k):
        return boxes[k][0] + boxes[k][2]

    def left(k):
        return boxes[k][0]

    bus = [(bands[i][3] + bands[i + 1][2]) / 2 for i in range(len(bands) - 1)]
    out = []
    for a, b in (("src", "ext"), ("ext", "stg"), ("stg", "int"), ("int", "marts"),
                 ("sim", "depth"), ("depth", "wins")):
        out.append(([(right(a) + 1, mid(a)), (left(b) - 3, mid(b))], True))
    # marts fans out: one path down, along the bus and into the first model; branches drop
    out.append(([(cx("marts"), bottom("marts") + 1), (cx("marts"), bus[0]),
                 (cx("rate"), bus[0]), (cx("rate"), top("rate") - 3)], True))
    for m in ("pt", "il", "fld"):
        out.append(([(cx(m), bus[0]), (cx(m), top(m) - 3)], True))
    # models fan in: the last model's path runs along the bus into the simulation
    out.append(([(cx("fld"), bottom("fld") + 1), (cx("fld"), bus[1]),
                 (cx("sim"), bus[1]), (cx("sim"), top("sim") - 3)], True))
    out.append(([(cx("rate"), bottom("rate") + 1), (cx("rate"), bus[1]),
                 (cx("sim"), bus[1])], False))
    for m in ("pt", "il"):
        out.append(([(cx(m), bottom(m) + 1), (cx(m), bus[1])], False))
    # wins feeds the backtest (along the bus) and the forecast (a branch)
    out.append(([(cx("wins"), bottom("wins") + 1), (cx("wins"), bus[2]),
                 (cx("bt"), bus[2]), (cx("bt"), top("bt") - 3)], True))
    out.append(([(cx("fc"), bus[2]), (cx("fc"), top("fc") - 3)], True))
    out.append(([(right("bt") + 1, mid("bt")), (left("rep") - 3, mid("rep"))], True))
    out.append(([(left("fc") - 1, mid("fc")), (right("rep") + 3, mid("rep"))], True))
    # drop repeated points (straight drops)
    cleaned = []
    for pts, arrow in out:
        keep = [pts[0]]
        for p in pts[1:]:
            if abs(p[0] - keep[-1][0]) > 0.5 or abs(p[1] - keep[-1][1]) > 0.5:
                keep.append(p)
        if len(keep) >= 3:     # remove collinear middle points
            fixed = [keep[0]]
            for i in range(1, len(keep) - 1):
                (x0, y0), (x1, y1), (x2, y2) = fixed[-1], keep[i], keep[i + 1]
                if not ((abs(x0 - x1) < 0.5 and abs(x1 - x2) < 0.5)
                        or (abs(y0 - y1) < 0.5 and abs(y1 - y2) < 0.5)):
                    fixed.append(keep[i])
            fixed.append(keep[-1])
            keep = fixed
        cleaned.append((keep, arrow))
    return cleaned


def text(x, y, s, size, fill, weight=400, family=FONT, anchor="start", spacing=0.0):
    ls = f' letter-spacing="{spacing}"' if spacing else ""
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-family="{family}" font-size="{size}" '
            f'font-weight="{weight}" fill="{fill}" text-anchor="{anchor}"{ls}>{escape(s)}</text>')


def chip_width(s, size):
    return len(s) * size * 0.62 + 14


def render(theme: str) -> str:
    t = THEMES[theme]
    boxes, bands, height = layout()
    nodes = {n.key: n for _, _, ns in LANES for n in ns}
    o = [(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {height:.0f}" '
          f'width="{W}" height="{height:.0f}" role="img" '
          f'aria-label="Production pipeline of the bucco forecasting model">')]
    o.append(f"""<style>
  .flow {{ stroke-dasharray: 3 13; animation: flow 1.1s linear infinite; }}
  @keyframes flow {{ to {{ stroke-dashoffset: -16; }} }}
  .pulse {{ animation: pulse 2.4s ease-in-out infinite; }}
  @keyframes pulse {{ 0%, 100% {{ opacity: 0.55; }} 50% {{ opacity: 1; }} }}
  @media (prefers-reduced-motion: reduce) {{ .flow, .pulse {{ animation: none; }} }}
</style>
<defs>
  <marker id="arrow" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7" markerHeight="7"
          orient="auto-start-reverse"><path d="M1,1.5 L9,5 L1,8.5 z" fill="{t['edge']}"/></marker>
  <filter id="shadow" x="-10%" y="-10%" width="120%" height="140%">
    <feDropShadow dx="0" dy="1.5" stdDeviation="2.5" flood-color="#000"
                  flood-opacity="{t['shadow']}"/>
  </filter>
  <linearGradient id="gold" x1="0" x2="1" y1="0" y2="0">
    <stop offset="0" stop-color="#fdb827"/><stop offset="1" stop-color="#f5a300"/>
  </linearGradient>
</defs>""")
    o.append(f'<rect x="0.5" y="0.5" width="{W - 1}" height="{height - 1:.0f}" rx="18" '
             f'fill="{t["bg"]}" stroke="{t["bg_line"]}"/>')
    # header
    o.append(f'<rect x="{PAD}" y="24" width="6" height="22" rx="3" fill="url(#gold)"/>')
    o.append(text(PAD + 16, 41, "Production pipeline", 17, t["title"], 700))
    o.append(text(PAD + 186, 41, "ml_il_sim_depth", 13, t["note"], 500, MONO))
    o.append(text(W - PAD, 41, f"Every MLB team · backtest 2012–26: {BACKTEST_RMSE} wins RMSE · Steamer "
                  f"{STEAMER_RMSE}", 12.5, t["note"], 500, anchor="end"))
    # lanes: a band with its name running up the left gutter
    for name, _, top, bottom in bands:
        o.append(f'<rect x="16" y="{top:.1f}" width="{W - 32}" height="{bottom - top:.1f}" '
                 f'rx="14" fill="{t["band"]}"/>')
        label = name.split(" · ")[1]
        ly = (top + bottom) / 2
        o.append(f'<g transform="translate(42 {ly:.1f}) rotate(-90)">'
                 + text(0, 0, label.upper(), 11, t["lane"], 700, anchor="middle", spacing=1.6)
                 + "</g>")
    # footer notes
    notes = [n for _, n, _, _ in bands if n]
    o.append(text(PAD, height - 16, "  ·  ".join(notes), 11.5, t["note"]))
    # edges: a quiet base line with the arrowhead, a moving gold dash on top
    paths = [(rounded(p), arrow) for p, arrow in edges(boxes, bands)]
    for d, arrow in paths:
        marker = ' marker-end="url(#arrow)"' if arrow else ""
        o.append(f'<path d="{d}" fill="none" stroke="{t["edge"]}" stroke-width="1.6"{marker}/>')
    for d, _ in paths:
        o.append(f'<path class="flow" d="{d}" fill="none" stroke="{t["flow"]}" '
                 f'stroke-width="2.2" stroke-linecap="round"/>')
    # nodes
    for key, (x, y, w, h) in boxes.items():
        n = nodes[key]
        o.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h}" rx="12" '
                 f'fill="{t["node"]}" stroke="{t["node_line"]}" filter="url(#shadow)"/>')
        ty = y + 25
        o.append(text(x + 14, ty, n.title, 14, t["title"], 650))
        ly = ty + 21
        if n.chip:
            cw = chip_width(n.chip, 10.5)
            o.append(f'<rect x="{x + 14:.1f}" y="{ly - 12:.1f}" width="{cw:.1f}" height="18" '
                     f'rx="5" fill="{t["chip"]}"/>')
            o.append(text(x + 21, ly + 1, n.chip, 10.5, t["chip_text"], 500, MONO))
            ly += 21
        for line in n.lines:
            o.append(text(x + 14, ly, line, 11.5, t["text"]))
            ly += 16
        if n.pill:
            pw = len(n.pill) * 7.0 + 22
            px, py = x + w - pw - 12, y + 12
            o.append(f'<rect class="pulse" x="{px:.1f}" y="{py:.1f}" width="{pw:.1f}" '
                     f'height="22" rx="11" fill="url(#gold)"/>')
            o.append(text(px + pw / 2, py + 15, n.pill, 11.5, t["pill_text"], 700,
                          anchor="middle"))
    o.append("</svg>\n")
    return "\n".join(o)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for theme in THEMES:
        path = OUT / f"pipeline-{theme}.svg"
        path.write_text(render(theme))
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
