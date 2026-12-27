"""Plain SVG charts for the README, drawn from results/*.json. No plotting library needed."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
INK, MUTED, GRID, ACCENT, CONTEXT, PIT, WALL = "#1B1A2E", "#5B5B6E", "#E6E6EC", "#6C4CF1", "#8A8A9E", "#E5484D", "#C9C9D6"
FONT = 'font-family="Inter, system-ui, -apple-system, Segoe UI, sans-serif"'


def _svg(w, h, body, title):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" {FONT} role="img" aria-label="{title}">'
            f'<rect width="{w}" height="{h}" fill="#FFFFFF"/>{"".join(body)}</svg>\n')


def _text(x, y, s, size=13, fill=INK, anchor="start", weight=400):
    return f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" text-anchor="{anchor}" font-weight="{weight}">{s}</text>'


def _frame(W, H, L, T, R, B, title, sub, yticks, ymax, yfmt):
    pw, ph = W - L - R, H - T - B
    out = [_text(L, 26, title, 16, weight=600), _text(L, 46, sub, 13, MUTED)]
    for v in yticks:
        y = T + ph - v / ymax * ph
        out += [f'<line x1="{L}" x2="{W - R}" y1="{y:.1f}" y2="{y:.1f}" stroke="{GRID}"/>', _text(L - 8, y + 4, yfmt(v), 12, MUTED, "end")]
    return out, pw, ph


def _line(points, color, width=2, dash=""):
    d = " ".join(f"{'M' if i == 0 else 'L'}{x:.1f},{y:.1f}" for i, (x, y) in enumerate(points))
    extra = f' stroke-dasharray="{dash}"' if dash else ""
    return f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{width}" stroke-linejoin="round" stroke-linecap="round"{extra}/>'


# 1- Risk: chance of a pit, by slip rate
def risk(u):
    W, H, L, T, R, B = 720, 380, 56, 72, 150, 56
    rows = u["rows"]
    out, pw, ph = _frame(W, H, L, T, R, B, "Knowing the slip rate cuts the risk of a pit",
                         "Shortcut world. Chance of stepping on a pit before the goal, exact, by slip rate.",
                         [0, 0.2, 0.4, 0.6], 0.7, lambda v: f"{v:.0%}")
    x = lambda s: L + s / 0.3 * pw  # noqa: E731
    y = lambda v: T + ph - v / 0.7 * ph  # noqa: E731
    for s in (0, 0.1, 0.2, 0.3):
        out.append(_text(x(s), T + ph + 20, f"{s:.0%}", 12, MUTED, "middle"))
    out.append(_text(L + pw / 2, H - 12, "Slip rate (the move slides to a side)", 12, MUTED, "middle"))
    for key, color, label in (("naive", CONTEXT, "Planner that assumes no slips"), ("aware", ACCENT, "Planner that knows the slip rate")):
        pts = [(x(r["slip"]), y(r[key]["pit_probability"])) for r in rows]
        out.append(_line(pts, color, 2.5))
        out += [f'<circle cx="{px:.1f}" cy="{py:.1f}" r="4" fill="{color}" stroke="#fff" stroke-width="2"/>' for px, py in pts]
        last = rows[-1][key]["pit_probability"]
        out.append(_text(pts[-1][0] + 10, pts[-1][1] + 4, f"{last:.0%}", 13, INK, weight=600))
        out.append(_text(pts[-1][0] + 10, pts[-1][1] + 20, label.replace("Planner that ", ""), 12, MUTED))
    return _svg(W, H, out, "Chance of a pit by slip rate, naive and aware planners")


# 2- Routes on the shortcut world
def routes(u, slip=0.2):
    row = next(r for r in u["rows"] if abs(r["slip"] - slip) < 1e-9)
    cols, rows_, c = 10, 6, 44
    L, T = 40, 84
    W, H = L * 2 + cols * c + 150, T + rows_ * c + 60
    out = [_text(L, 26, f"Two routes at a {slip:.0%} slip rate", 16, weight=600),
           _text(L, 46, f"Aware: {len(row['aware']['route']) - 1} moves, pit chance {row['aware']['pit_probability']:.0%}. "
                        f"Naive: {len(row['naive']['route']) - 1} moves, pit chance {row['naive']['pit_probability']:.0%}.", 13, MUTED)]
    cx = lambda x: L + (x - 1) * c + c / 2  # noqa: E731
    cy = lambda y: T + (rows_ - y) * c + c / 2  # noqa: E731
    for gx in range(1, cols + 1):
        for gy in range(1, rows_ + 1):
            fill = PIT if gy == 1 and 2 <= gx <= 9 else "#F7F7FA"
            out.append(f'<rect x="{cx(gx) - c / 2 + 1:.1f}" y="{cy(gy) - c / 2 + 1:.1f}" width="{c - 2}" height="{c - 2}" rx="6" '
                       f'fill="{fill}" fill-opacity="{0.85 if fill == PIT else 1}"/>')
    out += [_text(cx(1), cy(1) + 4, "start", 11, INK, "middle", 600), _text(cx(10), cy(1) + 4, "goal", 11, INK, "middle", 600),
            _text(cx(5.5), cy(1) + 4, "pits, -100 each", 12, "#FFFFFF", "middle", 600)]
    for key, color, dash in (("naive", CONTEXT, "6 5"), ("aware", ACCENT, "")):
        out.append(_line([(cx(x), cy(y)) for x, y in row[key]["route"]], color, 4, dash))
    lx = L + cols * c + 20
    out += [_line([(lx, T + 20), (lx + 30, T + 20)], ACCENT, 4), _text(lx + 38, T + 25, "Knows the slip rate", 12),
            _line([(lx, T + 48), (lx + 30, T + 48)], CONTEXT, 4, "6 5"), _text(lx + 38, T + 53, "Assumes no slips", 12)]
    return _svg(W, H, out, "Routes of the two planners on the shortcut world")


# 3- Learning: share of seeds whose greedy route is already the best one
def learning(lr, p=0.8):
    W, H, L, T, R, B = 720, 380, 56, 72, 24, 56
    sets = [s for s in lr["settings"] if s["p_success"] == p]
    n, eps = sets[0]["seeds"], sets[0]["episodes"]
    out, pw, ph = _frame(W, H, L, T, R, B, "An agent that values the future learns the best route sooner",
                         f"Q-learning, {n} seeds, move succeeds with p = {p}. Share of seeds whose greedy route is the planner's.",
                         [0, 0.25, 0.5, 0.75, 1], 1, lambda v: f"{v:.0%}")
    x = lambda e: L + e / eps * pw  # noqa: E731
    y = lambda v: T + ph - v * ph  # noqa: E731
    for e in range(0, eps + 1, 50):
        out.append(_text(x(e), T + ph + 20, str(e), 12, MUTED, "middle"))
    out.append(_text(L + pw / 2, H - 12, "Episodes of experience", 12, MUTED, "middle"))
    style = {0.9: (ACCENT, 2.5), 0.5: ("#8A8A9E", 2), 0.1: ("#C4C4D2", 2)}
    lx, ly = L + pw * 0.71, T + ph * 0.6
    out.append(_text(lx, ly - 8, "Median episodes to the best route", 12, MUTED))
    for i, s in enumerate(sorted(sets, key=lambda s: -s["gamma"])):
        color, wdt = style[s["gamma"]]
        out.append(_line([(x(c["episode"]), y(c["at_best"] / n)) for c in s["curve"]], color, wdt))
        out += [_line([(lx, ly + 12 + i * 22), (lx + 24, ly + 12 + i * 22)], color, 3),
                _text(lx + 32, ly + 16 + i * 22, f"discount γ = {s['gamma']}: {s['episodes_to_best_median']:g}", 12)]
    return _svg(W, H, out, "Share of seeds with the best route by episode")


# 4- Check: sampled steps against the exact mean
def check(ck):
    W, H, L, T, R, B = 720, 380, 56, 88, 24, 56
    hist = {int(k): v for k, v in ck["histogram"].items()}
    lo, hi = min(hist), min(max(hist), 45)
    top = max(hist.values())
    ymax = (top // 500 + 1) * 500
    head = f"Sampling agrees with the exact answer: {ck['simulated_mean']:.2f} against {ck['exact_expected_steps']:.2f}"
    out, pw, ph = _frame(W, H, L, T, R, B, head,
                         f"{ck['simulated_runs']:,} runs of the planner's policy, original world, seed {ck['seed']}. Steps to the goal.",
                         [0, ymax // 2, ymax], ymax, lambda v: f"{v:,}")
    bw = pw / (hi - lo + 1)
    x = lambda v: L + (v - lo) * bw  # noqa: E731
    for k in range(lo, hi + 1):
        v = hist.get(k, 0)
        h = v / ymax * ph
        out.append(f'<rect x="{x(k) + 1:.1f}" y="{T + ph - h:.1f}" width="{bw - 2:.1f}" height="{h:.1f}" rx="2" fill="{ACCENT}"/>')
        if k % 5 == 0:
            out.append(_text(x(k) + bw / 2, T + ph + 20, str(k), 12, MUTED, "middle"))
    ex = x(ck["exact_expected_steps"]) + bw / 2
    out += [f'<line x1="{ex:.1f}" x2="{ex:.1f}" y1="{T - 10}" y2="{T + ph}" stroke="{INK}" stroke-width="1.5" stroke-dasharray="5 4"/>',
            _text(ex + 6, T - 14, f"exact {ck['exact_expected_steps']:.2f} = {ck['shortest_route']} ÷ {ck['p_success']}", 12)]
    out.append(_text(L + pw / 2, H - 12, "Steps in one run" + (f" (runs over {hi} not drawn)" if max(hist) > hi else ""), 12, MUTED, "middle"))
    return _svg(W, H, out, "Histogram of steps to the goal")


# 5- Values and the planner's policy on the original world
def values(lw):
    c, L, T = 46, 40, 72
    rows, cols = lw["rows"], lw["cols"]
    W, H = L * 2 + cols * c, T + rows * c + 40
    vals = [v for v in lw["values"].values()]
    lo, hi = min(vals), max(vals)
    walls = {tuple(w) for w in lw["walls"]}
    pits = {(x, y) for x, y, _ in lw["pits"]}
    arrow = {"right": (1, 0), "up": (0, -1), "left": (-1, 0), "down": (0, 1)}
    out = [_text(L, 26, "What the planner knows: the value of every cell", 16, weight=600),
           _text(L, 46, f"Original world, p = {lw['noise']['success']}, γ = {lw['gamma']}. "
                        "Darker is worth more. Arrows are the best move.", 13, MUTED)]
    for y in range(rows):
        for x in range(cols):
            px, py = L + x * c, T + (rows - 1 - y) * c
            if (x, y) in walls:
                out.append(f'<rect x="{px + 1}" y="{py + 1}" width="{c - 2}" height="{c - 2}" rx="5" fill="{WALL}"/>')
                continue
            v = lw["values"][f"{x},{y}"]
            share = (v - lo) / (hi - lo) if hi > lo else 0
            fill = PIT if (x, y) in pits else ACCENT
            op = 0.9 if (x, y) in pits else 0.08 + 0.85 * share ** 1.6
            out.append(f'<rect x="{px + 1}" y="{py + 1}" width="{c - 2}" height="{c - 2}" rx="5" fill="{fill}" fill-opacity="{op:.3f}"/>')
            a = lw["policy"][f"{x},{y}"]
            ink = "#FFFFFF" if op > 0.5 else INK
            if [x, y] == lw["goal"]:
                out.append(_text(px + c / 2, py + c / 2 + 4, "goal", 11, ink, "middle", 600))
            elif a in arrow:
                dx, dy = arrow[a]
                cx, cy = px + c / 2, py + c / 2
                out.append(f'<line x1="{cx - dx * 9:.1f}" y1="{cy - dy * 9:.1f}" x2="{cx + dx * 9:.1f}" y2="{cy + dy * 9:.1f}" '
                           f'stroke="{ink}" stroke-width="2" stroke-linecap="round" marker-end="url(#h{"w" if ink == "#FFFFFF" else "d"})"/>')
            if [x, y] == lw["start"]:
                out.append(_text(px + 4, py + 12, "start", 9, ink, weight=600))
            if (x, y) in pits:
                out.append(_text(px + 4, py + 12, "pit", 9, "#FFFFFF", weight=600))
    defs = "".join(f'<marker id="h{k}" viewBox="0 0 10 10" refX="6" refY="5" markerWidth="5" markerHeight="5" orient="auto">'
                   f'<path d="M0,0 L10,5 L0,10 z" fill="{col}"/></marker>' for k, col in (("w", "#FFFFFF"), ("d", INK)))
    out.insert(0, f"<defs>{defs}</defs>")
    out.append(_text(L, H - 12, "Grey cells are walls. The pit costs 100 and the agent goes on.", 12, MUTED))
    return _svg(W, H, out, "Value of every cell with the best move")


def write_all(results, out=ROOT / "docs"):
    out.mkdir(exist_ok=True)
    for name, svg in (("risk", risk(results["uncertainty"])), ("routes", routes(results["uncertainty"])),
                      ("learning", learning(results["learning"])), ("check", check(results["check"])), ("values", values(results["lab_world"]))):
        (out / f"{name}.svg").write_text(svg, encoding="utf-8", newline="\n")
