"""Side-by-side learned policies and training curves without plotting dependencies."""

from statistics import mean
from environment import CliffWalkingEnvironment as Grid
from training import metrics

NAVY, PANEL, WHITE = "#0b1629", "#182d46", "#f5f8fc"
MUTED, GOLD, MINT = "#b1c7df", "#ffca69", "#69ebd0"
COLORS = (GOLD, MINT)
ARROWS = "↑↓←→"


def tile(agent, state):
    if state in Grid.CLIFF:
        return "#68283e", "×", ""
    if state == Grid.GOAL:
        return "#87581d", "G", ""
    best = agent.best_actions(state)
    value = max(agent.q[state])
    intensity = min(1, max(0, -value / 30))
    bg = f"#1a{int(117-72*intensity):02x}{int(139-65*intensity):02x}"
    return bg, ARROWS[best[0]] if len(best) == 1 else "·", f"{value:.0f}"


def report(path, sessions):
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1160" height="780" viewBox="0 0 1160 780">']

    def box(x, y, w, h, bg, edge="none"):
        svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="5" '
                   f'fill="{bg}" stroke="{edge}" stroke-width="2"/>')

    def text(x, y, label, size=16, color=WHITE, anchor="start"):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" font-family="sans-serif" '
                   f'text-anchor="{anchor}" fill="{color}">{label}</text>')

    box(0, 0, 1160, 780, NAVY)
    text(30, 44, "Cliff Walking", 30)
    sample = sessions["SARSA"]["training"]
    n = len(sample.history)
    block = (n+39)//40
    text(1130, 43, f"{n:,} training episodes    /    ε = {sample.epsilon:g}    /    mean per {block} episodes",
         17, MUTED, "end")
    curves = {"reward": [], "falls": []}
    for i, (name, phases) in enumerate(sessions.items()):
        left, accent = 30 + 565*i, COLORS[i]
        run = phases["greedy"]
        history = phases["training"].history
        text(left, 99, name, 23, accent)
        text(left+530, 99, f"Last greedy walk: {len(run.path)-1} moves, {run.outcome}", 16, WHITE, "end")
        for s in range(Grid.num_states):
            r, c = divmod(s, Grid.COLS)
            x, y = left+c*44, 122+r*53
            bg, arrow, value = tile(run.agent, s)
            box(x, y, 40, 49, bg, accent if s in run.path else "none")
            text(x+20, y+22 if value else y+31, arrow, 20, WHITE, "middle")
            if value:
                text(x+20, y+41, value, 13, WHITE, "middle")
        score, falls, _, _ = metrics(phases["exploring"].history)
        text(left, 365, f"With exploration    /    {score:.2f} reward    /    {falls:.2f} falls per walk", 16, accent)
        for key in curves:
            curves[key].append([mean(getattr(row, key) for row in history[k:k+block])
                                for k in range(0, n, block)])

    text(30, 412, "Start at bottom left. Outlines show the final greedy test. Arrows show best moves, dots mark ties.", 16, MUTED)
    text(30, 438, "Numbers are rounded best Q-values. Brighter tiles have higher values. Red cells are the cliff.", 16, MUTED)
    for col, (key, lines) in enumerate(curves.items()):
        left = 30 + col*565
        text(left, 493, "Training reward" if not col else "Falls per training episode", 21)
        low = min(-1, min(map(min, lines))) if not col else 0
        high = max(1, max(map(max, lines))) if col else 0
        for fraction in (0, 0.5, 1):
            y = 698-177*fraction
            text(left+65, y+5, f"{low+(high-low)*fraction:.1f}", 13, MUTED, "end")
            svg.append(f'<path d="M{left+76} {y} h448" stroke="#354f6b"/>')
        for values, color in zip(lines, COLORS):
            points = []
            for j, value in enumerate(values):
                x = left+76 + j*448/max(1,len(values)-1)
                y = 698-177*(value-low)/(high-low)
                points.append(f"{x:.2f},{y:.2f}")
            svg.append(f'<polyline points="{" ".join(points)}" fill="none" stroke="{color}" stroke-width="3"/>')
            svg.append(f'<circle cx="{x}" cy="{y}" r="4" fill="{color}"/>')
        text(left+76, 724, "Start", 14, MUTED)
        text(left+524, 724, f"Episode {n}", 14, MUTED, "end")
    text(460, 758, "●  Q-learning", 16, GOLD)
    text(620, 758, "●  SARSA", 16, MINT)
    path.write_text("\n".join(svg+["</svg>"]), encoding="utf-8")
