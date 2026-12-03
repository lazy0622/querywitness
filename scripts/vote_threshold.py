"""Release-threshold trade-off for five-sample voting, rebuilt from saved predictions.

Reads runs/steplimit-c/predictions.jsonl (method C, 500 questions). A question is
released automatically when at least k of 5 samples return the same execution
result and the selected sample has no risk signal; everything else goes to review.
Writes docs/results/vote_threshold.svg and prints a Markdown table.
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = 5


def load(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def curve(rows):
    points = []
    for votes in range(1, SAMPLES + 1):
        released = [r for r in rows if r["rule_reason"] is None and r["vote_group_size"] >= votes]
        correct = sum(bool(r["correct"]) for r in released)
        points.append({
            "votes": votes, "released": len(released), "review": len(rows) - len(released),
            "correct": correct, "accuracy": correct / len(released) if released else 0.0,
        })
    return points


def svg(points, total):
    width, height, left, top, bottom = 560, 300, 56, 24, 52
    plot_w, plot_h = width - left - 24, height - top - bottom
    x = lambda i: left + plot_w * i / (len(points) - 1)
    y = lambda v: top + plot_h * (1 - v)
    def line(key, color):
        coords = " ".join(f"{x(i):.1f},{y(p[key]):.1f}" for i, p in enumerate(points))
        dots = "".join(f'<circle cx="{x(i):.1f}" cy="{y(p[key]):.1f}" r="3.5" fill="{color}"/>' for i, p in enumerate(points))
        return f'<polyline points="{coords}" fill="none" stroke="{color}" stroke-width="2.5"/>{dots}'
    for p in points:
        p["release_rate"] = p["released"] / total
    grid = "".join(
        f'<line x1="{left}" x2="{left + plot_w}" y1="{y(v):.1f}" y2="{y(v):.1f}" stroke="#d9dde5"/>'
        f'<text x="{left - 8}" y="{y(v) + 4:.1f}" text-anchor="end">{int(v * 100)}%</text>'
        for v in (0, 0.25, 0.5, 0.75, 1)
    )
    ticks = "".join(
        f'<text x="{x(i):.1f}" y="{top + plot_h + 20}" text-anchor="middle"'
        f'{" font-weight=\"700\"" if p["votes"] == 4 else ""}>≥{p["votes"]}/5</text>'
        for i, p in enumerate(points)
    )
    marker = x(3)
    return f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" font-family="system-ui, sans-serif" font-size="12" fill="#3b4252">
<title>五样本投票的放行门槛取舍</title>
{grid}
<line x1="{marker:.1f}" x2="{marker:.1f}" y1="{top}" y2="{top + plot_h}" stroke="#9aa3b5" stroke-dasharray="4 4"/>
<text x="{marker + 6:.1f}" y="{top + 12}">问数台默认</text>
{line("accuracy", "#2a6fdb")}{line("release_rate", "#d9822b")}
{ticks}
<text x="{left + plot_w / 2:.1f}" y="{height - 8}" text-anchor="middle">自动放行所需的一致票数</text>
<rect x="{left + 8}" y="{top + plot_h - 44}" width="10" height="10" fill="#2a6fdb"/><text x="{left + 24}" y="{top + plot_h - 35}">放行题准确率</text>
<rect x="{left + 8}" y="{top + plot_h - 26}" width="10" height="10" fill="#d9822b"/><text x="{left + 24}" y="{top + plot_h - 17}">自动放行比例</text>
</svg>
'''


def main():
    rows = load(ROOT / "runs/steplimit-c/predictions.jsonl")
    points = curve(rows)
    (ROOT / "docs/results/vote_threshold.svg").write_text(svg(points, len(rows)), encoding="utf-8", newline="\n")
    print("| 放行门槛 | 自动放行 | 转人工 | 放行题答对 | 放行题准确率 |")
    print("| --- | ---: | ---: | ---: | ---: |")
    for p in points:
        print(f"| ≥{p['votes']}/5 票一致 | {p['released']}（{p['released'] / len(rows):.1%}） | {p['review']} | {p['correct']} | {p['accuracy']:.1%} |")
    return 0


if __name__ == "__main__":
    sys.exit(main())
