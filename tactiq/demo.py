"""Offline synthetic corner using the production graph, solver and contact resolver."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .setpiece.joint_environment import metrics, play
from .setpiece.temporal_graph import build

POLICIES = {"man": "Persistent marking", "balanced": "Balanced coverage"}


def experiment():
    attackers = np.array([[91., 30.], [95., 33.], [99., 37.], [96., 39.]])
    defenders = np.array([[99., 34.], [96., 37.], [100., 30.], [102., 38.],
                          [93., 32.], [102., 35.]])
    runs = {}
    for policy in POLICIES:
        run = play(attackers, defenders, [104., 34.], policy, 13)
        score = metrics(run)
        if score["errors"]:
            raise ValueError(score["errors"])
        runs[policy] = {"path": run, "metrics": score}
    reference = runs["man"]["path"]
    teams = {str(i): int(i >= reference["cut"]) for i in range(11)}
    samples = {i: {"ids": dict(zip(teams, step["x"])), "q": 1.0}
               for i, step in enumerate(reference["steps"])}
    return {"synthetic": True, "reference_graph": build(samples, teams, fps=10), "runs": runs}


def render(data, frame=32):
    image = Image.new("RGB", (1440, 810), "#0c1924")
    pen = ImageDraw.Draw(image)
    white, mint, amber = "#f3f7fa", "#6ce3d1", "#ffc574"

    def text(x, y, message, size, color=white):
        pen.text((x, y), message, fill=color, font=ImageFont.load_default(size))

    text(52, 28, "TactIQ    /    SYNTHETIC CORNER", 23, mint)
    text(52, 68, "One delivery, two defensive responses", 47)
    for side, (key, title) in enumerate(POLICIES.items()):
        run = data["runs"][key]["path"]
        score = data["runs"][key]["metrics"]
        left = 50 + 686 * side
        pen.rounded_rectangle((left, 155, left+652, 708), 18, "#162d39")
        text(left+25, 175, title, 31)

        def xy(p):
            return left+326+(p[1]-34)*27, 260+(105-p[0])*21

        for width, depth in [(11, 0), (9.16, 5.5), (3.66, -1.5)]:
            pen.line([xy([105, 34-width]), xy([105-depth, 34-width]),
                      xy([105-depth, 34+width]), xy([105, 34+width])], "#53717b", 2)
        steps = run["steps"][:frame+1]
        event = run["events"][0]
        trace = [xy(p[1:]) for p in run["trace"] if p[0] <= steps[-1]["t"] and
                 88 < p[1] <= 105 and 23 < p[2] < 45]
        if len(trace) > 1:
            pen.line(trace, white, 3)
        if frame == 0:
            for edge in data["reference_graph"][0]["edges"]:
                if edge["gap"] < 5.0:
                    pen.line([xy(steps[0]["x"][int(i)]) for i in edge["pair"]], "#607d89", 2)
        for i, point in enumerate(steps[-1]["x"]):
            color = mint if i < run["cut"] else amber
            if len(steps) > 1:
                pen.line([xy(s["x"][i]) for s in steps], color, 2)
            x, y = xy(point)
            pen.ellipse((x-8, y-8, x+8, y+8), color, "#0c1924", 2)
        for touch in run["events"]:
            if touch["t"] <= steps[-1]["t"]:
                x, y = xy(touch["xyz"])
                pen.ellipse((x-15, y-15, x+15, y+15), outline=white, width=3)
        pen.rectangle((left+12, 600, left+640, 690), "#162d39")
        text(left+25, 617, f"First touch   /   {event['kind']} at {event['t']:.2f} s", 22)
        text(left+25, 658, f"Exposure  {score['exposure']:.2f}      Travel  {score['travel']:.1f} m", 23, mint)
    text(52, 743, "Mint defenders     /     Amber attackers     /     White ball path and contacts     /     Plan view", 24)
    return image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/demo"))
    out = parser.parse_args().output
    out.mkdir(parents=True, exist_ok=True)
    data = experiment()
    (out/"simulation.json").write_text(json.dumps(data, allow_nan=False), encoding="utf8")
    render(data, 0).save(out/"graph.png")
    render(data).save(out/"corner.png")
    for name, result in data["runs"].items():
        m = result["metrics"]
        print(f"{name:10}  exposure {m['exposure']:.3f}   travel {m['travel']:.2f} m")
    # Only static local filenames enter this HTML. No remote scripts or user data.
    for i in range(33):
        render(data, i).save(out/f"frame-{i}.png")
    (out/"studio.html").write_text(
        """<!doctype html><meta charset="utf-8"><title>TactIQ synthetic replay</title>
<style>body{margin:2% auto;background:#0c1924;color:white;max-width:1200px;font:18px system-ui}
img,input{width:100%}</style>
<img src="frame-0.png" alt="Synthetic corner comparison">
<label>Replay time <output>0.0 s</output>
<input type="range" min="0" max="32" value="0"></label>
<p>Graph edges at setup connect players within five metres. Metrics summarize the full run.</p>
<script>document.querySelector('input').oninput=function(){
document.querySelector('img').src='frame-'+this.value+'.png'
document.querySelector('output').textContent=(this.value/10).toFixed(1)+' s'
}</script>""", encoding="utf8")
    print(out.resolve())


if __name__ == "__main__":
    main()
