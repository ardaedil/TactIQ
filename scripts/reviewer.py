"""Build a local, offline reviewer from a user-supplied review queue."""
import argparse
import json
from importlib.resources import files
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("queue", type=Path)
parser.add_argument("--output", type=Path, default=Path("outputs/review.html"))
args = parser.parse_args()
rows = json.loads(args.queue.read_text(encoding="utf8"))["queue"]
if not rows or any(len(r[k]) != 126 for r in rows for k in ("z", "frames", "ball")):
    parser.error("Expected nonempty 25 Hz windows of 126 frames")
payload = json.dumps(rows, allow_nan=False).replace("<", "\\u003c")
html = files("tactiq.setpiece").joinpath("review14.html").read_text(encoding="utf8")
args.output.parent.mkdir(parents=True, exist_ok=True)
args.output.write_text(html.replace("__QUEUE__", payload), encoding="utf8")
