import json
import subprocess
import sys

from PIL import Image


def test_offline_demo(tmp_path):
    subprocess.run([sys.executable, "-m", "tactiq.demo", "--output", str(tmp_path)], check=True)
    data = json.loads((tmp_path / "simulation.json").read_text())
    assert data["synthetic"]
    graph = data["reference_graph"]
    assert len(graph) == 33 and len(graph[0]["edges"]) == 55
    a, b = data["runs"].values()
    assert a["path"]["trace"][0] == b["path"]["trace"][0]
    assert a["path"]["steps"][0]["x"] == b["path"]["steps"][0]["x"]
    assert all(not run["metrics"]["errors"] and run["path"]["events"] for run in (a,b))
    for name in ["graph", "corner", "frame-0", "frame-32"]:
        with Image.open(tmp_path / (name + ".png")) as image:
            assert image.size == (1440, 810)
    assert "frame-0.png" in (tmp_path / "studio.html").read_text()
