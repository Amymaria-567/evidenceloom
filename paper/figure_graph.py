"""Fig. 2: the knowledge graph that the web page draws for one saved report.

Run: python paper/figure_graph.py <report id> [output.png]

The page's own drawing code is used, in the light "clean" theme, and photographed with Microsoft Edge.
"""
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

from PIL import Image, ImageChops

HERE = Path(__file__).parent
ROOT = HERE.parent
EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"

run = json.loads((ROOT / "data" / "runs" / f"{sys.argv[1]}.json").read_text(encoding="utf-8"))
out = Path(sys.argv[2]) if len(sys.argv) > 2 else HERE / "figures" / "knowledge_graph.png"
page = (ROOT / "research_platform" / "static" / "index.html").read_text(encoding="utf-8")
assert page.count("\nbegin();\n") == 1
for n in run["graph"]["nodes"]:      # some publishers leave markup such as <sub> in their titles
    if n.get("title"):
        n["title"] = re.sub(r"</?(?:sub|sup|i|b|em)>", "", n["title"])
data = json.dumps(run).replace("</", "<\\/")
page = page.replace("\nbegin();\n", f"""
const RUN = {data};
document.documentElement.dataset.theme = "clean";
index(RUN);
const drawn = network(RUN), net = drawn.querySelector(".net"), legend = drawn.querySelector(".legend");
document.body.replaceChildren(net, legend);
document.body.style.cssText = "background:#fff;margin:0;padding:12px;width:1000px";
legend.style.cssText = "justify-content:center;font-size:17px;color:#172033;margin-top:14px";
""")
with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
    source, shot = Path(tmp) / "graph.html", Path(tmp) / "graph.png"
    source.write_text(page, encoding="utf-8")
    subprocess.run([EDGE, "--headless=new", "--disable-gpu", "--no-first-run", f"--user-data-dir={tmp}\\profile", "--hide-scrollbars",
                    "--force-device-scale-factor=2.5", "--window-size=1000,1400", f"--screenshot={shot}", source.as_uri()],
                   check=True, timeout=60, capture_output=True)
    image = Image.open(shot).convert("RGB")
box = ImageChops.difference(image, Image.new("RGB", image.size, "white")).getbbox()
image.crop((max(box[0] - 10, 0), max(box[1] - 10, 0), box[2] + 10, box[3] + 10)).save(out)
print("Saved", out, Image.open(out).size)
