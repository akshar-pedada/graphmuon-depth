"""Unpacks the results stored in the executed notebook into results/, with all figures.

    python tools/extract_results.py [notebook]
"""
import base64
import gzip
import json
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
nb = json.loads(pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ROOT / "graphmuon_depth.ipynb").read_text(encoding="utf8"))
text = "".join("".join(o.get("text", [])) for c in nb["cells"] for o in c.get("outputs", []))
m = re.search(r"RESULTS_BEGIN(\S+?)RESULTS_END", text)
if not m:
    raise SystemExit("No exported results found. Run the last code cell, then save the notebook.")
pack = json.loads(gzip.decompress(base64.b64decode(m.group(1))))
out = ROOT / ("results_quick" if pack["quick"] else "results")
out.mkdir(exist_ok=True)
with open(out / f"runs_{pack['dataset']}.jsonl", "w") as f:
    f.writelines(json.dumps(r) + "\n" for r in pack["runs"])
for k in ("first", "trace"):
    (out / f"{k}_{pack['dataset']}.json").write_text(json.dumps(pack[k]))
n = 0
for c in nb["cells"]:
    for o in c.get("outputs", []):
        if "image/png" in o.get("data", {}):
            n += 1
            (out / f"{pack['dataset']}_figure_{n}.png").write_bytes(base64.b64decode("".join(o["data"]["image/png"])))
print(f"{len(pack['runs'])} runs and {n} figures written to {out.name}/ (device: {pack['device']}, quick: {pack['quick']})")
