import glob
import os
import re
import subprocess

ckpts = glob.glob("/content/microduck_rl/logs/**/model_*.pt", recursive=True)
if not ckpts:
    raise SystemExit("No model_*.pt found in /content/microduck_rl/logs")

def _iter_num(p):
    m = re.search(r"model_(\d+)\.pt$", p)
    return int(m.group(1)) if m else -1

latest = max(ckpts, key=_iter_num)
print(f"[export] Latest checkpoint: {latest}")

out_onnx = "/content/microduck_rl/output.onnx"
cmd = [
    "/usr/local/bin/uv", "run", "scripts/export.py",
    "Mjlab-Velocity-Flat-MicroDuck",
    "--checkpoint-file", latest,
    "--onnx-file", out_onnx,
]
print("[export] Running:", " ".join(cmd))
subprocess.run(cmd, cwd="/content/microduck_rl", check=True)
if not os.path.exists(out_onnx):
    raise SystemExit("output.onnx not created!")
print(f"[export] SUCCESS: {out_onnx} ({os.path.getsize(out_onnx)} bytes)")
