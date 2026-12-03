import glob
import os
import re
import subprocess

ps = subprocess.getoutput("pgrep -af 'Mjlab-Velocity-Flat-MicroDuck' || true").strip()
is_running = bool(ps)
print(f"STATUS={'RUNNING' if is_running else 'FINISHED'}")
if ps:
    print(f"PID_INFO={ps.splitlines()[0]}")

gpu = subprocess.getoutput("nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total --format=csv,noheader")
print(f"GPU={gpu}")

ckpts = glob.glob("/content/microduck_rl/logs/**/model_*.pt", recursive=True)
def _iter_num(p):
    m = re.search(r"model_(\d+)\.pt$", p)
    return int(m.group(1)) if m else -1
ckpts.sort(key=_iter_num)
print("CKPTS=" + ",".join(ckpts))
if ckpts:
    print(f"LATEST_CKPT={ckpts[-1]}")

if os.path.exists("/content/train.log"):
    print("=== TAIL /content/train.log ===")
    print(subprocess.getoutput("tail -n 35 /content/train.log"))
else:
    print("NO_LOG")
