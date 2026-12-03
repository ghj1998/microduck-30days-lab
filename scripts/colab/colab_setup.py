import os
import shutil
import subprocess

home = os.path.expanduser("~")
env = os.environ.copy()
env["PATH"] = f"{home}/.local/bin:{home}/.cargo/bin:/usr/local/bin:" + env.get("PATH", "")
env["UV_HTTP_TIMEOUT"] = "600"

def find_uv():
    for cand in [shutil.which("uv", path=env["PATH"]), f"{home}/.local/bin/uv", f"{home}/.cargo/bin/uv", "/usr/local/bin/uv"]:
        if cand and os.path.exists(cand):
            return cand
    return None

uv_bin = find_uv()
if not uv_bin:
    print("[setup] Installing uv via pip...")
    subprocess.run(["python3", "-m", "pip", "install", "-q", "uv"], check=True, env=env)
    uv_bin = find_uv() or "uv"

print(f"[setup] Using uv: {uv_bin}")
subprocess.run([uv_bin, "--version"], check=True, env=env)

repo_dir = "/content/microduck_rl"
if not os.path.exists(repo_dir):
    print("[setup] Cloning pollen-robotics/microduck_rl...")
    subprocess.run(["git", "clone", "https://github.com/pollen-robotics/microduck_rl.git", repo_dir], check=True, env=env)
else:
    print("[setup] Repo already exists.")

print("[setup] Running uv sync (this downloads ~2GB wheels, please wait)...")
subprocess.run([uv_bin, "sync"], cwd=repo_dir, check=True, env=env)

print("[setup] Checking train CLI logger options...")
res = subprocess.run([uv_bin, "run", "train", "Mjlab-Velocity-Flat-MicroDuck", "--help"], cwd=repo_dir, capture_output=True, text=True, env=env)
for line in res.stdout.splitlines():
    if any(k in line.lower() for k in ("logger", "wandb", "max_iterations", "max-iterations", "num-envs", "num_envs")):
        print(line)
print("[setup] DONE!")
