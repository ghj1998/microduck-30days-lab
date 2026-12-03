import os
import subprocess
import time

env = os.environ.copy()
env["WANDB_MODE"] = "disabled"
env["PYTHONUNBUFFERED"] = "1"

cmd = [
    "/usr/local/bin/uv", "run", "train", "Mjlab-Velocity-Flat-MicroDuck",
    "--env.scene.num-envs", "4096",
    "--agent.max-iterations", "2000",
    "--agent.logger", "tensorboard",
]
logf = open("/content/train.log", "w")
proc = subprocess.Popen(
    cmd,
    cwd="/content/microduck_rl",
    env=env,
    stdin=subprocess.DEVNULL,
    stdout=logf,
    stderr=subprocess.STDOUT,
    start_new_session=True,
)
time.sleep(3)
print(f"[train] Launched detached PID={proc.pid}, poll={proc.poll()}")
