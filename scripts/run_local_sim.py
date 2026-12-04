"""Windows-native CPU MuJoCo launcher for Microduck ONNX policies."""

import os
import queue
import signal
import sys
import threading
import types
from pathlib import Path

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
RL_REPO_DIR = WORKSPACE_ROOT / "repos" / "microduck_rl"
DEFAULT_ONNX = WORKSPACE_ROOT / "models" / "microduck_walk_2000.onnx"
VELSTAND_ONNX = WORKSPACE_ROOT / "models" / "microduck_velstand_1500.onnx"

_ACTIVE_READER: "WindowsKeyReader | None" = None


def _install_posix_stubs_on_windows() -> None:
    if sys.platform != "win32":
        return
    if "termios" not in sys.modules:
        termios_stub = types.ModuleType("termios")
        termios_stub.TCSADRAIN = 1
        termios_stub.tcgetattr = lambda fd: None
        termios_stub.tcsetattr = lambda fd, when, attrs: None
        sys.modules["termios"] = termios_stub
    if "tty" not in sys.modules:
        tty_stub = types.ModuleType("tty")
        tty_stub.setcbreak = lambda fd: None
        sys.modules["tty"] = tty_stub


class WindowsKeyReader:
    """Non-blocking single-keypress reader for Windows consoles + MuJoCo 3D viewer."""

    _EXT_ARROWS = {"H": "up", "P": "down", "M": "right", "K": "left"}
    _GLFW_ARROWS = {265: "up", 264: "down", 262: "right", 263: "left"}

    def __init__(self) -> None:
        self._queue: queue.Queue[str] = queue.Queue()
        self.enabled = sys.stdin.isatty()
        self._stop = threading.Event()

    def __enter__(self):
        global _ACTIVE_READER
        _ACTIVE_READER = self
        if self.enabled:
            threading.Thread(target=self._reader, daemon=True).start()
        return self

    def __exit__(self, *exc):
        global _ACTIVE_READER
        self._stop.set()
        if _ACTIVE_READER is self:
            _ACTIVE_READER = None

    def push_glfw_keycode(self, keycode: int) -> None:
        if keycode in self._GLFW_ARROWS:
            self._queue.put(self._GLFW_ARROWS[keycode])
        elif keycode == 32:
            self._queue.put(" ")
        elif 33 <= keycode <= 126:
            ch = chr(keycode)
            self._queue.put(ch.lower() if ch.isalpha() else ch)

    def _reader(self) -> None:
        import msvcrt
        import time

        while not self._stop.is_set():
            if not msvcrt.kbhit():
                time.sleep(0.02)
                continue
            ch = msvcrt.getwch()
            if ch == "\x03":
                os.kill(os.getpid(), signal.SIGINT)
                return
            if ch in ("\x00", "\xe0"):
                nxt = msvcrt.getwch()
                name = self._EXT_ARROWS.get(nxt)
                if name:
                    self._queue.put(name)
                continue
            self._queue.put(ch.lower() if ch.isalpha() else ch)

    def get_keys(self) -> list[str]:
        keys: list[str] = []
        while True:
            try:
                keys.append(self._queue.get_nowait())
            except queue.Empty:
                return keys


def _wrap_viewer_launch_passive(mujoco_mod) -> None:
    orig_launch = mujoco_mod.viewer.launch_passive

    def _launch_with_keys(*args, **kwargs):
        if "key_callback" not in kwargs:
            def _on_key(keycode: int) -> None:
                if _ACTIVE_READER is not None:
                    _ACTIVE_READER.push_glfw_keycode(keycode)

            kwargs["key_callback"] = _on_key
        return orig_launch(*args, **kwargs)

    mujoco_mod.viewer.launch_passive = _launch_with_keys


def _detect_obs_dim(onnx_path: str) -> int | None:
    try:
        import onnxruntime as ort

        sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
        shape = sess.get_inputs()[0].shape
        if len(shape) >= 2 and isinstance(shape[1], int):
            return shape[1]
    except Exception as exc:
        print(f"[launcher] Warning: could not inspect ONNX input dim ({exc})")
    return None


def _bam_available() -> bool:
    try:
        from bam.model import load_model  # noqa: F401
        from bam.mujoco import MujocoController  # noqa: F401
        return True
    except Exception:
        return False


def main() -> None:
    _install_posix_stubs_on_windows()
    scripts_dir = str(RL_REPO_DIR / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)

    import mujoco
    import mujoco.viewer
    import infer_policy

    if sys.platform == "win32":
        assert hasattr(infer_policy, "TerminalInput"), "infer_policy.TerminalInput not found"
        infer_policy.TerminalInput = WindowsKeyReader
        _wrap_viewer_launch_passive(mujoco)

    argv = sys.argv[1:]
    if "--velstand" in argv:
        argv = [a for a in argv if a != "--velstand"]
        if "--walking" not in argv:
            argv = ["--walking", str(VELSTAND_ONNX), *argv]

    _PATH_FLAGS = (
        "--walking", "--standing", "--sitstand", "--slope",
        "--ground-pick", "--kick-left", "--kick-right", "--roulade",
    )
    for flag in _PATH_FLAGS:
        if flag in argv:
            idx = argv.index(flag)
            if idx + 1 < len(argv):
                argv[idx + 1] = str(Path(argv[idx + 1]).resolve())

    if not any(a in ("--walking", "--standing", "-s", "--sitstand", "-h", "--help") for a in argv):
        argv = ["--walking", str(DEFAULT_ONNX), *argv]

    if "--walking" in argv:
        idx = argv.index("--walking")
        if idx + 1 < len(argv):
            onnx_file = argv[idx + 1]
            obs_dim = _detect_obs_dim(onnx_file)
            if obs_dim == 61 and "--new-cmd-obs" not in argv:
                argv.append("--new-cmd-obs")

    if "--no-bam" not in argv and not _bam_available():
        print("[launcher] bam not available; falling back to --no-bam XML PD actuators")
        argv.append("--no-bam")

    sys.argv = [str(RL_REPO_DIR / "scripts" / "infer_policy.py"), *argv]
    os.chdir(RL_REPO_DIR)

    print("============================================================")
    print("  Microduck 本地 CPU MuJoCo 试驾启动器 (Windows)")
    print("  ✅ 在【3D 仿真窗口】或【本黑色控制台】直接按键盘都有效！")
    print("  ↑ / ↓ : 前进 / 后退      ← / → : 左移 / 右移")
    print("  a / e : 原地左转 / 右转  空格  : 速度归零（原地站稳）")
    print("  p     : 随机踢一脚测抗摔 h     : 切换控头模式")
    print("  q     : 退出仿真")
    print("============================================================")

    try:
        infer_policy.main()
    except Exception:
        import traceback

        traceback.print_exc()
        if sys.stdin.isatty():
            input("\n按回车键关闭窗口...")
        raise


if __name__ == "__main__":
    main()
