"""Start FORM on Windows without a console window."""

import ctypes
import os
from pathlib import Path
import subprocess
import tempfile


ROOT = Path(__file__).resolve().parent
PYTHON = ROOT / ".venv" / "Scripts" / "python.exe"
PYTHONW = PYTHON.with_name("pythonw.exe")
MODULES = ("numpy", "cv2", "mediapipe", "jax", "jaxlib", "PIL", "pyttsx3", "torch")


def dependencies_ready():
    if not PYTHON.is_file() or not PYTHONW.is_file():
        return False
    probe = (
        "from importlib.util import find_spec; import sys; "
        "sys.exit(not all(find_spec(module) for module in sys.argv[1:]))"
    )
    result = subprocess.run(
        [str(PYTHON), "-B", "-c", probe, *MODULES], cwd=ROOT,
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        creationflags=subprocess.CREATE_NO_WINDOW,
    )
    return result.returncode == 0


def wait_for_install(process):
    try:
        import tkinter as tk
        from tkinter import ttk
    except ImportError:
        return process.wait()
    try:
        window = tk.Tk()
    except tk.TclError:
        return process.wait()

    window.title("FORM 설치")
    window.resizable(False, False)
    window.protocol("WM_DELETE_WINDOW", lambda: None)
    content = ttk.Frame(window, padding=20)
    content.pack(fill="both", expand=True)
    ttk.Label(content, text="첫 실행에 필요한 패키지를 설치하고 있습니다.\n설치가 끝나면 FORM이 자동으로 열립니다.").pack(anchor="w")
    progress = ttk.Progressbar(content, mode="indeterminate", length=300)
    progress.pack(fill="x", pady=(12, 0))
    progress.start()

    def check_install():
        if process.poll() is None:
            window.after(250, check_install)
        else:
            window.destroy()

    window.after(250, check_install)
    window.mainloop()
    return process.wait()


def show_error(message):
    ctypes.windll.user32.MessageBoxW(None, message, "FORM 시작 오류", 0x10)


def main():
    if not dependencies_ready():
        with tempfile.NamedTemporaryFile(prefix="FORM-install-", suffix=".log", delete=False) as log:
            command = [os.environ.get("COMSPEC", "cmd.exe"), "/d", "/c", "INSTALL.bat", "--no-pause"]
            with subprocess.Popen(
                command, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log,
                stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NO_WINDOW,
                env={**os.environ, "PIP_NO_INPUT": "1"},
            ) as installer:
                status = wait_for_install(installer)
            if status != 0 or not dependencies_ready():
                show_error(f"설치를 완료하지 못했습니다.\nPython 3.11/3.12와 설치 로그를 확인해 주세요.\n\n{log.name}")
                return 1

    with tempfile.NamedTemporaryFile(prefix="FORM-run-", suffix=".log", delete=False) as log:
        result = subprocess.run(
            [str(PYTHONW), "-m", "prototype.live_app"], cwd=ROOT,
            stdout=log, stderr=subprocess.STDOUT,
        )
        if result.returncode != 0:
            show_error(f"FORM을 실행하지 못했습니다.\n\n실행 로그: {log.name}")
        return result.returncode


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except OSError as error:
        show_error(f"FORM 시작 파일을 실행하는 중 오류가 발생했습니다.\n\n{error}")
        raise SystemExit(1)
