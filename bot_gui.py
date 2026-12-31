"""
杀戮尖塔 Bot 控制台（tkinter 窗口壳）
============================================================
把 slay_the_spire_bot.py 作为子进程启动/停止，
实时滚动显示 bot.log，双击本文件或"启动Bot.bat"即可打开。

用法：
    python bot_gui.py        （或直接双击 启动Bot.bat）

按钮说明：
    [开始运行]  启动 bot 子进程（不弹黑窗口，日志看本界面）
    [停止]      结束 bot 进程（游戏内按 ESC 也能停，效果一样）
    [清空日志]  只清空界面显示，不动 bot.log 文件
============================================================
"""
import os
import queue
import subprocess
import sys
import threading
import tkinter as tk
from tkinter import scrolledtext, ttk

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
BOT_SCRIPT = os.path.join(BASE_DIR, "slay_the_spire_bot.py")
LOG_FILE = os.path.join(BASE_DIR, "bot.log")

# Windows 下不弹出控制台黑窗口
CREATE_NO_WINDOW = 0x08000000 if sys.platform == "win32" else 0

STATUS_RUNNING = {"text": "● 运行中", "fg": "#2e7d32"}
STATUS_STOPPED = {"text": "○ 已停止", "fg": "#9e9e9e"}


class BotGUI:
    def __init__(self, root: tk.Tk):
        self.root = root
        root.title("杀戮尖塔 Bot 控制台")
        root.geometry("760x520")
        root.minsize(560, 380)

        self.proc: subprocess.Popen | None = None
        self.log_queue: queue.Queue[str] = queue.Queue()
        self.tail_stop = threading.Event()

        # ---- 顶部：状态 + 按钮 ----
        top = ttk.Frame(root, padding=(10, 8))
        top.pack(fill="x")

        self.status = tk.Label(top, text=STATUS_STOPPED["text"],
                               fg=STATUS_STOPPED["fg"],
                               font=("Microsoft YaHei", 11, "bold"))
        self.status.pack(side="left")

        self.btn_start = ttk.Button(top, text="开始运行", command=self.start)
        self.btn_start.pack(side="right", padx=(6, 0))
        self.btn_stop = ttk.Button(top, text="停止", command=self.stop,
                                   state="disabled")
        self.btn_stop.pack(side="right", padx=(6, 0))
        ttk.Button(top, text="清空日志", command=self.clear_log).pack(
            side="right")

        tip = ttk.Label(
            root, foreground="#757575",
            text="提示：先启动游戏进入任意界面再点【开始运行】；"
                 "游戏内按 ESC 也会停止 bot。")
        tip.pack(fill="x", padx=12)

        # ---- 日志区 ----
        self.txt = scrolledtext.ScrolledText(
            root, font=("Consolas", 9), bg="#1e1e1e", fg="#d4d4d4",
            state="disabled", wrap="word")
        self.txt.pack(fill="both", expand=True, padx=10, pady=(4, 10))

        # 启动时先显示历史日志的最后一段
        self._load_history()

        # 后台轮询：日志队列 + 进程存活状态
        self.root.after(200, self._poll)

    # ------------------------------------------------ 启动 / 停止
    def start(self):
        if self.proc and self.proc.poll() is None:
            return
        if not os.path.exists(BOT_SCRIPT):
            self._append("!! 找不到 slay_the_spire_bot.py，"
                         "请把本程序和它放在同一目录\n")
            return
        self._append("—— 启动 bot ——\n")
        with open(LOG_FILE, "a", encoding="utf-8") as history:
            offset = history.tell()
        self.proc = subprocess.Popen(
            [os.path.join(os.path.dirname(sys.executable), "python.exe"), "-X", "utf8", BOT_SCRIPT, "--stdin-stop"],
            stdin=subprocess.PIPE,
            cwd=BASE_DIR,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            creationflags=CREATE_NO_WINDOW,
        )
        threading.Thread(target=self._read_errors, args=(self.proc.stderr,), daemon=True).start()
        self._set_status(True)
        self.btn_start.config(state="disabled")
        self.btn_stop.config(state="normal")
        # 日志跟随线程
        self.tail_stop.set()
        self.tail_stop = threading.Event()
        threading.Thread(target=self._tail_log, args=(self.tail_stop, offset), daemon=True).start()

    def _read_errors(self, stream):
        with stream:
            for line in stream:
                if b"[INFO]" not in line and b"[WARNING]" not in line:
                    self.log_queue.put(line.decode("utf-8", errors="replace"))

    def stop(self):
        if self.proc and self.proc.poll() is None:
            try:
                self.proc.stdin.close()
            except OSError:
                pass
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
            self._append("—— bot 已停止 ——\n")
        self._on_exited()

    # ------------------------------------------------ 日志
    def _tail_log(self, stop, offset):
        """跟随 bot.log 增量读取，塞进队列（GUI 线程再取）"""
        try:
            with open(LOG_FILE, encoding="utf-8", errors="replace") as f:
                f.seek(offset)     # 只看启动之后的新日志
                while not stop.is_set():
                    line = f.readline()
                    if line:
                        self.log_queue.put(line)
                    else:
                        # 进程也退了就结束跟随
                        if not self.proc or self.proc.poll() is not None:
                            break
                        stop.wait(0.25)
        except OSError:
            pass

    def _load_history(self):
        """打开窗口时先展示日志文件末尾 30 行，方便看上次跑到哪了"""
        try:
            with open(LOG_FILE, encoding="utf-8", errors="replace") as f:
                lines = f.readlines()[-30:]
            for ln in lines:
                self._append(ln)
        except OSError:
            self._append("（还没有 bot.log，点【开始运行】后这里会显示日志）\n")

    def _poll(self):
        """GUI 线程：取日志 + 检查子进程是否已退出（ESC 停止等情况）"""
        while True:
            try:
                line = self.log_queue.get_nowait()
            except queue.Empty:
                break
            self._append(line)
        if self.proc and self.proc.poll() is not None:
            self._append(f"进程退出码 {self.proc.returncode}\n")
            self._on_exited()
        self.root.after(200, self._poll)

    # ------------------------------------------------ 界面小工具
    def _append(self, line: str):
        self.txt.config(state="normal")
        self.txt.insert("end", line if line.endswith("\n") else line + "\n")
        # 限制行数，防止长跑内存涨爆
        if float(self.txt.index("end-1c").split(".")[0]) > 3000:
            self.txt.delete("1.0", "500.0")
        self.txt.see("end")
        self.txt.config(state="disabled")

    def clear_log(self):
        self.txt.config(state="normal")
        self.txt.delete("1.0", "end")
        self.txt.config(state="disabled")

    def _set_status(self, running: bool):
        s = STATUS_RUNNING if running else STATUS_STOPPED
        self.status.config(text=s["text"], fg=s["fg"])

    def _on_exited(self):
        self.proc = None
        self._set_status(False)
        self.btn_start.config(state="normal")
        self.btn_stop.config(state="disabled")

    def on_close(self):
        self.tail_stop.set()
        self.stop()
        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    try:                                  # Windows 上有高 DPI 缩放时更清晰
        from ctypes import windll
        windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass
    gui = BotGUI(root)
    root.protocol("WM_DELETE_WINDOW", gui.on_close)
    root.mainloop()
