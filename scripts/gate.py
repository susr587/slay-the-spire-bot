"""Check the staged tree, including the exact source used by the tests."""
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
FEATURES = {"stats_summary.py", "tools_registry.py", "test_lab6.py"}
REPORT = "氛围报告06-约束与门禁.md"
SECRET = re.compile(
    r"(?i)(?:\b(?:api_key|token|password|secret)\s*[:=]\s*['\"][^'\"]+"
    r"|-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----|sk-[\w-]{20,})"
)


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def main():
    raw = git("diff", "--cached", "--name-only", "--no-renames", "-z")
    files = set(raw.decode("utf-8").split("\0")) - {""}
    for name in sorted(files):
        if name not in FEATURES | {REPORT}:
            print("[BLOCK] outside scope:", name)
            return 1
        mode = git("ls-files", "--stage", "--", name)
        if not mode.startswith(b"100644 "):
            print("[BLOCK] deletion or special file:", name)
            return 1
        data = git("show", ":" + name).decode("utf-8-sig")
        for line, content in enumerate(data.splitlines(), 1):
            if SECRET.search(content):
                print(f"[BLOCK] possible secret at {name}:{line}")
                return 1
    if REPORT in files and len(files) > 1:
        print("[BLOCK] commit report separately")
        return 1
    print("[PASS] scope + secret scan", flush=True)
    env = dict(os.environ, PYTHONUTF8="1")
    env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env["PATH"]
    with tempfile.TemporaryDirectory() as tmp:
        git("checkout-index", "--all", "--prefix=" + Path(tmp).as_posix() + "/")
        result = subprocess.run(["cmd.exe", "/d", "/c", "check_all.bat"], cwd=tmp, env=env)
        if result.returncode:
            print("[BLOCK] check_all.bat")
            return 1
        result = subprocess.run([sys.executable, "-m", "unittest", "-v", "test_lab6"],
                                cwd=tmp, env=env)
        if result.returncode:
            print("[BLOCK] test_lab6")
            return 1
    print("[PASS] gate")
    return 0


if __name__ == "__main__":
    sys.exit(main())
