# -*- coding: utf-8 -*-
"""连续多局稳定性测试驱动：启动 bot 跑 N 局，自动汇总并生成稳定性判定报告。

用法（需先打开杀戮尖塔游戏窗口）：
  python stability_test.py                     # 默认跑 5 局，最多 60 分钟
  python stability_test.py --battles 10        # 跑 10 局
  python stability_test.py --dry               # 只做前置检测，不启动 bot
  python stability_test.py --timeout-min 30    # 30 分钟没跑完就停止并出报告

判定标准（对应报告五"下一步"）：
  - 局数达标：跑满 --battles 局
  - 无崩溃：bot 进程中途异常退出记为失败，并摘录 bot.log 末尾
  - 30 秒/局目标：统计达成率
  - 目标重试率、盲打降级率、OCR 异常总数
"""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

# 不替换 stdout 对象（避免与 bot/stats_summary 模块的包装互相关闭底层流）
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

HERE = Path(__file__).with_name
BOT_SCRIPT = HERE("slay_the_spire_bot.py")
LOG_FILE = HERE("bot.log")
DEFAULT_STATS = HERE("combat_stats.jsonl")
REPORT_FILE = HERE("stability_report.md")
POLL_SEC = 5.0

import stats_summary as ss  # 复用统计口径（轻量，仅标准库）


def count_records(path):
    """统计 jsonl 有效行数（坏行跳过，与 stats_summary 口径一致）。"""
    if not path.exists():
        return 0
    return len(ss.load_records(path))


def log_tail(path, lines=15):
    if not path.exists():
        return "(无 bot.log)"
    return "\n".join(path.read_text(encoding="utf-8", errors="replace")
                     .splitlines()[-lines:])


def _find_game_titles():
    """ctypes 枚举顶层窗口标题（不导入 bot 模块——bot 顶部会包装 stdout，
    双重包装会让旧 wrapper 在 GC 时关闭底层流）。
    返回 (精确命中列表, 疑似命中列表)。"""
    loose_keys = ("spire", "尖塔")
    exact_keys = ("slay the spire", "杀戮尖塔")   # 与 bot 的 _GAME_TITLE_EXACT 一致
    self_keys = ("控制台", "bot 控制台")
    exact, loose = [], []
    if sys.platform != "win32":
        return ["(非 Windows，跳过检测)"], []
    import ctypes
    user32 = ctypes.windll.user32
    proc_type = ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p,
                                   ctypes.c_void_p)
    def cb(hwnd, _):
        n = user32.GetWindowTextLengthW(hwnd)
        if n:
            buf = ctypes.create_unicode_buffer(n + 1)
            user32.GetWindowTextW(hwnd, buf, n + 1)
            t = buf.value.lower()
            if any(k in t for k in self_keys):
                return True   # 排除本项目自己的 GUI 窗口
            if t in exact_keys:
                exact.append(buf.value)
            elif any(k in t for k in loose_keys):
                loose.append(buf.value)
        return True
    user32.EnumWindows(proc_type(cb), 0)
    return exact, loose


def precheck():
    """前置检测：游戏窗口是否可定位。精确命中才放行，
    疑似命中时给出提示让用户自行确认（IDE 标题也可能含 spire）。"""
    exact, loose = _find_game_titles()
    if exact:
        print(f"✓ 已找到游戏窗口：{exact[0]}")
        return True
    if loose:
        print("⚠ 未精确命中，但发现疑似相关窗口：")
        for t in loose[:5]:
            print(f"    {t}")
        print("  若游戏确实已启动，可无视此提示直接运行 bot 验证。")
        return False
    print("✗ 未找到杀戮尖塔游戏窗口——请先启动游戏（任意界面均可），"
          "再运行本脚本。")
    return False


def run_test(battles, timeout_min, stats_file):
    baseline = count_records(stats_file)
    print(f"基线：已有 {baseline} 局记录，目标再跑 {battles} 局，"
          f"超时 {timeout_min} 分钟")

    proc = subprocess.Popen(
        [sys.executable, "-X", "utf8", str(BOT_SCRIPT), "--stdin-stop"],
        stdin=subprocess.PIPE, cwd=str(BOT_SCRIPT.parent),
        env={**os.environ, "SLAY_STATS_FILE": str(stats_file.resolve())},
    )
    deadline = time.time() + timeout_min * 60
    reached, crashed = False, False
    try:
        while time.time() < deadline:
            if count_records(stats_file) - baseline >= battles:
                reached = True
                break
            if proc.poll() is not None:
                crashed = proc.returncode not in (0, 2)
                break
            time.sleep(0.5)
    finally:
        proc.stdin.close()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.terminate()
            proc.wait()
            crashed = True
        if proc.returncode not in (0, 2):
            crashed = True
    return baseline, reached, crashed


def write_report(baseline, records, reached, crashed, battles):
    s = ss.summarize(records)
    n = len(records)
    checks = [
        ("局数达标", f"{n}/{battles} 局", reached),
        ("无崩溃", "bot 正常退出" if not crashed else "bot 中途异常退出",
         not crashed),
    ]
    if s:
        checks += [
            ("30秒目标", f"{s['on_target']}/{s['n']} 局"
             f"（{s['on_target_rate']:.0f}%）", s["on_target"] == s["n"]),
            ("目标重试率 ≤ 15%", f"{s['retry_rate']:.1f}%", s["retry_rate"] <= 15),
            ("盲打降级 = 0 局", f"{s['blind_n']} 局", s["blind_n"] == 0),
            ("OCR 异常 = 0 次", f"{s['ocr_fail_total']} 次",
             s["ocr_fail_total"] == 0),
        ]
    all_pass = all(ok for _, _, ok in checks)

    lines = [
        "# 连续多局稳定性测试报告（自动生成）",
        "",
        f"- 跑局数：{n} 局（目标 {battles}）　"
        f"结果：**{'全部通过' if all_pass else '存在未通过项'}**",
        "",
        "| 检查项 | 结果 | 通过 |",
        "|--------|------|------|",
    ]
    lines += [f"| {name} | {res} | {'✅' if ok else '❌'} |"
              for name, res, ok in checks]
    lines += ["", "## 逐局明细", ""]
    if s:
        lines += [
            f"耗时中位数 {s['duration_med']:.1f}s / 最慢 "
            f"{s['duration_max']:.1f}s；出牌均值 {s['played_mean']:.1f} 张；"
            f"伤害均值 {s['dmg_mean']:.1f}；能量均值 "
            f"{s['energy_mean'] if s['energy_mean'] is not None else '无数据'}",
            "",
        ]
    for r in records:
        ts = (r.get("timestamp") or "?")[:19]
        lines.append(f"- {ts}　牌 {r.get('cards_played')}　伤 "
                     f"{r.get('damage_dealt')}　重试 "
                     f"{r.get('target_failures')}　"
                     f"{r.get('duration_seconds', 0):.1f}s　{r.get('mode')}")
    if crashed:
        lines += ["", "## 崩溃时 bot.log 末尾", "", "```text",
                  log_tail(LOG_FILE), "```"]
    lines += ["", "> 本文件由 `stability_test.py` 自动生成。", ""]
    REPORT_FILE.write_text("\n".join(lines), encoding="utf-8")
    print(f"已生成稳定性报告：{REPORT_FILE}")
    return all_pass


def main():
    ap = argparse.ArgumentParser(description="连续多局稳定性测试驱动")
    ap.add_argument("--battles", type=int, default=5, help="目标局数（默认 5）")
    ap.add_argument("--timeout-min", type=int, default=60,
                    help="总超时分钟数（默认 60）")
    ap.add_argument("--file", default=str(DEFAULT_STATS), help="统计文件路径")
    ap.add_argument("--dry", action="store_true",
                    help="只做前置检测，不启动 bot")
    args = ap.parse_args()

    if not precheck():
        sys.exit(1)
    if args.dry:
        print("dry 模式：前置检测通过，未启动 bot。")
        return

    stats_file = Path(args.file)
    baseline, reached, crashed = run_test(args.battles, args.timeout_min,
                                          stats_file)
    records = []
    try:
        all_recs = ss.load_records(stats_file)
        records = all_recs[baseline:]   # 只统计本次新增
    except SystemExit:
        pass
    ok = write_report(baseline, records, reached, crashed, args.battles)
    sys.exit(0 if ok else 2)


if __name__ == "__main__":
    main()
