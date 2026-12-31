# -*- coding: utf-8 -*-
"""指标回放与汇总：读取 combat_stats.jsonl，生成性能汇总报告（Markdown + 控制台）。

用途（对应报告四/报告五的"指标回放可视化"与连续多局稳定性测试）：
  python stats_summary.py                # 读默认 combat_stats.jsonl，输出汇总
  python stats_summary.py --chart        # 若装有 matplotlib，额外生成耗时/重试趋势图
  python stats_summary.py --file xxx.jsonl

只读不写游戏状态，可随时安全运行。
"""
import argparse
import json
import statistics
import sys
from pathlib import Path

# 不替换 stdout 对象（避免与 bot 模块的双重包装互相关闭底层流）
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

DEFAULT_STATS = Path(__file__).with_name("combat_stats.jsonl")
TARGET_SECONDS = 30.0  # 报告一承诺：30 秒/局


def load_records(path):
    """逐行解析 JSON Lines；坏行跳过并警告（不中断汇总）。"""
    records, bad_lines = [], []
    if not path.exists():
        raise SystemExit(f"找不到统计文件：{path}\n（先实际运行 bot 生成 combat_stats.jsonl）")
    for i, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
            if not isinstance(rec, dict) or "cards_played" not in rec:
                raise ValueError("缺少 cards_played 字段")
            records.append(rec)
        except (json.JSONDecodeError, ValueError) as e:
            bad_lines.append((i, str(e)))
    if bad_lines:
        print(f"⚠ {len(bad_lines)} 行格式异常已跳过：")
        for ln, why in bad_lines[:5]:
            print(f"  第 {ln} 行：{why}")
    return records


def summarize(records):
    """计算汇总指标。字段含义见报告三第 4 节。"""
    n = len(records)
    if n == 0:
        return None
    durations = [r.get("duration_seconds") or 0 for r in records]
    played = [r.get("cards_played", 0) for r in records]
    dmg = [r.get("damage_dealt", 0) for r in records]
    fails = [r.get("target_failures", 0) for r in records]
    ocr_f = [r.get("ocr_failures", 0) for r in records]

    total_played = sum(played)
    total_fails = sum(fails)
    attempts = sum(r.get("attempts", r["cards_played"]) for r in records)
    energy_records = [r for r in records if r.get("energy_used") is not None and (r["energy_used"] or r.get("schema_version") == 2)]
    blind = [r for r in records if r.get("mode") == "blind"]
    on_target = sum(1 for d in durations if 0 < d <= TARGET_SECONDS)

    return {
        "n": n,
        "duration_med": statistics.median(durations),
        "duration_mean": statistics.mean(durations),
        "duration_max": max(durations),
        "duration_min": min(durations),
        "on_target": on_target,
        "on_target_rate": on_target / n * 100,
        "played_mean": statistics.mean(played),
        "total_played": total_played,
        "dmg_mean": statistics.mean(dmg),
        "dmg_total": sum(dmg),
        "fail_total": total_fails,
        "attempts": attempts,
        "legacy": sum(r.get("schema_version") != 2 for r in records),
        "retry_rate": (total_fails / attempts * 100) if attempts else 0.0,
        "ocr_fail_total": sum(ocr_f),
        "blind_n": len(blind),
        "blind_rate": len(blind) / n * 100,
        "energy_n": len(energy_records),
        "energy_mean": (statistics.mean(r["energy_used"] for r in energy_records)
                        if energy_records else None),
    }


def print_summary(s, records):
    print("=" * 62)
    if s["legacy"]:
        print(f"历史口径 {s['legacy']} 条，混有回合记录，不能用于整场验收。")
    print(f"战斗统计汇总  （共 {s['n']} 局）")
    print("=" * 62)
    print(f"单局耗时   中位数 {s['duration_med']:.1f}s  均值 {s['duration_mean']:.1f}s")
    print(f"           最快 {s['duration_min']:.1f}s  最慢 {s['duration_max']:.1f}s")
    print(f"30秒目标   达成 {s['on_target']}/{s['n']} 局（{s['on_target_rate']:.0f}%）")
    print(f"出牌       均值 {s['played_mean']:.1f} 张/局  总计 {s['total_played']} 张")
    print(f"伤害       均值 {s['dmg_mean']:.1f}/局  总计 {s['dmg_total']}")
    print(f"目标重试   总计 {s['fail_total']} 次  重试率 {s['retry_rate']:.1f}%")
    print(f"OCR异常    总计 {s['ocr_fail_total']} 次")
    print(f"盲打降级   {s['blind_n']} 局（{s['blind_rate']:.0f}%）")
    if s["energy_mean"] is not None:
        print(f"能量消耗   均值 {s['energy_mean']:.1f}/局（{s['energy_n']} 局有真实数据）")
    else:
        print("能量消耗   无真实数据（记录早于能量统计实装，或字段为 0）")
    print("-" * 62)
    for r in records:
        ts = (r.get("timestamp") or "?")[:19]
        print(f"  {ts}  牌{r.get('cards_played')} 伤{r.get('damage_dealt')} "
              f"重试{r.get('target_failures')} 能量{r.get('energy_used')} "
              f"{r.get('duration_seconds', 0):.1f}s {r.get('mode')}")


def write_markdown(s, path):
    lines = [
        "# 战斗统计汇总（自动生成）",
        "",
        f"数据来源：`combat_stats.jsonl`，共 **{s['n']} 局**。目标：≤ {TARGET_SECONDS:.0f} 秒/局。",
        "",
        "| 指标 | 数值 |",
        "|------|------|",
        f"| 单局耗时中位数 | {s['duration_med']:.1f} 秒 |",
        f"| 单局耗时均值/最慢 | {s['duration_mean']:.1f} / {s['duration_max']:.1f} 秒 |",
        f"| 30 秒目标达成率 | {s['on_target']}/{s['n']} 局（{s['on_target_rate']:.0f}%） |",
        f"| 出牌数均值 | {s['played_mean']:.1f} 张/局 |",
        f"| 伤害均值 | {s['dmg_mean']:.1f}/局 |",
        f"| 目标重试率 | {s['retry_rate']:.1f}%（{s['fail_total']} 次 / {s['attempts']} 次尝试） |",
        f"| OCR 异常总数 | {s['ocr_fail_total']} 次 |",
        f"| 盲打降级局数 | {s['blind_n']} 局（{s['blind_rate']:.0f}%） |",
        (f"| 能量消耗均值 | {s['energy_mean']:.1f}/局 |"
         if s["energy_mean"] is not None else "| 能量消耗均值 | 无真实数据 |"),
        "",
        "> 本文件由 `stats_summary.py` 自动生成，重跑脚本即可更新。",
        "",
    ]
    if s["legacy"]:
        lines.insert(2, f"> 含 {s['legacy']} 条旧记录，混有单回合数据。旧记录以尝试数估算出牌数，以下结果仅供历史参考。\n")
    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"已生成汇总报告：{path}")


def write_chart(records, path):
    """可选：matplotlib 趋势图。未安装则跳过，不影响汇总。"""
    try:
        import matplotlib
        matplotlib.use("Agg")  # 无显示器环境也可出图
        import matplotlib.pyplot as plt
    except ImportError:
        print("未安装 matplotlib，跳过图表（pip install matplotlib 后可用 --chart）")
        return
    idx = list(range(1, len(records) + 1))
    durations = [r.get("duration_seconds") or 0 for r in records]
    retries = [r.get("target_failures", 0) for r in records]
    fig, axes = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
    axes[0].plot(idx, durations, marker="o", label="单局耗时")
    axes[0].axhline(TARGET_SECONDS, color="r", linestyle="--", label=f"目标 {TARGET_SECONDS:.0f}s")
    axes[0].set_ylabel("秒")
    axes[0].set_title("逐局耗时与目标重试趋势")
    axes[0].legend()
    axes[1].bar(idx, retries, color="orange", label="目标重试次数")
    axes[1].set_ylabel("次")
    axes[1].set_xlabel("局序号")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    print(f"已生成趋势图：{path}")


def report_records(records):
    """优先汇总整场记录，保留纯旧版数据的可读性。"""
    current = [r for r in records if r.get("schema_version") == 2]
    return current or records


def main():
    ap = argparse.ArgumentParser(description="汇总 combat_stats.jsonl 战斗指标")
    ap.add_argument("--file", default=str(DEFAULT_STATS), help="统计文件路径")
    ap.add_argument("--chart", action="store_true", help="生成耗时/重试趋势图（需 matplotlib）")
    args = ap.parse_args()

    records = load_records(Path(args.file))
    current = report_records(records)
    if current is not records:
        print(f"按新版整场口径汇总，排除 {len(records)-len(current)} 条历史记录。")
        records = current
    s = summarize(records)
    if s is None:
        print("统计文件为空，无数据可汇总。")
        return
    print_summary(s, records)
    write_markdown(s, Path(args.file).with_name("stats_summary.md"))
    if args.chart:
        write_chart(records, Path(args.file).with_name("stats_chart.png"))


if __name__ == "__main__":
    main()
