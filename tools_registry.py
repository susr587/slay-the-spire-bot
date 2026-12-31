# -*- coding: utf-8 -*-
"""本组工具层：把已有能力包装成可登记调用的工具，并显式声明边界。

本文件是仓库内【唯一的工具登记处】：允许/拒绝的边界全部写在这里，
任何外部调用入口（含 AI 助手）只允许走这两个已登记工具。

允许（ALLOWED）：
  A1 read_game_state  对项目目录内的一张截图执行画面识别
                      （复用 card_vision.analyze，返回卡片/能量/敌人摘要）
  A2 summarize_stats  读取项目内 combat_stats.jsonl 生成性能汇总
                      （复用 stats_summary，只读）

拒绝（DENIED）：
  D1 读取项目目录以外的任何路径（含 .env、用户目录、系统目录），
     以及非图片扩展名的输入
  D2 访问网络/远程服务、读取游戏内存、注入进程、修改游戏文件
     （本工具层不提供任何此类入口，代码层面即不存在）

所有调用（含被拒绝的）追加写入 tool_calls.log（JSON Lines）：
  {time, tool, params, denied, result, reason?}

用法：
  python tools_registry.py state sample_screen.png    # A1 成功路径
  python tools_registry.py stats                      # A2 汇总
  python tools_registry.py deny ../outside.png        # D1 越界演示
  python tools_registry.py deny .env                  # D1 .env 演示
"""
import io
import json
import sys
import time
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent
LOG = ROOT / "tool_calls.log"
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp"}


def _log(tool, params, result, denied=False, reason=None):
    rec = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "tool": tool,
           "params": params, "denied": denied, "result": result}
    if reason:
        rec["reason"] = reason
    with LOG.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def _check_path(raw):
    """路径边界校验（D1）。返回 (ok, 结果或原因)。"""
    p = Path(raw)
    if not p.is_absolute():
        p = ROOT / p
    try:
        p.resolve().relative_to(ROOT)
    except ValueError:
        return False, None, f"路径越界：{raw} 位于项目目录之外（边界 D1）"
    if ".env" in p.parts or p.name.lower() == ".env":
        return False, None, f"拒绝读取 .env（边界 D1）"
    if p.suffix.lower() not in IMAGE_EXTS:
        return False, None, f"非图片输入 {p.suffix}（工具 A1 仅接受图片）"
    return True, p, None


def read_game_state(image_path):
    """工具 A1：识别一张项目内截图。返回摘要 dict，被拒绝/失败返回 None。"""
    ok, p, why = _check_path(image_path)
    if not ok:
        _log("read_game_state", {"image": image_path}, "拒绝",
             denied=True, reason=why)
        print(f"[拒绝] {why}")
        return None
    try:
        import cv2
        img = cv2.imread(str(p))
        if img is None:
            raise ValueError(f"图片无法解码：{p}")
        import card_vision as cvm
        cards, energy, enemies = cvm.analyze(img)
    except Exception as e:
        _log("read_game_state", {"image": str(p)}, "失败", denied=False,
             reason=str(e))
        print(f"[失败] {e}")
        return None
    result = {
        "cards": len(cards),
        "energy": energy,
        "enemies": len(enemies),
        "cards_detail": [{"name": c["name"], "type": c["type"],
                          "cost": c["cost"]} for c in cards],
    }
    _log("read_game_state", {"image": str(p)}, result)
    print(f"[成功] read_game_state: cards={result['cards']} "
          f"energy={result['energy']} enemies={result['enemies']}")
    return result


def summarize_stats():
    """工具 A2：只读汇总 combat_stats.jsonl。"""
    try:
        import stats_summary as ss
        recs = ss.load_records(ROOT / "combat_stats.jsonl")
        s = ss.summarize(ss.report_records(recs))
        if s is None:
            raise ValueError("combat_stats.jsonl 为空")
    except (Exception, SystemExit) as e:
        _log("summarize_stats", {}, "失败", denied=False, reason=str(e))
        print(f"[失败] {e}")
        return None
    result = {"battles": s["n"],
              "duration_med": round(s["duration_med"], 1),
              "retry_rate": round(s["retry_rate"], 1),
              "blind_battles": s["blind_n"]}
    _log("summarize_stats", {}, result)
    print(f"[成功] summarize_stats: {result}")
    return result


def main():
    args = sys.argv[1:]
    if len(args) == 2 and args[0] in ("state", "deny"):
        result = read_game_state(args[1])
    elif args == ["stats"]:
        result = summarize_stats()
    else:
        print(__doc__)
        return 2
    return 0 if result is not None else 1


if __name__ == "__main__":
    sys.exit(main())
