# -*- coding: utf-8 -*-
"""契约测试：依据约定文件 docs/api.md 编写（不依据现有代码实现）。

检查项（全部来自 api.md 的约定，而非实现细节）：
  1. analyze() 返回三元组 (cards, energy, enemies)
  2. card 字段齐全且仅含 {name,type,cost,cx,cy}；name 非空 ≤5 字；
     type ∈ 五类枚举；cost 为 int/None；cx/cy 为 int
  3. energy 为 int 或 None
  4. enemy 字段齐全且仅含 {cx,cy,hp}；hp 匹配 数字/数字
  5. 失败约定：黑屏图返回 ([], None, [])，不抛异常

用法：python test_contract.py    （退出码 0=全过，1=有失败）
"""
import io
import re
import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
import card_vision as cv

FAILS = []
TYPE_ENUM = {"攻击", "技能", "能力", "状态", "诅咒"}
HP_RE = re.compile(r"^\d+/\d+$")


def check(name, cond, detail=""):
    print(f"[{'PASS' if cond else 'FAIL'}] {name}"
          + (f"  ← {detail}" if not cond and detail else ""))
    if not cond:
        FAILS.append(name)


def build_synthetic():
    """按 api.md 的成功示例合成一张含 3 张手牌与能量宝珠的假战斗图。"""
    from PIL import Image, ImageDraw, ImageFont
    img = Image.new("RGB", (1275, 666), (24, 20, 16))
    d = ImageDraw.Draw(img)
    f_mid = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 26)
    f_big = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 30)
    for name, ctype, cost, cx in [("打击", "攻击", "1", 300),
                                  ("防御", "技能", "1", 620),
                                  ("痛击", "攻击", "2", 940)]:
        d.rectangle([cx - 90, 460, cx + 90, 660], fill=(60, 55, 50))
        d.text((cx - 80, 465), cost, font=f_mid, fill=(255, 255, 255))
        d.text((cx - 30, 495), name, font=f_mid, fill=(240, 220, 160))
        d.text((cx - 30, 560), ctype, font=f_big, fill=(255, 200, 80))
    d.text((50, 590), "3/3", font=f_big, fill=(255, 230, 150))
    return np.array(img)[:, :, ::-1].copy()   # RGB -> BGR


def run():
    if not cv.OCR_OK:
        print("SKIP: OCR 引擎未安装（api.md 失败约定第 2 条：OCR_OK=False）")
        return 1

    cards, energy, enemies = cv.analyze(build_synthetic())

    # --- 返回形状 ---
    check("返回三元组", isinstance(cards, list)
          and isinstance(enemies, list))

    # --- energy 契约 ---
    check("energy 为 int 或 None",
          energy is None or isinstance(energy, int), repr(energy))

    # --- cards 契约 ---
    check("cards 非空（合成图含 3 张牌）", len(cards) == 3, f"{len(cards)}")
    for i, c in enumerate(cards):
        check(f"card[{i}] 字段齐全且仅含约定 5 字段",
              set(c) == {"name", "type", "cost", "cx", "cy"}, str(c))
        if set(c) != {"name", "type", "cost", "cx", "cy"}:
            continue
        check(f"card[{i}] name 非空 ≤5 字",
              isinstance(c["name"], str) and 0 < len(c["name"]) <= 5,
              repr(c["name"]))
        check(f"card[{i}] type ∈ 五类枚举", c["type"] in TYPE_ENUM,
              repr(c["type"]))
        check(f"card[{i}] cost 为 int/None",
              c["cost"] is None or isinstance(c["cost"], int),
              repr(c["cost"]))
        check(f"card[{i}] cx/cy 为 int",
              isinstance(c["cx"], int) and isinstance(c["cy"], int))

    # --- enemies 契约 ---
    for i, e in enumerate(enemies):
        check(f"enemy[{i}] 字段齐全且仅含约定 3 字段",
              set(e) == {"cx", "cy", "hp"}, str(e))
        check(f"enemy[{i}] hp 匹配 数字/数字",
              isinstance(e.get("hp"), str) and bool(HP_RE.match(e["hp"])),
              repr(e.get("hp")))

    # --- 失败约定：黑屏 ---
    try:
        got = cv.analyze(np.zeros((720, 1280, 3), dtype=np.uint8))
        check("黑屏返回 ([], None, []) 且不抛异常", got == ([], None, []),
              repr((len(got[0]), got[1], len(got[2]))))
    except Exception as ex:
        check("黑屏返回 ([], None, []) 且不抛异常", False, f"抛出异常 {ex}")

    print(f"\n结论: {'全部通过' if not FAILS else f'{len(FAILS)} 项失败: {FAILS}'}")
    return 0 if not FAILS else 1


if __name__ == "__main__":
    sys.exit(run())
