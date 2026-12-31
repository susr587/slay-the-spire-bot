# -*- coding: utf-8 -*-
import sys
from pathlib import Path
sys.stdout.reconfigure(encoding="utf-8")
import cv2
import slay_the_spire_bot as b

def card(name, ctype, cost=1):
    return {"name": name, "type": ctype, "cost": cost, "cx": 0, "cy": 0}

def enemy(cx, hp):
    return {"cx": cx, "cy": 542, "hp": hp}

hand = [card("打击", "攻击", 1), card("痛击", "攻击", 2),
        card("防御", "技能", 1), card("防御", "技能", 1)]
cases = []

# ---- 真机截图：意图识别 ----
img = cv2.imread(str(Path(__file__).with_name("debug_battle.png")))
n_atk, threat, hp, hp_max = b._read_battle_context(img, [enemy(958, "7/51")])
cases.append(("真机截图识别出攻击意图", n_atk == 1))
cases.append(("真机截图玩家HP=82/88", (hp, hp_max) == (82, 88)))
cases.append(("威胁有合理估值", 9 <= threat <= 60))
# 无敌人时不应误报
n0, t0, _, _ = b._read_battle_context(img, [])
cases.append(("无敌人不误报意图", n0 == 0 and t0 == 0))

# ---- 攻防决策 ----
# 1. 满血小威胁：不防御，全力输出（挨9换18伤害，抢节奏）
o = b._choose_order(hand, [enemy(958, "40/51")], threat=9, hp=82)
cases.append(("满血小威胁全力输出", o[0]["name"] == "痛击"))
# 2. 中等威胁（>=0.4hp）：防御提到最前
o = b._choose_order(hand, [enemy(958, "40/51")], threat=20, hp=40)
cases.append(("中等威胁先格挡", o[0]["name"] == "防御"))
# 3. 致命威胁（>=hp）且无法斩杀：防御压过一切
o = b._choose_order(hand, [enemy(958, "40/51")], threat=40, hp=30)
cases.append(("致命威胁防御压过一切", o[0]["name"] == "防御"))
# 4. 能一击斩杀唯一敌人：不必防御
o = b._choose_order(hand, [enemy(958, "4/51")], threat=20, hp=40)
cases.append(("可斩杀唯一敌人不防御", o[0]["name"] in ("打击", "痛击")))
# 4b. 斩杀牌费用不够（能量1，只有痛击2费能杀）→ 不能免伤，先防御
o = b._choose_order(hand, [enemy(958, "7/51")], threat=20, hp=40,
                    energy=1)
cases.append(("斩杀牌打不起则先防御", o[0]["name"] == "防御"))
# 5. 已格挡够：不再重复堆防御
o = b._choose_order(hand, [enemy(958, "40/51")], threat=20, hp=40,
                    block_so_far=20)
cases.append(("已格挡够不重复防御", o[0]["name"] == "痛击"))
# 6. 最多提前2张防御，多的仍垫底
h5 = hand + [card("防御", "技能", 1), card("防御", "技能", 1)]
o = b._choose_order(h5, [enemy(958, "40/51")], threat=40, hp=30)
cases.append(("格挡最多提前2张", sum(c["name"] == "防御" for c in o[:2]) == 2
              and o[4]["name"] == "防御"))
# 7. 无意图（threat=0）时旧策略不变：攻击>技能
o = b._choose_order(hand, [enemy(958, "40/51")], threat=0, hp=82)
cases.append(("无意图回归攻击优先", o[0]["name"] == "痛击"))
# 8. 低血量资源保护：40/88 血、威胁仅9，也至少先出1张防御
o = b._choose_order(hand, [enemy(958, "40/51")], threat=9, hp=40,
                    hp_max=88)
cases.append(("低血小威胁也先格挡", o[0]["name"] == "防御"))
# 9. 满血时不触发资源保护（保持抢节奏）
o = b._choose_order(hand, [enemy(958, "40/51")], threat=9, hp=82,
                    hp_max=88)
cases.append(("满血不触发资源保护", o[0]["name"] == "痛击"))
# 10. 已格挡过就不再因资源保护重复堆防御
o = b._choose_order(hand, [enemy(958, "40/51")], threat=9, hp=40,
                    block_so_far=10, hp_max=88)
cases.append(("已格挡足够不重复防御", o[0]["name"] == "痛击"))

ok = True
for name, passed in cases:
    ok &= passed
    print("[%s] %s" % ("PASS" if passed else "FAIL", name))
print("ALL PASS" if ok else "HAS FAIL")
sys.exit(0 if ok else 1)
