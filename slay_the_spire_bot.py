"""视觉 Bot。运行与测试方法见 README.md。"""
import threading
import os
from map_vision import map_targets
import logging
import re
import sys
import time
from itertools import combinations
from pathlib import Path
from typing import NamedTuple

import cv2
import json
import random
import numpy as np
import mss
import pyautogui

# 可选依赖：keyboard —— 用于全局 ESC 热键退出
try:
    import keyboard  # type: ignore

    _KEYBOARD_OK = True
except ImportError:
    _KEYBOARD_OK = False

# 可选依赖：card_vision —— OCR 手牌识别（需要 rapidocr_onnxruntime）
try:
    import card_vision
except ImportError:
    card_vision = None


# =============================================================
# 日志（同时输出到 bot.log 和终端）
# =============================================================
LOG_FILE = "bot.log"
def configure_logging():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[logging.FileHandler(LOG_FILE, encoding="utf-8"), logging.StreamHandler()],
    )


log = logging.getLogger("SlayBot")


# =============================================================
# CONFIG  ──  按你的屏幕修改这里
# =============================================================

# 游戏窗口在屏幕上的矩形 (left, top, width, height)
# ⭐ 程序启动后会按窗口标题自动重新定位并实时跟踪（见 refresh_game_region），
#    这里的手动值只是"找不到窗口时"的兜底，所以窗口居中打开也没关系。
GAME_REGION = [11, 102, 1275, 666]   # 由 setup_helper.py 实测得到

# 窗口自动钉尺寸：模板是按这个客户区渲染比例截的，窗口被改动就拉回来
TARGET_CLIENT_SIZE = (1280, 720)
PIN_WINDOW = True    # 不想要自动改窗口尺寸就改成 False

# ⚠ 下列坐标全部按 1280x720 客户区校准（与 TARGET_CLIENT_SIZE 对应）。
#   窗口尺寸与基准不符时由 _scaled() 按比例换算，不再直接使用原始值
#   （实测窗口尺寸变了还用旧坐标，盲打会整体点空）。
_BASE_W, _BASE_H = TARGET_CLIENT_SIZE


def _scaled(rel):
    """把按 1280x720 校准的窗口内坐标换算成当前窗口尺寸下的坐标。"""
    if (not GAME_REGION or GAME_REGION[2] <= 0 or GAME_REGION[3] <= 0
            or (GAME_REGION[2], GAME_REGION[3]) == (_BASE_W, _BASE_H)):
        return (int(rel[0]), int(rel[1]))
    return (int(rel[0] * GAME_REGION[2] / _BASE_W),
            int(rel[1] * GAME_REGION[3] / _BASE_H))


# 5 张手牌的中心点坐标（按 1280x720 校准，从左到右）
# 杀戮尖塔默认布局里手牌在屏幕底部居中
HAND_CARDS_POS_BASE = [
    (220, 650),
    (400, 650),
    (580, 650),
    (760, 650),
    (940, 650),
]


def hand_cards_pos():
    """当前窗口尺寸下的 5 张手牌中心点（窗口内坐标）。"""
    return [_scaled(p) for p in HAND_CARDS_POS_BASE]


# 非战斗界面（事件/奖励/地图）的默认推进点击点（按 1280x720 校准）
EVENT_OPTION_POS_BASE = (320, 380)


def event_option_pos():
    """当前窗口尺寸下的非战斗界面推进点击点（窗口内坐标）。"""
    return _scaled(EVENT_OPTION_POS_BASE)

# 战斗时单击卡牌后的目标点（相对游戏窗口）。
# StS 出牌机制：左键单击卡牌 → 卡牌高亮 → 左键单击目标。
#   攻击牌 → 目标点是敌人；AOE 任意一只都行，单体攻击必须打到具体那只怪
#   技能牌 → 目标点是自己角色
# ⭐ 优先用 OCR 实时找到的敌人血条位置（见 card_vision._extract_enemies），
#    下面的固定坐标只是"OCR 没找到敌人时"的兜底（按 1280x720 校准）。
ENEMY_LEFT_BASE   = (600, 420)   # 敌人左侧
ENEMY_CENTER_BASE = (780, 420)   # 敌人中央
ENEMY_RIGHT_BASE  = (960, 420)   # 敌人右侧


def enemy_positions():
    """当前窗口尺寸下的三个敌人兜底位置（窗口内坐标，左中右）。"""
    return [_scaled(p) for p in
            (ENEMY_LEFT_BASE, ENEMY_CENTER_BASE, ENEMY_RIGHT_BASE)]

# 少数技能牌需要【指定敌人】作为目标（点自己会取消出牌）。
# 攻击牌不在此列——攻击牌一律走"点牌→点敌人"流程。
# 卡牌数据库：覆盖全职业"需指定敌人的技能牌"（实测中这些牌极少，
#   大多数技能牌点自己即可）。每条：(卡牌名, 别名/关键词, 说明)。
#   别名用于模糊匹配——OCR 的卡名可能被截断或变形（如"致命毒"）。
# 未知技能才尝试反向选敌，已知的无目标技能不会被拖向敌人反复试错。
ENEMY_TARGETED_SKILL_DB = [
    # 铁甲战士
    ("缴械", ("缴械",), "铁甲·稀有：敌人失去力量"),
    # 猎手（毒系必须点具体敌人）
    ("致命毒素", ("致命毒素", "下毒", "毒素"), "猎手：施加中毒"),
    ("催化剂", ("催化剂", "催化"), "猎手：三倍中毒"),
    ("大扫堂", ("大扫堂", "扫堂腿", "大扫荡", "扫堂"), "猎手：施弱+格挡"),
    # 无色
    ("失明", ("失明",), "无色：施加虚弱"),
    ("黑暗镣铐", ("黑暗镣铐", "暗镣", "镣铐", "脚镣"), "无色：敌人失力量"),
    # 实测保留的旧条目（暂未对应到原版卡，出现即命中）
    ("锁定", ("锁定",), "需选目标"),
    ("削弱", ("削弱",), "单体 debuff"),
    ("暴露弱点", ("暴露弱点",), "单体 debuff"),
    ("绊倒", ("绊倒",), "单体 debuff"),
    ("蓄谋", ("蓄谋",), "需选目标"),
    ("替罪羊", ("替罪羊",), "需选目标"),
]
# 快速路径用并集（名字+全部别名），避免每次都跑子串循环
ENEMY_TARGETED_SKILLS = set()
for _n, _aliases, _ in ENEMY_TARGETED_SKILL_DB:
    ENEMY_TARGETED_SKILLS.add(_n)
    ENEMY_TARGETED_SKILLS.update(_aliases)


def _is_enemy_targeted_skill(name: str) -> bool:
    """OCR 卡牌名 → 是否需指定敌人的技能牌。
    匹配规则：① 精确命中数据库名字/别名（快路径）；② 双向子串
    （OCR 名可能被截断，如"致命毒"→"致命毒素"；反过来也查）。
    子串匹配只对 ≥2 字的关键词做，防止单字误判（"毒"字单用会误伤）。"""
    if not name:
        return False
    if name in ENEMY_TARGETED_SKILLS:
        return True
    for _n, aliases, _ in ENEMY_TARGETED_SKILL_DB:
        for a in aliases:
            if len(a) >= 2 and (a in name or name in a):
                return True
    return False


def player_target():
    """当前窗口尺寸下的玩家角色目标点（窗口内坐标）。"""
    return _scaled(PLAYER_TARGET_BASE)


PLAYER_TARGET_BASE = (317, 430)  # 玩家角色身体（1280x720 实测，血条宝珠正上方）

# 模板图片路径
TEMPLATE_END_TURN = "templates/end_turn_button.png"    # 战斗界面的【结束回合】按钮
TEMPLATE_PROCEED = "templates/proceed_button.png"      # 地图界面的【前进】红色箭头

# 模板匹配阈值（0~1）。调高更严格（漏检多），调低更宽松（误检多）
MATCH_THRESHOLD = 0.72         # 通用模板阈值（【前进】按钮用这个）
# 【结束回合】专用阈值。实测（1280x720 钉尺寸后）：
#   你的回合、按钮亮着 : score ≈ 0.95
#   敌人回合、按钮变灰 : score ≈ 0.63~0.79  ← 用 0.72 会误判！
# 阈值取 0.88 才能干净地区分两种状态。
END_TURN_THRESHOLD = 0.88

# 时间参数（秒）
CLICK_DELAY = 0.25            # 两次点击之间的间隔
BETWEEN_ACTION_DELAY = 1.2    # 每次点击后等动画

# 出牌手势：True=按住牌拖到目标上松开（推荐，稳）；
#           False=点牌→再点目标（两段点击）
PLAY_BY_DRAG = True
END_TURN_ANIM_DELAY = 3.5     # 结束回合后等下一回合开始
                              # （敌人行动 + 抽牌动画常超 2 秒，太短会撞上灰色按钮）
NO_COMBAT_BACKOFF = 5.0       # 连续识别失败时的等待
STARTUP_COUNTDOWN = 3         # 启动前倒计时
MAX_FAIL_STREAK = 8           # 连续失败多少帧算"卡住"
MAX_TURN_WAIT = 32            # 包括敌方行动和短暂漏读的无进展帧上限
NON_COMBAT_GRACE = 3          # 连续 miss 几帧后才允许走"非战斗推进"点击
                              # （敌人回合常常持续 5~10 秒，宽限太短会乱点）


# =============================================================
# 指标统计配置
# =============================================================
STATS_ENABLED = True          # 是否启用指标统计
STATS_FILE = os.environ.get("SLAY_STATS_FILE", "combat_stats.jsonl")  # 每局战斗统计保存文件（JSON Lines 格式）

# ---- 跨回合的战斗统计聚合 ----
# run_combat 是【单回合】粒度（点完结束回合就返回），主循环会把下一回合
# 再次调进来。若每次返回都写一条统计，一场 3 回合的战斗会拆成 3 条、
# 且中间回合 damage/energy 都不完整（实测 1 场战斗被记成 9 条）。
# 改为：每回合先合并进 _pending_stats，等【真正离开战斗】
# （模板分数 <0.55 且连续 5 帧未识别，即出现奖励面板/地图）再落盘。
_pending_stats = None
_battle_start = None
_phase_started = None
_phase_totals = {}


def _phase(name):
    """各阶段使用同一时钟，只累计一次。跨回合等候包含游戏动画和轮询。"""
    global _phase_started
    if _battle_start is None:
        return
    now = time.monotonic()
    if _phase_started is not None:
        prev, start = _phase_started
        _phase_totals[prev] = _phase_totals.get(prev, 0) + now - start
    _phase_started = (name, now) if name else None


def _hp_num(v):
    """把敌人血量解析成 int：card_vision 给的是 "4/10" 字符串。
    ⚠ 之前直接对字符串做 < 比较是字典序（"10"<"4" 恒真），
      导致伤害统计长期恒为 0。统一转成当前 HP 数值再比较。"""
    if isinstance(v, int):
        return v
    if isinstance(v, str):
        m = re.match(r"\s*(\d+)\s*/\s*\d+", v)
        if m:
            return int(m.group(1))
        if v.strip().isdigit():
            return int(v.strip())
    return None


def _estimate_damage(prev_enemies, current_enemies_sorted) -> int:
    """
    对比上一轮与当前敌人血量，返回本轮估算伤害（多目标/AOE 累加）。

    ⚠ 曾把这段逻辑放在"校验上一张牌是否打出去了"的 else 分支里，
      而校验块外层条件是 len(cards) >= prev_count——出牌成功后手牌
      减少（5→3）时该条件为 False，整个分支被跳过，damage_dealt 恒为 0。
      现在抽成函数在每轮扫描后无条件调用。
    """
    dmg = 0
    matched = 0
    for prev_cx, prev_hp in prev_enemies:
        if prev_hp is None:
            continue
        match = None
        min_dist = float('inf')
        for e in current_enemies_sorted:
            dist = abs(e["cx"] - prev_cx)
            if dist < min_dist and dist < 50:   # 50px 位置匹配阈值
                min_dist = dist
                match = e
        new_hp = _hp_num(match["hp"]) if match else None
        if new_hp is not None:
            matched += 1
            if new_hp < prev_hp:
                dmg += prev_hp - new_hp
                log.debug(f"  伤害统计: +{prev_hp - new_hp} "
                          f"(敌人@{prev_cx} {prev_hp}->{new_hp})")

    # 位置漂移兜底：实测敌人框会从 (963,482) 跳到 (780,420)，超过 50px
    # 阈值导致全部失配。若数量相同且 HP 全是数值，用总和差估算。
    if matched == 0 and len(prev_enemies) == len(current_enemies_sorted):
        prev_hps = [hp for _, hp in prev_enemies]
        cur_hps = [_hp_num(e["hp"]) for e in current_enemies_sorted]
        if (all(v is not None for v in prev_hps)
                and all(v is not None for v in cur_hps)):
            delta = sum(prev_hps) - sum(cur_hps)
            if 0 < delta < 500:               # 过滤 OCR 噪声离谱值
                dmg += delta
                log.debug(f"  伤害统计(总和兜底): +{delta} "
                          f"({sum(prev_hps)} -> {sum(cur_hps)})")
    return dmg


def _save_stats(stats: dict) -> None:
    """把一条战斗统计追加写入 combat_stats.jsonl。"""
    try:
        stats = dict(stats)
        stats["timestamp"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        with open(STATS_FILE, "a", encoding="utf-8") as f:
            f.write(json.dumps(stats, ensure_ascii=False) + "\n")
        log.info(f"战斗统计已保存: {stats}")
    except Exception as e:
        log.warning(f"保存战斗统计失败: {e}")


def _accumulate_stats(stats: dict) -> None:
    """把本回合统计合并进 pending（同一场战斗的下一回合）。"""
    global _pending_stats
    if _pending_stats is None:
        _pending_stats = dict(stats)
        return
    p = _pending_stats
    p["cards_played"] += stats.get("cards_played", 0)
    p["damage_dealt"] += stats.get("damage_dealt", 0)
    p["target_failures"] += stats.get("target_failures", 0)
    p["ocr_failures"] += stats.get("ocr_failures", 0)
    p["energy_used"] += stats.get("energy_used", 0)
    p["attempts"] += stats["attempts"]
    if stats["mode"] == "blind":
        p["mode"] = "blind"


def _flush_stats():
    """从首次识别玩家回合计时，到识别到战后界面为止。"""
    global _pending_stats, _battle_start, _last_hp_seen
    _last_hp_seen = None
    if _pending_stats is not None and STATS_ENABLED:
        _phase(None)
        if _phase_totals:
            _pending_stats["phase_seconds"] = {k: round(v, 3) for k, v in _phase_totals.items()}
        _pending_stats["schema_version"] = 2
        _pending_stats["duration_seconds"] = round(time.monotonic() - _battle_start, 3)
        _save_stats(_pending_stats)
    _pending_stats = None
    _battle_start = None
    _phase_totals.clear()


# =============================================================
# 全局退出信号
# =============================================================
_stop_event = threading.Event()


def _on_esc():
    _stop_event.set()


def _wait(seconds):
    if _stop_event.wait(seconds):
        raise KeyboardInterrupt


def user_wants_quit() -> bool:
    """每帧调用一次：检查 ESC 标志位。Ctrl+C 走 KeyboardInterrupt 分支。"""
    return _stop_event.is_set()


# =============================================================
# 视觉工具
# =============================================================
_WIN_OK = False
try:
    import ctypes
    from ctypes import wintypes
    class _BITMAPINFOHEADER(ctypes.Structure):
        _fields_ = [
            ("biSize", wintypes.UINT), ("biWidth", wintypes.LONG),
            ("biHeight", wintypes.LONG), ("biPlanes", wintypes.WORD),
            ("biBitCount", wintypes.WORD), ("biCompression", wintypes.UINT),
            ("biSizeImage", wintypes.UINT), ("biXPelsPerMeter", wintypes.LONG),
            ("biYPelsPerMeter", wintypes.LONG), ("biClrUsed", wintypes.UINT),
            ("biClrImportant", wintypes.UINT),
        ]

    # ctypes 默认将返回值截为 int，64 位系统的位图和设备句柄需要指针宽度。
    # 私有 DLL 实例避免影响 pyautogui 和 mss 已设好的函数签名。
    _capture_user = ctypes.WinDLL("user32")
    _capture_gdi = ctypes.WinDLL("gdi32")
    _capture_user.GetDC.argtypes = [wintypes.HWND]
    _capture_user.GetDC.restype = wintypes.HDC
    _capture_user.GetClientRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
    _capture_user.GetWindowRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
    _capture_user.ReleaseDC.argtypes = [wintypes.HWND, wintypes.HDC]
    _capture_user.PrintWindow.argtypes = [wintypes.HWND, wintypes.HDC, wintypes.UINT]
    _capture_gdi.CreateCompatibleDC.argtypes = [wintypes.HDC]
    _capture_gdi.CreateCompatibleDC.restype = wintypes.HDC
    _capture_gdi.CreateCompatibleBitmap.argtypes = [wintypes.HDC, ctypes.c_int, ctypes.c_int]
    _capture_gdi.CreateCompatibleBitmap.restype = wintypes.HBITMAP
    _capture_gdi.SelectObject.argtypes = [wintypes.HDC, wintypes.HANDLE]
    _capture_gdi.SelectObject.restype = wintypes.HANDLE
    _capture_gdi.GetDIBits.argtypes = [
        wintypes.HDC, wintypes.HBITMAP, wintypes.UINT, wintypes.UINT,
        ctypes.c_void_p, ctypes.POINTER(_BITMAPINFOHEADER), wintypes.UINT]
    _capture_gdi.DeleteDC.argtypes = [wintypes.HDC]
    _capture_gdi.DeleteObject.argtypes = [wintypes.HANDLE]
    _WIN_OK = True
except (ImportError, AttributeError, OSError):
    wintypes = None


_capture_origin = None


def _frame_origin():
    """PrintWindow 包含标题栏，mss 只截客户区。使用拍摄时的屏幕原点。"""
    return _capture_origin if _capture_origin is not None else tuple(GAME_REGION[:2])


def _frame_to_client(x, y):
    """把截图中的 OCR 坐标转成 play_card 所需的客户区坐标。"""
    left, top = _frame_origin()
    return x + left - GAME_REGION[0], y + top - GAME_REGION[1]


def grab_game_printwindow():
    """截取窗口左上方与客户区等大的画面，失败时交给 mss。"""
    global _capture_origin
    if not _WIN_OK:
        return None
    hwnd = _find_game_hwnd()
    if not hwnd:
        return None
    hdc = memdc = bmp = previous = None
    try:
        user32, gdi32 = _capture_user, _capture_gdi
        rect, window = wintypes.RECT(), wintypes.RECT()
        if not (user32.GetClientRect(hwnd, ctypes.byref(rect))
                and user32.GetWindowRect(hwnd, ctypes.byref(window))):
            return None
        w, h = rect.right, rect.bottom
        if w <= 0 or h <= 0:
            return None
        hdc = user32.GetDC(hwnd)
        if not hdc:
            return None
        memdc = gdi32.CreateCompatibleDC(hdc)
        if not memdc:
            return None
        bmp = gdi32.CreateCompatibleBitmap(hdc, w, h)
        if not bmp:
            return None
        previous = gdi32.SelectObject(memdc, bmp)
        if not previous:
            return None
        if not (user32.PrintWindow(hwnd, memdc, 2) or user32.PrintWindow(hwnd, memdc, 0)):
            return None
        # GetDIBits 要求位图已从 DC 选出，释放前也必须恢复原对象。
        if not gdi32.SelectObject(memdc, previous):
            return None
        previous = None
        bi = _BITMAPINFOHEADER()
        bi.biSize = ctypes.sizeof(_BITMAPINFOHEADER)
        bi.biWidth, bi.biHeight = w, -h
        bi.biPlanes, bi.biBitCount = 1, 32
        pixels = np.empty((h, w, 4), dtype=np.uint8)
        rows = gdi32.GetDIBits(memdc, bmp, 0, h, ctypes.c_void_p(pixels.ctypes.data),
                              ctypes.byref(bi), 0)
        if rows != h or pixels[::8, ::8, :3].std() < 5:
            return None
        frame = cv2.cvtColor(pixels, cv2.COLOR_BGRA2BGR)
        _capture_origin = (window.left, window.top)
        return frame
    except Exception:
        log.debug("窗口截图失败，改用 mss", exc_info=True)
        return None
    finally:
        if previous:
            gdi32.SelectObject(memdc, previous)
        if memdc:
            gdi32.DeleteDC(memdc)
        if bmp:
            gdi32.DeleteObject(bmp)
        if hdc:
            user32.ReleaseDC(hwnd, hdc)


def grab_game_mss(sct: "mss.mss") -> np.ndarray:
    """按 GAME_REGION 用 mss 截取屏幕（兜底方案，窗口被盖住就废）。"""
    left, top, w, h = GAME_REGION
    img = np.array(
        sct.grab({"left": left, "top": top, "width": w, "height": h})
    )
    return cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)


def grab_game(sct: "mss.mss" = None) -> np.ndarray:
    """
    抓取游戏画面（客户区大小，BGR）。
    优先 PrintWindow（免疫窗口遮挡）；失败时回退 mss 屏幕截取。
    """
    global _capture_origin
    img = grab_game_printwindow()
    if img is not None:
        return img
    _capture_origin = tuple(GAME_REGION[:2])
    if sct is None:
        with mss.mss() as _sct:
            return grab_game_mss(_sct)
    return grab_game_mss(sct)


def find_template(screen_bgr: np.ndarray, template_path: str,
                  threshold: float = None):
    """
    在屏幕图像中查找模板，返回 (found, abs_x, abs_y, score)。
    abs_x / abs_y 是已经加了截图原点偏移的【绝对屏幕坐标】，
    可以直接喂给 pyautogui.click()。
    threshold 不传则用全局 MATCH_THRESHOLD。
    """
    template = cv2.imread(template_path, cv2.IMREAD_COLOR)
    if template is None:
        log.error(f"无法加载模板图片: {template_path}")
        return False, 0, 0, 0.0

    th, tw = template.shape[:2]
    if screen_bgr.shape[0] < th or screen_bgr.shape[1] < tw:
        return False, 0, 0, 0.0
    res = cv2.matchTemplate(screen_bgr, template, cv2.TM_CCOEFF_NORMED)
    _, max_val, _, max_loc = cv2.minMaxLoc(res)

    left, top = _frame_origin()
    abs_x = max_loc[0] + tw // 2 + left
    abs_y = max_loc[1] + th // 2 + top
    if threshold is None:
        threshold = MATCH_THRESHOLD
    return max_val >= threshold, abs_x, abs_y, max_val


def click(x: int, y: int, label: str = "", *, hover=False) -> None:
    """
    在绝对屏幕坐标 (x, y) 处单击，并写入日志。
    ⚠ 必须瞬移（duration=0）不能滑行：滑行路径会扫过相邻卡牌 / 敌人，
      把它们抬起 / 触发牌名和攻击意图悬浮框——点牌时目标牌已位移，
      点敌人时悬浮框弹出，都会让出牌失败（实测踩坑）。
      瞬移跳转不经过中间元素，落点后立刻按下，悬浮框来不及出现。
    """
    _require_input(x, y)
    if hover:
        # 给地图留出处理悬停的时间，点击前重新确认窗口。
        pyautogui.moveTo(x, y, duration=0)
        _wait(.10)
        _require_input(x, y)
    log.info(f"点击 ({x:>4}, {y:>4})  ::  {label}")
    pyautogui.click(x, y)


# 鼠标停放点（游戏窗口内的比例坐标）：上方背景墙，没有任何 UI
MOUSE_PARK_FRAC = (0.50, 0.28)


def park_mouse() -> None:
    """
    把鼠标挪到游戏窗口上方的空白背景处。
    ⚠ 鼠标悬停会让【结束回合】按钮高亮变色（实测）、手牌抬起位移，
      模板匹配和 OCR 都会被这些视觉变化干扰——识别截屏前必须让
      鼠标离开任何按钮/卡牌。
    ⚠ 用瞬移：从敌人身上滑行回停靠点会一路扫过手牌，触发牌名悬浮框
      和卡牌抬起，识别截图就带着这些干扰（瞬移一步到位，悬浮框立即消）。
    """
    if not GAME_REGION:
        return
    ax = GAME_REGION[0] + int(GAME_REGION[2] * MOUSE_PARK_FRAC[0])
    ay = GAME_REGION[1] + int(GAME_REGION[3] * MOUSE_PARK_FRAC[1])
    _require_input(ax, ay)
    pyautogui.moveTo(ax, ay, duration=0)


def rel_to_abs(rel):
    """把游戏窗口内的相对坐标转换为绝对屏幕坐标。"""
    return rel[0] + GAME_REGION[0], rel[1] + GAME_REGION[1]


# =============================================================
# 游戏窗口自动定位（仅 Windows）
#   游戏每次启动窗口都居中 → 程序按标题自己找，位置随便放
#   只调用系统 API 查询窗口坐标，不读写游戏内存
# =============================================================
# Windows 窗口 API（DPI 感知设置）
# ⚠ ctypes/wintypes/_WIN_OK 已在文件前面的"视觉工具"区导入，这里只做
#   DPI 感知设置，不要重复定义 _WIN_OK
# =============================================================
if _WIN_OK:
    # 让本进程 DPI 感知：窗口坐标 / 鼠标坐标 / mss 截图像素
    # 三者统一用物理像素（和 setup_helper.py 的行为一致）
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass

# 窗口标题关键词（Steam 英文版 / 中文版都认）
_GAME_TITLE_EXACT = ("slay the spire", "杀戮尖塔")


def _is_game_title(title):
    return title.strip().lower() in _GAME_TITLE_EXACT


def _find_game_hwnd():
    """按标题找到杀戮尖塔窗口句柄；找不到返回 None。"""
    if not _WIN_OK:
        return None
    user32 = ctypes.windll.user32
    found = []

    @ctypes.WINFUNCTYPE(ctypes.c_bool, wintypes.HWND, wintypes.LPARAM)
    def _on_window(hwnd, _):
        # 跳过不可见 / 最小化的窗口
        if not user32.IsWindowVisible(hwnd) or user32.IsIconic(hwnd):
            return True
        n = user32.GetWindowTextLengthW(hwnd)
        if n <= 0:
            return True
        buf = ctypes.create_unicode_buffer(n + 1)
        user32.GetWindowTextW(hwnd, buf, n + 1)
        title = buf.value
        if _is_game_title(title):
            found.append((hwnd, title.strip().lower()))
        return True

    user32.EnumWindows(_on_window, 0)
    return found[0][0] if len(found) == 1 else None


def find_game_window():
    """
    找到杀戮尖塔主窗口，返回其【客户区】(left, top, width, height)；
    找不到返回 None。
    """
    hwnd = _find_game_hwnd()
    if hwnd is None:
        return None
    user32 = ctypes.windll.user32
    # 客户区 = 不含标题栏/边框的游戏画面本身
    rect = wintypes.RECT()
    if not user32.GetClientRect(hwnd, ctypes.byref(rect)):
        return None
    pt = wintypes.POINT(0, 0)
    if not user32.ClientToScreen(hwnd, ctypes.byref(pt)):
        return None
    return (pt.x, pt.y, rect.right - rect.left, rect.bottom - rect.top)


def _require_input(x, y):
    """仅允许在截屏时的游戏客户区内操作。失焦时中止当前动作。"""
    if user_wants_quit():
        raise KeyboardInterrupt
    region = find_game_window()
    if not region or tuple(GAME_REGION) != region or not _game_is_foreground():
        raise InputPaused("窗口失焦、移动或关闭")
    left, top, width, height = region
    if not (left <= x < left + width and top <= y < top + height):
        raise InputPaused(f"坐标超出游戏区域 ({x}, {y})")
    point = wintypes.POINT(int(x), int(y))
    if ctypes.windll.user32.WindowFromPoint(point) != _find_game_hwnd():
        raise InputPaused("目标位置被遮挡")


class InputPaused(RuntimeError):
    pass


def _targeting_arrow(screen):
    """鼠标停靠在上方时，瞄准线由大箭头和一串分离的灰白箭羽组成。"""
    h, w = screen.shape[:2]
    strip = screen[int(.13*h):int(.80*h), int(.24*w):int(.76*w)]
    if not strip.size:
        return False
    hsv = cv2.cvtColor(strip, cv2.COLOR_BGR2HSV)
    gray = cv2.inRange(hsv, (0, 0, 104), (179, 24, 255))
    shapes = cv2.connectedComponentsWithStats(gray)[2][1:].tolist()
    head = any(abs(x + dx/2 - strip.shape[1]/2) < .048*w and y < .18*h
               and .036*w < dx < .085*w and .061*h < dy < .15*h
               and area > .001*w*h for x, y, dx, dy, area in shapes)
    if not head:
        return False
    feathers = [y for x, y, dx, dy, area in shapes
                if .010*w < dx < .026*w and .015*h < dy < .046*h
                and .43 < area/(dx*dy) < .95]
    return len(feathers) >= 4 and max(feathers) - min(feathers) > .13*h


def _deselect_card() -> None:
    """
    出牌失败时调用：取消卡牌的"等待选目标"状态。
    否则被选中的卡会一直保持高亮、【结束回合】按钮一直灰色，
    接下来出的牌也会被这张待选牌的状态干扰。
    ⚠ 取消方式用【右键】：游戏原生支持右键取消选牌，在任何位置点都
      只会取消、绝不会误出牌/误触发 UI。
    ⚠ 左键点窗口顶部旧方案有真实风险：顶部中央是地图/楼层信息区，
      误点会展开地图覆盖层，把接下来的识别和点击全打乱。
    ⚠ 瞬移 + 点完等待：卡牌有"飞回手牌"的返回动画，动画没播完就
      重新扫描/点击，会点到半空中的牌导致再次落空。
    """
    if not GAME_REGION:
        return
    # 战场中上部（敌人上方的纯背景区）：悬停不出意图框、无可点元素
    ax = GAME_REGION[0] + int(GAME_REGION[2] * 0.50)
    ay = GAME_REGION[1] + round(GAME_REGION[3] * 0.35)
    _require_input(ax, ay)
    pyautogui.moveTo(ax, ay, duration=0)
    _wait(.06)
    _require_input(ax, ay)
    pyautogui.mouseDown(ax, ay, button="right")
    try:
        # 避免按下和松开落在同一游戏帧。急停也要释放右键。
        _wait(.12)
    finally:
        ctypes.windll.user32.mouse_event(0x0010, 0, 0, 0, 0)
    _wait(.35)


def _game_is_foreground() -> bool:
    """游戏窗口当前是否拥有前台焦点（失焦时游戏收不到任何点击）。"""
    if not _WIN_OK:
        return False
    hwnd = _find_game_hwnd()
    if hwnd is None:
        return False
    return ctypes.windll.user32.GetForegroundWindow() == hwnd


def raise_game_window() -> bool:
    hwnd = _find_game_hwnd()
    if not hwnd:
        return False
    if not _game_is_foreground():
        ctypes.windll.user32.SetForegroundWindow(hwnd)
    return _game_is_foreground()


_pin_outer_size = None    # pin_game_window 修正过的外框尺寸缓存（防每帧重复调尺寸抖屏）


class _MONITORINFO(ctypes.Structure):
    _fields_ = [
        ("cbSize", wintypes.DWORD),
        ("rcMonitor", wintypes.RECT),
        ("rcWork", wintypes.RECT),      # 工作区（排除任务栏）
        ("dwFlags", wintypes.DWORD),
    ]


def _ensure_window_on_screen(hwnd, user32) -> bool:
    """
    确保游戏窗口【完整落在屏幕工作区内】。
    ⚠ 极其重要，且坑很隐蔽：PrintWindow 能读到被屏幕边缘裁掉的那部分
      画面（所以截图、OCR、模板匹配全都正常），但【鼠标点不到屏幕外的
      坐标】——实测窗口右移出屏幕后，【结束回合】按钮算出来在
      (1746,1021)，而屏幕只有 1707 宽，点了毫无反应，回合永远推进不了，
      bot 就一直卡在同一回合反复点。
    返回是否真的移动过窗口（没超界就完全不动，避免抖动）。
    """
    try:
        # 优先用窗口所在显示器的【工作区】（多屏 / 任务栏都正确处理）
        wl, wt, ww, wh = 0, 0, 0, 0
        try:
            mon = user32.MonitorFromWindow(hwnd, 2)   # MONITOR_DEFAULTTONEAREST
            mi = _MONITORINFO()
            mi.cbSize = ctypes.sizeof(_MONITORINFO)
            if user32.GetMonitorInfoW(mon, ctypes.byref(mi)):
                wl, wt = mi.rcWork.left, mi.rcWork.top
                ww = mi.rcWork.right - mi.rcWork.left
                wh = mi.rcWork.bottom - mi.rcWork.top
        except Exception:
            pass
        if ww <= 0 or wh <= 0:                        # 兜底：主屏
            ww = user32.GetSystemMetrics(0)
            wh = user32.GetSystemMetrics(1)

        wr = wintypes.RECT()
        if not user32.GetWindowRect(hwnd, ctypes.byref(wr)):
            return False
        ow, oh = wr.right - wr.left, wr.bottom - wr.top
        # 窗口比工作区还大（极小屏）时只保证左上角可见，不做无意义拉扯
        nx = min(max(wr.left, wl), max(wl, wl + ww - ow))
        ny = min(max(wr.top, wt), max(wt, wt + wh - oh))
        if (nx, ny) == (wr.left, wr.top):
            return False
        user32.MoveWindow(hwnd, nx, ny, ow, oh, True)
        log.info(f"游戏窗口有部分在屏幕外，已移回屏幕内: "
                 f"({wr.left},{wr.top}) → ({nx},{ny})  工作区 {ww}x{wh}")
        return True
    except Exception as e:
        log.warning(f"校正窗口位置失败: {e}")
        return False


def pin_game_window() -> bool:
    """
    把游戏窗口【客户区】强制调整为 TARGET_CLIENT_SIZE。
    相当于程序替你拖窗口边框（纯系统 API，不碰游戏内存）。
    为什么要钉尺寸：模板匹配对缩放零容忍，窗口尺寸一变模板必失配；
    钉住尺寸后，无论游戏以什么尺寸启动，渲染比例都和模板一致。
    ⚠ 客户区已经正确时【完全不动窗口】——本函数每帧都会被调用，
      多余的 MoveWindow 会让窗口尺寸来回跳，画面肉眼可见地抖动。
    """
    global _pin_outer_size
    if not _WIN_OK or not PIN_WINDOW:
        return False
    hwnd = _find_game_hwnd()
    if hwnd is None:
        return False

    user32 = ctypes.windll.user32

    # ---- 先保证整个窗口都在屏幕内（屏幕外部分识别得到、但点不到） ----
    _ensure_window_on_screen(hwnd, user32)

    # ---- 客户区已经正确：直接返回，绝不碰窗口（防抖动关键） ----
    cr = wintypes.RECT()
    if not user32.GetClientRect(hwnd, ctypes.byref(cr)):
        return False
    if (cr.right - cr.left, cr.bottom - cr.top) == TARGET_CLIENT_SIZE:
        return True

    # ---- 需要调整：优先用上次修正过的外框尺寸 ----
    if _pin_outer_size is not None:
        wr = wintypes.RECT()
        user32.GetWindowRect(hwnd, ctypes.byref(wr))
        ow, oh = _pin_outer_size
        user32.MoveWindow(hwnd, wr.left, wr.top, ow, oh, True)
        cr = wintypes.RECT()
        user32.GetClientRect(hwnd, ctypes.byref(cr))
        if (cr.right - cr.left, cr.bottom - cr.top) == TARGET_CLIENT_SIZE:
            return True
        # 缓存失效（窗口样式变了等），清掉重新估算
        _pin_outer_size = None

    # ---- 首次：AdjustWindowRectEx 估算 + 实测修正 ----
    style = user32.GetWindowLongW(hwnd, -16)      # GWL_STYLE
    exstyle = user32.GetWindowLongW(hwnd, -20)    # GWL_EXSTYLE

    rect = wintypes.RECT(0, 0, TARGET_CLIENT_SIZE[0], TARGET_CLIENT_SIZE[1])
    user32.AdjustWindowRectEx(ctypes.byref(rect), style, False, exstyle)
    outer_w = rect.right - rect.left
    outer_h = rect.bottom - rect.top

    for _ in range(3):
        wr = wintypes.RECT()
        user32.GetWindowRect(hwnd, ctypes.byref(wr))
        # 位置保持不动，只改尺寸
        user32.MoveWindow(hwnd, wr.left, wr.top, outer_w, outer_h, True)

        cr = wintypes.RECT()
        user32.GetClientRect(hwnd, ctypes.byref(cr))
        actual_w = cr.right - cr.left
        actual_h = cr.bottom - cr.top
        if (actual_w, actual_h) == TARGET_CLIENT_SIZE:
            _pin_outer_size = (outer_w, outer_h)   # 缓存修正结果
            return True
        # 误差修正：差多少补多少
        outer_w += TARGET_CLIENT_SIZE[0] - actual_w
        outer_h += TARGET_CLIENT_SIZE[1] - actual_h
    return False


def window_size_ok(tolerance: float = 0.05) -> bool:
    """
    当前窗口尺寸是否与校准基准（TARGET_CLIENT_SIZE）一致。
    偏差超过 tolerance（默认 5%）返回 False——此时模板匹配必失配，
    调用方应退回盲打/暂停点击，而不是拿错位坐标硬点。
    """
    if not GAME_REGION or GAME_REGION[2] <= 0 or GAME_REGION[3] <= 0:
        return False
    dw = abs(GAME_REGION[2] - TARGET_CLIENT_SIZE[0]) / TARGET_CLIENT_SIZE[0]
    dh = abs(GAME_REGION[3] - TARGET_CLIENT_SIZE[1]) / TARGET_CLIENT_SIZE[1]
    return dw <= tolerance and dh <= tolerance


def refresh_game_region() -> None:
    """
    重新定位游戏窗口并更新 GAME_REGION（位置/尺寸变化才写日志）。
    - 位置变了 → 静默更新（拖动窗口、重启居中都自动跟上）
    - 尺寸变了 → 先尝试把尺寸钉回基准（自动纠正）；
      钉不回才更新 + 警告（模板是按基准尺寸截的，可能失配）
    - 找不到窗口 → 保留旧值
    """
    region = find_game_window()
    if region is None or list(region) == list(GAME_REGION):
        return
    old = tuple(GAME_REGION)
    GAME_REGION[:] = list(region)
    if (region[2], region[3]) != (old[2], old[3]):
        # 尺寸变了：先尝试钉回基准尺寸（PIN_WINDOW 开启时），
        # 钉成功就静默跟上，失败才警告（调用方依 window_size_ok 降级）
        if PIN_WINDOW and pin_game_window():
            fixed = find_game_window()
            if fixed is not None:
                GAME_REGION[:] = list(fixed)
                log.info(f"游戏窗口尺寸被改动，已自动钉回 "
                         f"{fixed[2]}x{fixed[3]}")
                return
        log.warning(f"游戏窗口尺寸变化 {old[2]}x{old[3]} → "
                    f"{region[2]}x{region[3]}，且钉回失败；"
                    f"模板可能失配，建议检查窗口或重启 bot")
    else:
        log.info(f"游戏窗口位置更新: {tuple(region)}")


# =============================================================
# 策略：战斗 / 非战斗
# =============================================================
def _turn_banner_visible(screen):
    """回合开始时，中央四个金色大字的暗色横幅会盖住敌人的意图。"""
    h, w = screen.shape[:2]
    patch = screen[int(.49*h):int(.575*h), int(.42*w):int(.58*w)]
    if patch.shape[1] < 4 or not patch.size:
        return False
    gold = cv2.inRange(cv2.cvtColor(patch, cv2.COLOR_BGR2HSV), (15, 120, 182), (32, 255, 255))
    return all(np.mean(part > 0) > .08 for part in np.array_split(gold, 4, axis=1))


def run_combat(sct: "mss.mss", end_turn_xy, screen=None) -> dict:
    """
    已在战斗界面（已定位到结束回合按钮的绝对坐标）。
    OCR 出牌后重新定位手牌。未读到卡牌时等待发牌动画。

    两条路线，自动切换：
        A) OCR 智能模式（card_vision 可用时）——
           读每张牌的类型（攻击→敌人 / 技能,能力→自己）、费用、能量，
           费用 > 剩余能量的牌直接跳过
        B) 盲打模式（OCR 不可用、持续异常或窗口偏离校准尺寸）——
           固定坐标从右往左 + 左侧兜底

    Returns:
        dict: 本回合战斗统计（出牌数、伤害、重试、OCR失败、耗时、模式）
    """
    stats = {
        "cards_played": 0,
        "damage_dealt": 0,
        "target_failures": 0,
        "ocr_failures": 0,
        "energy_used": 0,
        "mode": None,  # "ocr" 或 "blind"
    }

    # 出牌前把游戏窗口调到前台：识别用 PrintWindow 不需要置前，
    # 但鼠标点击必须落在游戏上（被其他窗口盖住时会点歪）
    if not _game_is_foreground():
        raise InputPaused("游戏不在前台")

    # 等待发牌动画结束后再决定是否降级。
    cards, energy, enemies = [], None, []
    previous_empty_zero = False
    button = end_turn_xy
    if card_vision is not None and card_vision.OCR_OK:
        for retry in range(3):
            if retry:
                _phase("settle")
                _wait(0.30)
                park_mouse()
                screen = grab_game(sct)
                _phase("read")
                button, _, _ = _turn_state(screen)
                if not button:
                    stats.update(mode="ocr", attempts=0)
                    return stats
            try:
                if screen is None:
                    screen = grab_game(sct)
                if _turn_banner_visible(screen):
                    # 不沿用上一帧手牌，不把横幅遮住的意图当成无攻击。
                    cards = []
                    previous_empty_zero = False
                    continue
                if _targeting_arrow(screen):
                    log.warning("发现未释放的瞄准箭头，取消选牌并重读手牌")
                    _deselect_card()
                    cards = []
                    previous_empty_zero = False
                    continue
                cards, energy, enemies = card_vision.analyze(screen)
                # 回合刚开始可能仅发出一两张，等首轮 OCR 返回时牌已移位。
                # 只复查一次，避免真实短手牌一直等下去。
                if retry == 0 and energy is not None and energy >= 2 and 0 < len(cards) < 3:
                    log.info("首帧只读到 %d 张牌，等待发牌完成后重新定位", len(cards))
                    cards = []
                    continue
                if cards and (energy is not None or retry or any(c["cost"] == 0 for c in cards)):
                    break
            except (InputPaused, pyautogui.FailSafeException):
                raise
            except Exception as exc:
                previous_empty_zero = False
                stats["ocr_failures"] += 1
                log.warning("识别失败 %s", exc)
                continue
            if previous_empty_zero and energy == 0:
                # 连续两帧空手且能量为零，使用重拍时确认的玩家按钮。
                _click_end_turn(sct, button)
                stats.update(mode="ocr", attempts=0)
                return stats
            previous_empty_zero = energy == 0
        if not cards and stats["ocr_failures"] < 3:
            log.info("尚无可识别手牌，等待下一帧")
            stats.update(mode="ocr", attempts=0)
            _wait(0.5)
            return stats

    if cards and window_size_ok():
        stats["mode"] = "ocr"
        ocr_stats = _combat_play_by_ocr(sct, (screen, cards, energy, enemies))
        ocr_stats["ocr_failures"] += stats["ocr_failures"]
        lost_turn = ocr_stats.pop("lost_turn", False)
        stats.update(ocr_stats)
        if lost_turn:
            return stats
    else:
        stats["mode"] = "blind"
        if cards:
            # 识别到了手牌但窗口尺寸偏离基准超过 5%：模板匹配和坐标
            # 全都不可信，硬点只会连点空——降级走盲打（坐标已按比例
            # 缩放，容忍尺寸变化）。
            log.warning("窗口尺寸偏离校准基准，OCR 模式停用，退回盲打")
        elif card_vision is not None and card_vision.OCR_OK:
            log.info("OCR 没识别到手牌（可能不在玩家回合），退回盲打")
        blind_stats = _combat_play_blind(sct)
        blind_stats["ocr_failures"] += stats["ocr_failures"]
        lost_turn = blind_stats.pop("lost_turn", False)
        stats.update(blind_stats)
        if lost_turn:
            return stats

    _wait(0.12)

    # 重新判断回合是否已结束，战后面板上禁止沿用之前的按钮位置。
    latest = grab_game(sct)
    button, _, _ = _turn_state(latest)
    if button and not _targeting_arrow(latest):
        if not _click_end_turn(sct, button):
            raise InputPaused("结束回合多次没有生效，已停止重复点击")

    # 主循环重新确认玩家回合，点完按钮不再固定等待。

    return stats


def _effective_hp(enemy):
    """已看到盾但读不清数字时，仍可攻击，不能据此放弃防御。"""
    hp = _hp_num(enemy.get("hp"))
    if not hp:
        return 0
    block = enemy.get("block", 0)
    return hp + block if block is not None else float("inf")


def _pick_focus_target(enemies):
    """优先选择需要伤害最小的活敌，返回坐标和包含格挡的所需伤害。"""
    targets = [(_effective_hp(e), e["cx"], e["cy"]) for e in enemies]
    live = [t for t in targets if t[0] > 0]
    if not live:
        return None
    needed, x, y = min(live)
    return (x, y, needed)


def _scaled_dx(px: int) -> int:
    """720p 校准的横向像素偏移 → 当前窗口宽度下的等效偏移。"""
    if not GAME_REGION or GAME_REGION[2] <= 0:
        return px
    return int(px * GAME_REGION[2] / 1280)


def _scaled_dy(px: int) -> int:
    """720p 校准的纵向像素偏移 → 当前窗口高度下的等效偏移。"""
    if not GAME_REGION or GAME_REGION[3] <= 0:
        return px
    return int(px * GAME_REGION[3] / 720)


# =============================================================
# 出牌策略（替换"从右往左纯位置顺序"的盲出）
# 视觉 bot 可用信息：手牌(name/type/cost)、能量、敌人(cx/cy/hp)、
# 敌人攻击意图（红色图标）、玩家当前/上回合血量。
# 决策：先看意图估出本回合要挨多少，再决定格挡优先还是全力输出。
# =============================================================

# 斩杀估算只计入伤害已知的牌。
_CARD_DAMAGE = {
    "打击": 6, "痛击": 8,          # 铁甲基础
    "铁斩波": 5, "重刃": 14, "愤怒": 6, "起手挥击": 9,
    "打击+": 9, "痛击+": 10, "愤怒+": 8, "中和": 3, "中和+": 4,
    "勾拳": 12, "劈砍": 10, "顺劈": 8,
    "闪电霹雳": 4, "闪电霹雳+": 7, "狂野打击": 12, "狂野打击+": 17,
    "顺劈斩": 8, "顺劈斩+": 11, "顺劈+": 11,
    "铁斩波+": 7, "剑柄打击": 9, "剑柄打击+": 10, "上勾拳": 13, "上勾拳+": 13,
    "双重打击": 10, "双重打击+": 14, "重锤": 32, "重锤+": 42,
}
# 格挡牌 → 格挡值（铁甲基础：防御 5；格挡不滚存，够用就行）
_CARD_BLOCK = {
    "防御": 5, "防御+": 8, "耸肩无视": 8, "耸肩无视+": 11,
    "铁斩波": 5, "铁斩波+": 7,
    "火焰屏障": 12, "火焰屏障+": 16, "幽灵铠甲": 10, "幽灵铠甲+": 13,
}
# 全体攻击牌（多敌人时优先用，伤害效率翻倍）
_AOE_CARDS = {"横扫", "旋风斩", "闪电霹雳", "雷电霹雳", "雷暴", "地震", "顺劈", "顺劈斩"}

_last_hp_seen = None             # 跨回合记住玩家血量 → 差值即上回合实挨伤害


def _hud_number(crop):
    """读界面上独立的一至两位白字，原图与增强图须读出同一数字。"""
    if not crop.size or not card_vision or not card_vision.OCR_OK:
        return None
    mask = cv2.inRange(crop, (160, 172, 160), (255, 255, 255))
    # 抗锯齿可能把 7 的横线与斜线分开一像素。仅连接纵向断笔，避免粘连十位与个位。
    strokes = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 1), np.uint8))
    boxes = [(x, y, x+w, y+h) for x, y, w, h, area in
             cv2.connectedComponentsWithStats(strokes)[2][1:].tolist()
             if 3 <= w <= 12 and 8 <= h <= 15 and area >= 13]
    n = len(boxes)
    if not 1 <= n <= 2:
        return None
    x, y = min(b[0] for b in boxes), min(b[1] for b in boxes)
    right, bottom = max(b[2] for b in boxes), max(b[3] for b in boxes)
    if bottom-y > 15 or right-x > 22:
        return None
    raw = crop[y:bottom, x:right]
    binary = cv2.cvtColor(mask[y:bottom, x:right], cv2.COLOR_GRAY2BGR)
    # OCR 经常过滤单字。并排输入两种图像，只需识别一次。
    gap = np.zeros((bottom-y, 2, 3), np.uint8)
    pair = np.hstack([raw, gap, binary])
    try:
        items = card_vision.ocr_all(pair)
        if not items:
            # 部分 OCR 版本忽略紧贴边缘的小数字，放大并留边，仍要求两份读数相同。
            large = cv2.resize(pair, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
            items = card_vision.ocr_all(cv2.copyMakeBorder(
                large, 8, 8, 8, 8, cv2.BORDER_CONSTANT))
        if not items and n == 1:
            # 极细的斜笔在二值化时可能消失，保留灰度再读一次。
            items = card_vision.ocr_all(np.hstack([raw, gap, cv2.convertScaleAbs(raw, alpha=1.2)]))
    except Exception as exc:
        log.debug("战斗数字识别失败 %s", exc)
        return None
    digits = "".join(it["text"] for it in items).replace(" ", "")
    if len(digits) == 2*n and re.fullmatch(r"[1-9][0-9]?", digits[:n]) and digits[n:] == digits[:n]:
        return int(digits[:n])
    return None


def _combat_blocks(screen, enemies):
    """按盾牌与血条的相对位置分配格挡。坐标统一到 1280×720。"""
    h, w = screen.shape[:2]
    frame = screen if (w, h) == (1280, 720) else cv2.resize(screen, (1280, 720))
    strip = frame[300:605]
    mask = cv2.inRange(cv2.cvtColor(strip, cv2.COLOR_BGR2HSV), (88, 65, 80), (100, 150, 255))
    shields = []
    for x, y, sw, sh, area in cv2.connectedComponentsWithStats(mask)[2][1:].tolist():
        if 21 <= sw <= 36 and 22 <= sh <= 37 and area >= 170:
            shields.append((x + sw//2, 300 + y + sh//2))

    def read(points, default):
        if not points:
            return default
        if len(points) != 1:
            return None
        x, y = points[0]
        return _hud_number(frame[y-9:y+9, x-12:x+12])

    player = read([(x, y) for x, y in shields if 185 < x < 280 and 450 < y < 570], None)
    blocks = []
    for enemy in enemies:
        cx, cy = enemy["cx"] * 1280/w, enemy["cy"] * 720/h + 60
        blocks.append(read([(x, y) for x, y in shields
                            if 45 < cx-x < 145 and abs(cy-y) < 12], 0))
    return player, blocks


def _vulnerable_targets(screen, enemies):
    """核对血条下方的粉色裂心。只归给一个敌人，不用怪物本体的颜色。"""
    h, w = screen.shape[:2]
    frame = screen if (w, h) == (1280, 720) else cv2.resize(screen, (1280, 720))
    result = [False] * len(enemies)
    for i, foe in enumerate(enemies):
        cx, cy = round(foe["cx"]*1280/w), round(foe["cy"]*720/h) + 60
        left = max(0, cx-118)
        strip = frame[max(0, cy+6):cy+35, left:cx+52]
        if not strip.size:
            continue
        pink = cv2.inRange(cv2.cvtColor(strip, cv2.COLOR_BGR2HSV),
                           (168, 80, 130), (179, 170, 250))
        closed = cv2.morphologyEx(pink, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        for x, y, dx, dy, area in cv2.connectedComponentsWithStats(closed)[2][1:].tolist():
            if not (17 <= dx <= 25 and 16 <= dy <= 23 and 145 <= area <= 365
                    and abs(y+dy/2-14) <= 4):
                continue
            # 顶部两瓣之间有深色缺口，下沿收窄。排除粉色装饰和数字。
            tile = cv2.resize(pink[y:y+dy, x:x+dx], (20, 20), interpolation=cv2.INTER_AREA)
            if (tile[3:8, 2:6].mean() > 140 and tile[3:8, 14:18].mean() > 140
                    and tile[2:7, 8:12].mean() < 128 and tile[16:].mean() < 130):
                result[i] = True
                break
    return result


def _attack_intent(patch):
    """返回是否有攻击图标和可读伤害。小红剑数字不清时仍保留攻击意图。"""
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    red = cv2.inRange(hsv, (0, 110, 125), (13, 255, 255)) | cv2.inRange(
        hsv, (170, 110, 125), (180, 255, 255))
    sword = False
    for x, y, w, h, area in cv2.connectedComponentsWithStats(red)[2][1:].tolist():
        if not (18 <= w <= 42 and 18 <= h <= 42 and area >= 100):
            continue
        cx, cy = x+w//2, y+h//2
        if abs(cx-patch.shape[1]//2) > 22:
            continue
        sword = True
        damage = _hud_number(patch[cy+5:cy+24, max(0, cx-32):cx+10])
        if damage is not None:
            return True, damage
    # 较大的剑、爪等攻击图标沿用红色面积判断。
    broad = cv2.inRange(hsv, (0, 120, 120), (25, 255, 255)) | cv2.inRange(
        hsv, (170, 120, 120), (180, 255, 255))
    return sword or cv2.countNonZero(broad) >= 300, None


def _enemy_intents(screen, enemies):
    """分开返回确认的伤害和只有图标的攻击数。后者只用于出牌估算。"""
    h, w = screen.shape[:2]
    known = estimated = attacks = 0
    for enemy in enemies:
        x, y = int(enemy["cx"]), int(enemy["cy"])
        dx = round(w * 80 / 1280)
        patch = screen[max(0, y-round(h*200/720)):max(0, y-round(h*30/720)),
                       max(0, x-dx):min(w, x+dx)]
        if patch.size:
            attacking, damage = _attack_intent(cv2.resize(patch, (160, 170)))
            if attacking:
                attacks += 1
                known += damage or 0
                estimated += int(damage is None)
    return attacks, known, estimated


def _read_battle_context(screen_bgr, enemies):
    """
    读战场上下文：返回 (攻击意图敌人数, 本回合预计挨伤害,
                      玩家当前HP, 玩家最大HP)。

    优先读红剑旁的伤害。只有图标、读不到数值时按每只 9 点和历史掉血估计。
    """
    global _last_hp_seen
    h, w = screen_bgr.shape[:2]
    # 手牌扫描已经覆盖角色脚下的血条，缺失时再读顶栏。
    cached_hp = card_vision.last_player_hp(screen_bgr) if card_vision else None
    hp_cur, hp_max = cached_hp or (None, None)
    try:
        crop = screen_bgr[:int(h * 0.14), :int(w * 0.35)]
        if card_vision and hp_cur is None and crop.size:
            big = cv2.resize(crop, None, fx=3, fy=3,
                             interpolation=cv2.INTER_CUBIC)
            for it in card_vision.ocr_all(big):
                m = re.search(r"(\d+)\s*/\s*(\d+)", it["text"])
                if m:
                    current, maximum = map(int, m.groups())
                    if 0 <= current <= maximum and maximum > 0:
                        hp_cur, hp_max = current, maximum
                        break
    except Exception:
        pass

    n_attack = known_damage = estimated = 0
    try:
        n_attack, known_damage, estimated = _enemy_intents(screen_bgr, enemies)
    except (cv2.error, KeyError, TypeError, ValueError) as exc:
        log.debug("敌人意图识别失败 %s", exc)

    delta = 0
    if hp_cur is not None and _last_hp_seen is not None:
        d = _last_hp_seen - hp_cur
        if 0 < d < 60:              # 过滤治疗/最大生命变化等异常
            delta = d
    if hp_cur is not None:
        _last_hp_seen = hp_cur
    if n_attack:
        threat = max(delta, known_damage + 9 * estimated) if estimated else known_damage
    elif delta:
        # 过渡帧（"玩家回合"横幅）意图图标还没渲染出来，但上回合
        # 确实挨了打 → 保守按上回合实挨伤害估，别把 threat 记成 0
        threat = delta
    else:
        threat = 0
    return n_attack, threat, hp_cur, hp_max


def _defense_plan(cards, missing, energy):
    """最多提前两张牌。先补足伤害缺口，再省能量，同费时优先兼有输出的牌。"""
    if missing <= 0:
        return ()
    blocks = [c for c in cards if c["name"] in _CARD_BLOCK]
    best, plan = (), ()
    for count in (1, 2):
        for group in combinations(blocks, count):
            cost = sum(c["cost"] if c["cost"] is not None else 1 for c in group)
            if energy is not None and cost > energy:
                continue
            block = sum(_CARD_BLOCK[c["name"]] for c in group)
            damage = sum(_CARD_DAMAGE.get(c["name"], 0) for c in group)
            score = (min(block, missing), -cost, damage, -count)
            if score > best:
                best, plan = score, group
    return plan


def _attack_damage(card, foe):
    """易伤按每段伤害向下取整，再累加。没有把握的加成不计入。"""
    damage = _CARD_DAMAGE.get(card["name"], 0)
    if not foe.get("vulnerable"):
        return damage
    hits = 2 if card["name"].rstrip("+") == "双重打击" else 1
    return (damage // hits * 3 // 2) * hits


def _strong_opening(cards, enemies, energy):
    """能一回合打掉至少四成有效生命时，不把所有能量留给慢启动能力。"""
    if len(enemies) != 1 or energy is None or energy < 1:
        return False
    foe = enemies[0]
    needed = _effective_hp(foe)
    if needed <= 0:
        return False
    attacks = [c for c in cards if c["type"] == "攻击" and c["cost"] is not None]
    return any(sum(c["cost"] for c in group) <= energy
               and sum(_attack_damage(c, foe) for c in group) * 5 >= needed * 2
               for n in range(1, min(4, len(attacks))+1)
               for group in combinations(attacks, n))


def _attack_plan(cards, enemies, energy):
    """按基础伤害估算。返回优先攻击组、能否结束战斗；多敌时只预判单张击杀。"""
    focus = _pick_focus_target(enemies)
    if not focus:
        return (), False
    attacks = [c for c in cards if c["type"] == "攻击"
               and c["name"] in _CARD_DAMAGE and c["cost"] is not None]
    if len(enemies) > 1:
        best, pick, finish = (), None, False
        focused = next(e for e in enemies if (e["cx"], e["cy"]) == focus[:2])
        for card in attacks:
            if energy is not None and card["cost"] > energy:
                continue
            damage = _attack_damage(card, focused)
            aoe = card["name"].rstrip("+") in _AOE_CARDS
            targets = enemies if aoe else [focused]
            kills = sum(0 < _effective_hp(e) <= _attack_damage(card, e) for e in targets)
            if not kills:
                continue
            score = (kills, -card["cost"], aoe, damage)
            if score > best:
                best, pick, finish = score, card, kills == len(enemies)
        return ((pick,) if pick else ()), finish

    # 单目标优先少出牌，同样张数优先低费。每次真正出牌后都会重读血量。
    limit = 1 if energy is None else min(4, len(attacks))
    for count in range(1, limit + 1):
        plan, best_cost = (), float("inf")
        for group in combinations(attacks, count):
            cost = sum(c["cost"] for c in group)
            if cost >= best_cost or (energy is not None and cost > energy):
                continue
            if sum(_attack_damage(c, enemies[0]) for c in group) >= focus[2]:
                plan, best_cost = group, cost
        if plan:
            return plan, True
    return (), False


_HP_COST = {"御血术": 2, "放血": 3, "祭品": 6}


def _can_pay_hp(card, hp):
    loss = _HP_COST.get(card["name"].rstrip("+"), 0)
    return not loss or (hp is not None and hp > loss)


def _useful_energy_gain(card, hand, energy, hp):
    """放血不抽牌。确认有能用上这笔能量的手牌，才考虑扣血。"""
    if card["name"].rstrip("+") != "放血":
        return True
    if energy is None or not _can_pay_hp(card, hp):
        return False
    gain = 3 if card["name"].endswith("+") else 2
    return any(other["type"] in ("攻击", "技能", "能力")
               and other["cost"] is not None and energy < other["cost"] <= energy + gain
               and _can_pay_hp(other, hp - _HP_COST["放血"]) for other in hand)


def _choose_order(cards, enemies, threat=0, hp=None, block_so_far=0,
                  hp_max=None, energy=None):
    """按本轮威胁、现有格挡、费用和可击杀目标给可用牌排序。"""
    # 零能耗也可能要支付生命，血量不明或会致死时不出。
    cards = [c for c in cards if _can_pay_hp(c, hp)]
    hp = hp or 80
    attacks, finish = _attack_plan(cards, enemies, energy)
    missing = max(0, threat - block_so_far)
    defense = () if finish else _defense_plan(cards, missing, energy)
    attack_ids = {id(c) for c in attacks}
    block_ids = {id(c) for c in defense}
    quick = (any(c["name"].rstrip("+") == "恶魔形态" for c in cards)
             and _strong_opening(cards, enemies, energy))
    has_attack = any(c["type"] == "攻击" for c in cards)
    if missing >= hp:
        defend_base = 2500
    elif missing >= hp * .4:
        defend_base = 1200
    elif missing >= hp * .2 or (hp_max and hp < .65 * hp_max):
        # 需要保命时不能让高费能力先把格挡所需的能量用掉。
        defend_base = 1100
    else:
        defend_base = 100

    def score(c):
        name, kind = c["name"], c["type"]
        if kind == "状态":
            base = 0
        elif id(c) in attack_ids:
            base = 2000
        elif has_attack and c["cost"] == 0 and name.rstrip("+") in ("活动肌肉", "狂怒"):
            base = 1050   # 本回合增益应在攻击之前使用
        elif quick and name.rstrip("+") == "恶魔形态" and c["cost"] == energy:
            base = 400
        elif kind == "能力":
            base = 1000
        elif kind == "攻击":
            if len(enemies) > 1 and name.rstrip("+") in _AOE_CARDS:
                base = 900 + 40 * len(enemies)
            else:
                base = 500
        elif kind == "技能" and name not in _CARD_BLOCK:
            base = 300
        else:
            base = 100
        if id(c) in block_ids:
            base = max(base, defend_base)
        return base, c["cost"] or 0, _CARD_DAMAGE.get(name, 0)

    return sorted(cards, key=score, reverse=True)


def _playable(card, energy):
    """能量未知或已经用完时只允许确认的零费牌。"""
    if card["type"] == "状态":
        return card["name"] == "黏液" and energy is not None and energy >= 1
    if card["type"] == "诅咒":
        return False
    cost = card["cost"]
    if energy is None or energy <= 0:
        return cost == 0
    return cost is None or cost <= energy


def _target_plan(card, enemy=None):
    """每次尝试的位置。None 表示自己，其余为相对敌人身体的偏移。"""
    name = card["name"].rstrip("+")
    if card["type"] == "攻击" or _is_enemy_targeted_skill(name):
        # 小怪的血条上方 60px 已经靠近头顶。只调整落点，保留意图和盾牌的参照坐标。
        # 看最大生命，避免把残血的大怪也当成小怪。
        max_hp = str((enemy or {}).get("hp", "")).partition("/")[2]
        if max_hp.isdecimal() and 0 < int(max_hp) <= 16:
            return ((0, 22), (0, 15), (0, 30))
        return ((0, 0), (0, 15), (0, -15))
    if card["type"] == "能力" or name in card_vision.NAME_TO_TYPE:
        return (None, None)
    return (None, (0, 0))


def _hand_sample(frame):
    """只比较手牌中部，避开能量特效、敌人待机动作和右侧按钮。"""
    h, w = frame.shape[:2]
    band = frame[round(h * .81):round(h * .96), round(w * .23):round(w * .77)]
    small = cv2.resize(band, (128, 24), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)


def _settled_frame(sct, before, failures):
    """手牌重排后连续两次稳定才提前识别。没变化或重试时给足动画时间。"""
    if failures:
        _wait(1.05)
        return grab_game(sct)
    start = time.monotonic()
    initial = _hand_sample(before)
    previous, stable = initial, 0
    origin = _frame_origin()
    for delay in (.24, .34, .44, .54, .64, .74, .85):
        _wait(max(0, start + delay - time.monotonic()))
        frame = grab_game(sct)
        if time.monotonic() >= start + .85:
            return frame
        if origin != _frame_origin() or frame.shape != before.shape:
            # 截图途径变更会造成整幅平移，不能算作手牌重排。
            _wait(max(0, start + .85 - time.monotonic()))
            return grab_game(sct)
        sample = _hand_sample(frame)
        changed = np.mean(cv2.absdiff(initial, sample) > 20) >= .08
        still = np.mean(cv2.absdiff(previous, sample) > 12) < .015
        stable = stable + 1 if changed and still else 0
        if stable >= 2:
            break
        previous = sample
    return frame


class _PotionSlot(NamedTuple):
    x: int
    y: int
    filled: bool


def _potion_slots(frame):
    """按顶栏红心定位。空瓶也有灰白高光，必须核对亮区面积和瓶内颜色。"""
    h, w = frame.shape[:2]
    if h < 100 or not 1.65 < w/h < 1.9:
        return ()
    strip = cv2.resize(frame[:round(h*.15)], (1280, 108), interpolation=cv2.INTER_AREA)
    # 战后回血动画会把红心染成黄橙色。
    heart = cv2.inRange(strip[:, 145:190], (0, 0, 145), (119, 255, 255))
    hearts = [(145+x+dx//2, y+dy//2+2)
              for x, y, dx, dy, area in cv2.connectedComponentsWithStats(heart)[2][1:].tolist()
              if 15 <= dx <= 26 and 12 <= dy <= 24 and 120 <= area <= 340]
    if len(hearts) != 1:
        return ()
    anchor, y = hearts[0]
    if not (163 <= anchor <= 177 and 16 <= y <= 88):
        return ()
    slots = []
    for offset in range(189, 189+5*38, 38):
        x = anchor + offset
        patch = strip[y-14:y+15, x-15:x+16]
        hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
        sat, val = hsv[:, :, 1], hsv[:, :, 2]
        bright = np.count_nonzero(val >= 156)
        colored = np.count_nonzero((sat >= 97) & (val >= 104))
        visible = np.count_nonzero(val >= 96)
        if visible < 25:
            break  # 药水腰带会增加槽位，超出最后一格是纯色背景
        if bright >= 95 or colored >= 45:
            filled = True
        elif visible >= 95 and bright < 75 and colored < 20:
            filled = False
        else:
            return ()  # 遮挡或动画期间不把未知当成已满
        slots.append(_PotionSlot(round(x*w/1280), round(y*h/720), filled))
    return tuple(slots) if len(slots) >= 2 else ()


def _potion_text(frame, slot, menu=False):
    """药水提示在瓶子下方，展开菜单后提示移到右侧。统一按槽位相对坐标读取。"""
    h, w = frame.shape[:2]
    sx, sy = w/1280, h/720
    x, y = slot.x, slot.y
    bounds = (-120, 35, 375, 231) if menu else (-124, 24, 132, 115)
    left, top, right, bottom = bounds
    items = card_vision._ocr_crop(frame, round(x+left*sx), round(y+top*sy),
                                  round(x+right*sx), round(y+bottom*sy), scale=2.5/sx)
    return [("".join(it["text"].split()), (it["cx"]-x)/sx, (it["cy"]-y)/sy)
            for it in items]


def _hover_potion_name(sct, slot):
    """只移动鼠标看说明。真正用药前还要复核菜单。"""
    left, top = _frame_origin()
    x, y = left + slot.x, top + slot.y
    _require_input(x, y)
    pyautogui.moveTo(x, y, duration=0)
    _wait(.3)
    _require_input(x, y)
    items = _potion_text(grab_game(sct), slot)
    names = [t for t, dx, dy in items if -85 < dx < 45 and 43 < dy < 66]
    return names[0] if len(names) == 1 else None


_TARGET_POTIONS = ("火焰药水", "虚弱药水", "恐惧药水", "毒药水")


def _potion_button(frame, slot, name):
    """只接受与药名相符的白色操作按钮，丢弃仅作定位参照。"""
    items = _potion_text(frame, slot, menu=True)
    buttons = [(t, x, y) for t, x, y in items
               if t in ("饮用", "投掷", "丢弃") and abs(x) < 22 and 88 < y < 126]
    discard = any(t == "丢弃" and abs(x) < 22 and 164 < y < 201 for t, x, y in items)
    same = any(t == name and 126 < x < 260 and 70 < y < 94 for t, x, y in items)
    if len(buttons) != 1 or not discard or not same:
        return None
    action, dx, dy = buttons[0]
    allowed = ("投掷",) if name in _TARGET_POTIONS else ("饮用",)
    if name == "爆炸药水":
        allowed = ("投掷", "饮用")  # 全体效果无须点选敌人
    if action not in allowed:
        return None
    h, w = frame.shape[:2]
    x = slot.x + round(dx*w/1280)
    y = slot.y + round(dy*h/720)
    dx, dy = round(w*.021), round(h*.019)
    text = frame[y-dy:y+dy, x-dx:x+dx]
    if cv2.countNonZero(cv2.inRange(text, (145, 165, 165), (255, 255, 255))) < .035*dx*dy:
        return None
    return action, x, y


def _potion_order(cards, energy, enemies, hp, max_hp, incoming, full):
    """按当前危险程度排序。只使用无需额外选牌的药水，能直接斩杀时留药。"""
    if not (hp and max_hp and 0 < hp <= max_hp and energy and energy > 0 and enemies):
        return ()
    if not all(_hp_num(e["hp"]) for e in enemies) or _attack_plan(cards, enemies, energy)[1]:
        return ()
    defense = _defense_plan(cards, incoming, energy)
    gap = incoming - sum(_CARD_BLOCK[c["name"]] for c in defense)
    urgent = gap >= hp
    low = hp * 2 <= max_hp
    order = []
    if gap >= 16 or urgent:
        order.append("幽灵罐")
    if gap >= 8 or (full and gap >= 5) or urgent:
        order.append("格挡药水")
    if (low or full or urgent) and (max_hp-hp)*5 >= max_hp:
        order.append("鲜血药水")
    if max_hp-hp >= 15 and (full or low):
        order.append("再生药水")
    if full:
        order.append("水果汁")
    focus = _pick_focus_target(enemies)
    if focus and focus[2] <= 20 and (full or gap > 0):
        order.append("火焰药水")
    pressure = (incoming >= 12 and gap > 0) or (low and incoming > 0)
    if (full or pressure) and sum(_hp_num(e["hp"]) for e in enemies) >= 12:
        if len(enemies) > 1:
            order.append("爆炸药水")
        if focus and focus[2] < float("inf"):
            if "火焰药水" not in order:
                order.append("火焰药水")
            if gap > 0 and len(enemies) == 1:
                order.append("虚弱药水")
            if any(c["type"] == "攻击" for c in cards):
                order.append("恐惧药水")
            order.append("毒药水")
        if gap > 0:
            order.extend(("钢之精华", "敏捷药水", "荆棘药水"))
            if defense:
                order.append("速度药水")
        attacks = sum(c["type"] == "攻击" for c in cards)
        if attacks:
            order.append("力量药水")
            if attacks >= 2:
                order.append("类固醇药水")
        if sum(c["cost"] or 0 for c in cards) >= energy+2:
            order.append("能量药水")
        order.extend(("熔炉的祝福", "精炼混沌", "先古药水"))
    return order


def _throw_at_enemy(sct, menu, origin, slot, enemies):
    """菜单关闭后重读血条，只向原集火目标投掷。"""
    aim = grab_game(sct)
    if aim.shape != menu.shape or _frame_origin() != origin or not _turn_state(aim)[0]:
        raise InputPaused("投掷时窗口或回合变化，未点选敌人")
    h, w = aim.shape[:2]
    if any(t in ("投掷", "丢弃") and abs(x) < 22
           for t, x, y in _potion_text(aim, slot, menu=True)):
        raise InputPaused("投掷菜单尚未关闭，未点选敌人")
    focus = _pick_focus_target(enemies)
    fresh = card_vision._extract_enemies(_screen_text(aim), w, h)
    matches = []
    if focus:
        x, y, _ = focus
        hp = next(e["hp"] for e in enemies if (e["cx"], e["cy"]) == (x, y))
        matches = [e for e in fresh if e["hp"] == hp and abs(e["cx"]-x) < .025*w
                   and abs(e["cy"]-y) < .04*h and .35*w < e["cx"] < .97*w
                   and .34*h < e["cy"] < .74*h]
    latest = grab_game(sct)
    if latest.shape != aim.shape or _frame_origin() != origin or not _turn_state(latest)[0]:
        raise InputPaused("投掷前战场已变，未点击")
    if len(matches) == 1:
        # OCR 耗时期间只比较血条数字区域，避免待机动画造成误判。
        x = matches[0]["cx"]
        y = matches[0]["cy"] + round(60*h/720)
        roi = np.s_[y-9:y+9, x-22:x+22]
        if np.mean(cv2.absdiff(aim[roi], latest[roi])) > 12:
            matches.clear()
    if len(matches) != 1:
        _deselect_card()
        raise InputPaused("无法确认原投掷目标，已尝试右键取消")
    enemy = matches[0]
    click(origin[0]+enemy["cx"], origin[1]+enemy["cy"], "药水投掷目标", hover=True)
    _wait(.32)
    park_mouse()


def _try_combat_potion(sct, frame, cards, energy, enemies, hp, max_hp, block):
    slots = _potion_slots(frame)
    occupied = [s for s in slots if s.filled]
    if not occupied or not cards or not enemies:
        return False
    # 背景火光可能造成假意图。用药只计可读的攻击数字，不采用兜底估值。
    damage = _enemy_intents(frame, enemies)[1]
    order = _potion_order(cards, energy, enemies, hp, max_hp, max(0, damage-block),
                          len(occupied) == len(slots))
    if not order:
        return False
    choices = {}
    for slot in occupied:
        name = _hover_potion_name(sct, slot)
        if name in order:
            choices[name] = slot
        if name == order[0]:
            break
    park_mouse()
    if not choices:
        return False
    name = next(n for n in order if n in choices)
    slot = choices[name]
    _wait(.15)
    current = grab_game(sct)
    if (not _turn_state(current)[0] or _targeting_arrow(current)
            or _potion_slots(current) != slots):
        raise InputPaused("用药前回合或药水栏已改变，未操作")
    gx, gy = _frame_origin()
    click(gx + slot.x, gy + slot.y, "药水菜单·" + name, hover=True)
    _wait(.25)
    park_mouse()
    _wait(.15)
    menu = grab_game(sct)
    if menu.shape != current.shape or _frame_origin() != (gx, gy):
        raise InputPaused("打开药水菜单时截图区域变化")
    button = _potion_button(menu, slot, name)
    if not button or not _turn_state(menu)[0]:
        raise InputPaused("无法确认药名及用药按钮，保留药水，未点丢弃")
    # OCR 期间菜单可能被手动关闭。核对按钮区域后再提交一次点击。
    latest = grab_game(sct)
    action, x, y = button
    if (latest.shape != menu.shape or _frame_origin() != (gx, gy) or not _turn_state(latest)[0]
            or np.mean(cv2.absdiff(menu[y-15:y+15, x-32:x+32],
                                   latest[y-15:y+15, x-32:x+32])) > 5):
        raise InputPaused("药水菜单已改变，停止用药")
    gx, gy = _frame_origin()
    click(gx+x, gy+y, action + "·" + name, hover=True)
    # 菜单按游戏帧处理松键，立刻移走鼠标只会收起菜单。
    _wait(.32)
    park_mouse()
    if name in _TARGET_POTIONS:
        _wait(.15)
        _throw_at_enemy(sct, menu, (gx, gy), slot, enemies)
    _wait(2.4 if name == "精炼混沌" else .8)
    after = _potion_slots(grab_game(sct))
    if len(after) != len(slots) or after[slots.index(slot)].filled:
        raise InputPaused("用药后未确认空槽，停止重复用药")
    log.info("已%s%s，确认第%d格空出，重新读取战场", action, name, slots.index(slot)+1)
    return True


def _combat_play_by_ocr(sct: "mss.mss", first_frame=None) -> dict:
    """
    智能出牌：每出一张牌都【重新截图 + OCR】再点下一张。
    ⚠ 不能用回合开始时的坐标快照连打：出牌后手牌会重新居中排列，
      剩余牌漂移可达 80px（远超卡牌半宽）——点旧坐标会点空，
      攻击牌就"选不中、打不出去"（实测卡牌实际位置 vs 快照偏差）。
      每次重扫还能顺带拿到最新的能量和敌人血量（集火目标随伤害切换）。
      - 攻击牌：先点牌、再点【集火目标】——血量最低的活敌；
        AOE 牌（横扫/旋风等）点任意敌人都生效
      - 技能/能力牌：点自己（无需目标的会自动生效）
      - 少数"指定敌人"的技能牌（如缴械）：点集火目标

    Returns:
        dict: 统计信息（cards_played, damage_dealt, target_failures, ocr_failures, energy_used）
    """
    played_total = 0
    attempts = 0
    errors = 0
    mode = "ocr"
    blacklist = []           # 记住点不出去的牌，保留同名的其他手牌
    lost_turn = False

    def same_card(a, b):
        # 名字中心会随动画移动几像素，不能用整除分桶，399→400 就能跨桶。
        return a["name"] == b["name"] and abs(a["cx"] - b["cx"]) <= _scaled_dx(45)

    prev_count = None        # 上一轮扫描的手牌数（用于校验出牌是否生效）
    last_focus = None
    prev_pick = None         # 上一张尝试打出的牌
    prev_energy = None       # 上一轮扫描的能量（成功校验的第二依据）
    prev_was_targeted = False  # 上一张牌是否需要点敌人（失败处理策略不同）
    threat = None            # 本回合预计挨的伤害（意图确认前每轮重读）
    ctx_logged = False       # "未检测到意图"日志每回合只打一次
    potion_checked = False   # 回合开始只决策一次，用药后不沿用旧手牌
    my_hp = my_hp_max = None # 玩家当前 / 最大血量
    block_this_turn = 0      # 本回合已打出的格挡值
    target_fail = 0          # 同一张牌连续点空的次数
    total_target_failures = 0  # 累计重试次数（用于统计）
    ocr_fail = 0             # OCR 连续异常计数（单次异常先重试，别直接放弃）

    # 伤害估算：记录每轮扫描时集火目标的血量，出牌后血量下降即算作伤害
    total_damage = 0

    # 多目标伤害统计：跟踪所有敌人血量（用于 AOE / 多目标攻击）
    prev_enemies = []  # 上一轮所有敌人列表 [(cx, hp), ...] 按 cx 排序

    # 能量消耗统计：记录出牌前的能量，在下一轮扫描时计算差值
    total_energy_used = 0

    while True:  # 最后一次操作后再读一帧，确认是否打出
        # 出牌循环一跑就是十几秒，期间用户可能点了 IDE/浏览器 →
        # 游戏失焦或被盖住 → 点击全部落空（实测随机一半出牌失败的
        # 元凶）。每轮都清遮挡 + 检查前台焦点。
        if not _game_is_foreground():
            raise InputPaused("出牌时失焦")

        # ---- 重新识别（鼠标先停靠，避免悬停让卡牌抬起/按钮变色） ----
        cancelled = False
        try:
            if first_frame is not None:
                screen, cards, energy, enemies = first_frame
                first_frame = None
            else:
                park_mouse()
                if prev_pick is not None and not ocr_fail:
                    _phase("settle")
                    screen = _settled_frame(sct, screen, target_fail)
                    _phase("read")
                else:
                    screen = grab_game(sct)
                # 上一张牌可能已结束战斗，不在结算画面继续找牌或补点回合按钮。
                button, _, _ = _turn_state(screen)
                if not button:
                    _phase("transition")
                    lost_turn = True
                    break
                if _targeting_arrow(screen):
                    log.info("出牌后仍在瞄准，取消选牌并核对回合")
                    _deselect_card()
                    cancelled = True
                    park_mouse()
                    screen = grab_game(sct)
                    if not _turn_state(screen)[0]:
                        lost_turn = True
                        break
                    if _targeting_arrow(screen):
                        raise InputPaused("无法取消瞄准，停止操作")
                cards, energy, enemies = card_vision.analyze(screen)
                if energy is None:
                    # 能量短暂被特效遮挡时，不要直接结束回合。
                    _wait(.25)
                    screen = grab_game(sct)
                    if not _turn_state(screen)[0]:
                        lost_turn = True
                        break
                    cards, energy, enemies = card_vision.analyze(screen)
            # 归零时也要复查发牌动画，尤其是最后一点能量刚好用来抽牌时。
            # 只比较画面，确实移动时再承担一次 OCR 的开销。
            drew = prev_pick and prev_pick["name"].rstrip("+") in {
                "剑柄打击", "耸肩无视", "战斗专注", "祭品", "燃烧契约", "献祭"}
            if energy == 0 or (cards and (not prev_pick or drew)):
                origin = _frame_origin()
                fresh = grab_game(sct)
                delta = cv2.absdiff(_hand_sample(screen), _hand_sample(fresh))
                moved = np.mean(delta > 20) > (.04 if energy == 0 else .10)
                if origin != _frame_origin() or screen.shape != fresh.shape or moved:
                    if not _turn_state(fresh)[0] or _targeting_arrow(fresh):
                        lost_turn = True
                        break
                    log.info("识别期间手牌已重排，放弃旧坐标")
                    screen = fresh
                    cards, energy, enemies = card_vision.analyze(screen)
            ocr_fail = 0
        except (InputPaused, pyautogui.FailSafeException):
            raise
        except Exception as e:
            # ⚠ 单次 OCR 异常（掉帧/截图半帧/识别器瞬时卡死）不代表战斗
            #   不能继续：直接 break 会把本回合剩余的牌全丢下。先重试，
            #   连续 3 次才退回盲打收尾。
            errors += 1
            ocr_fail += 1
            log.warning(f"OCR 识别异常（连续 {ocr_fail} 次）: {e}")
            if ocr_fail >= 3:
                log.warning("OCR 连续异常，退回盲打收尾本回合")
                mode = "blind"
                blind = _combat_play_blind(sct)
                attempts += blind["attempts"]
                lost_turn = blind["lost_turn"]
                break
            _wait(1.0)
            continue

        hand_desc = "、".join(
            f"{c['name']}@{c['cx']}"
            for c in sorted(cards, key=lambda x: x["cx"]))
        log.info(f"  扫描: {len(cards)} 张（{hand_desc}）能量={energy}")

        # ---- 战场上下文（红色攻击意图 + 玩家血量） ----
        # ⚠ 不能只读一次：回合开始的"玩家回合"横幅帧意图图标还没渲染
        #   （实测红色像素仅 19），读一次会把 threat=0 锁死整回合。
        #   未确认威胁前每轮重读，取最大值；确认后锁定（避免图标闪烁
        #   导致决策反复横跳）。击倒敌人后按仍存活的目标重读。
        if prev_was_targeted and 0 < len(enemies) < len(prev_enemies):
            threat = None
            ctx_logged = False
        # 意图可以暂存，扣血牌的生命代价必须按这次截图重新核对。
        check_hp = any(c["name"].rstrip("+") in _HP_COST and _playable(c, energy)
                       for c in cards)
        if threat and check_hp:
            my_hp, my_hp_max = card_vision.last_player_hp(screen) or (None, None)
        if not threat and any(_playable(c, energy) for c in cards):
            n_atk, t, hp, hp_max = _read_battle_context(screen, enemies)
            if hp is not None or check_hp:
                my_hp, my_hp_max = hp, hp_max
            if t > (threat or 0):
                threat = t
                if n_atk:
                    log.info(f"  战场: {n_atk} 只敌人亮攻击意图，本回合预计挨 "
                             f"{threat} 点（我的HP={my_hp}/{my_hp_max}）→ 按需格挡")
                else:
                    log.info(f"  战场: 意图图标未渲染，按上回合实挨 "
                             f"{threat} 点估（我的HP={my_hp}/{my_hp_max}）")
            elif not ctx_logged:
                ctx_logged = True
                log.info(f"  战场: 未检测到攻击意图"
                         f"（我的HP={my_hp}/{my_hp_max}）→ 全力输出")

        # ---- 能量消耗统计：比较上一轮扫描的能量与当前能量 ----
        # prev_energy 记录的是"上一张牌出牌前的能量"（在出牌后更新）
        # 当前 energy 是新一轮扫描的能量，如果能量下降，差值即上一张牌消耗
        if prev_energy is not None and energy is not None:
            energy_delta = prev_energy - energy
            if energy_delta > 0:
                total_energy_used += energy_delta
                log.debug(f"  能量消耗: +{energy_delta} (prev={prev_energy} -> current={energy})")

        # ---- 当前敌人状态（供下一轮伤害比较） ----
        # ⚠ prev_enemies 必须【在伤害比较之后】才更新为当前帧！
        #   曾把更新放在比较之前，导致"上一轮 vs 本轮"变成自比较，
        #   damage_dealt 永远为 0（实测敌人 16→10 血却统计 0 伤害）。
        current_enemies_sorted = sorted(enemies, key=lambda e: e["cx"])

        # ---- 多目标伤害估算：每轮扫描后无条件执行 ----
        # 必须在校验块【之前】：出牌成功时手牌减少，校验块整个被跳过，
        # 旧实现把伤害估算塞在它的 else 里，导致 damage_dealt 恒为 0。
        if prev_was_targeted and prev_enemies:
            d = _estimate_damage(prev_enemies, current_enemies_sorted)
            total_damage += d
            if d > 0:
                log.debug(f"  本轮总伤害: {d}")
            else:
                log.debug(f"  伤害估算未命中: prev={prev_enemies} "
                          f"cur={[(e['cx'], e['hp']) for e in current_enemies_sorted]}")
        # 保存本轮快照（比较之后才更新，永远只落后一轮，不会自比较）
        prev_enemies = [(e["cx"], _hp_num(e["hp"]))
                        for e in current_enemies_sorted]

        # ---- 校验上一张牌是否真的打出去了（打出去的牌会离开手牌） ----
        # 能量下降也算成功：防止同名牌重排后落进 45px 匹配窗造成误判
        if prev_pick is not None:
            still_here = any(same_card(c, prev_pick) for c in cards)
            energy_dropped = (prev_energy is not None and energy is not None
                              and energy < prev_energy)
            if (cancelled or (still_here and len(cards) >= prev_count)) and not energy_dropped:
                target_fail += 1
                total_target_failures += 1
                if target_fail >= len(_target_plan(prev_pick)):
                    blacklist.append(prev_pick)
                    log.warning("  %s 连续 %d 次落空，换牌", prev_pick["name"], target_fail)
                else:
                    log.info("  %s 未打出，重试 %d", prev_pick["name"], target_fail)
                # 取消可能残留的选目标状态。
                if not cancelled:
                    _deselect_card()
            else:
                if energy_dropped or (len(cards) < prev_count and (cards or energy is not None)):
                    played_total += 1
                    if prev_pick["name"] in _CARD_BLOCK:
                        block_this_turn += _CARD_BLOCK[prev_pick["name"]]
                target_fail = 0
        if attempts >= 12:
            break

        # 先过滤再估算斩杀，否则拉黑的攻击仍可能让防御失去优先级。
        available = [c for c in cards if not any(same_card(c, failed) for failed in blacklist)]
        playable = [c for c in available if _playable(c, energy)
                    and _useful_energy_gain(c, available, energy, my_hp)]
        if playable:
            own_block, blocks = _combat_blocks(screen, enemies)
            if own_block is not None:
                block_this_turn = own_block
            vulnerable = _vulnerable_targets(screen, enemies)
            enemies = [dict(e, block=block, vulnerable=v)
                       for e, block, v in zip(enemies, blocks, vulnerable)]
        if not potion_checked:
            potion_checked = True
            if _try_combat_potion(sct, screen, playable, energy, enemies, my_hp,
                                  my_hp_max, block_this_turn):
                threat, ctx_logged = None, False
                continue
        order = _choose_order(playable, enemies, threat or 0, my_hp,
                              block_this_turn, my_hp_max, energy)
        pick = order[0] if order else None
        if pick is None:
            if cards:
                log.info("  没有可打的牌了，结束出牌")
            else:
                log.info("  手牌已空，结束出牌")
            break

        if prev_pick is not None and not same_card(pick, prev_pick):
            target_fail = 0

        # 攻击目标和击杀预判使用相同的格挡、血量。
        focus = _pick_focus_target(enemies)
        if focus is not None:
            atk_x, atk_y = _frame_to_client(focus[0], focus[1])
            needed = focus[2] if focus[2] != float("inf") else "格挡未知"
            last_focus = (atk_x, atk_y)
        elif enemies:
            last_focus = None
            e0 = sorted(enemies, key=lambda e: e["cx"])[0]
            atk_x, atk_y = _frame_to_client(e0["cx"], e0["cy"])
            needed = "?"
        elif last_focus is not None:
            # 血条短暂被动画遮住时沿用上一帧，最多一次。
            atk_x, atk_y = last_focus
            last_focus = None
            needed = "?"
        else:
            atk_x, atk_y = enemy_positions()[1]   # OCR 没找到敌人 → 中央兜底
            needed = "?"

        focused_enemy = next((e for e in enemies if focus is not None
                              and (e["cx"], e["cy"]) == focus[:2]), None)
        plan = _target_plan(pick, focused_enemy)
        # 同名牌的 OCR 类型可能变化，重试序号不能越界。
        offset = plan[min(target_fail, len(plan) - 1)]
        if offset is None:
            target, tname = player_target(), "自己"
        else:
            target = (atk_x + _scaled_dx(offset[0]), atk_y + _scaled_dy(offset[1]))
            tname = f"敌人@{target} 所需伤害={needed}"

        log.info(f"  [{played_total + 1}] {pick['name']}[{pick['type']}] "
                 f"→ {tname} 费用={pick['cost']} 能量={energy}")
        _phase("play")
        play_card(_frame_to_client(pick["cx"], pick["cy"]), target,
                  label=f"{pick['name']}[{pick['type']}]")
        _phase("settle")

        attempts += 1
        prev_count = len(cards)
        prev_energy = energy
        prev_was_targeted = offset is not None
        prev_pick = pick

    # 循环结束，返回统计
    return {
        "cards_played": played_total,
        "damage_dealt": total_damage,
        "target_failures": total_target_failures,
        "ocr_failures": errors,
        "attempts": attempts,
        "energy_used": total_energy_used,  # 实际消耗的能量
        "mode": mode,
        "lost_turn": lost_turn,
    }


def _combat_play_blind(sct=None) -> dict:
    """盲打出牌：动态坐标从右往左 + 左侧兜底（OCR 不可用时的保底方案）"""
    log.info("盲打模式：从右往左依次出牌")
    hand = hand_cards_pos()          # 当前窗口尺寸下的手牌坐标
    foes = enemy_positions()         # 当前窗口尺寸下的敌人兜底坐标
    self_target = player_target()

    # 5 张牌的目标计划（左→右索引），奇数槽轮询敌人位置、偶数槽点自己
    plan = []
    attack_idx = 0
    for slot in range(1, len(hand) + 1):
        if slot % 2 == 1:
            enemy_xy = foes[attack_idx % len(foes)]
            label = f"敌人[{['左', '中', '右'][attack_idx % len(foes)]}]"
            plan.append((enemy_xy, label))
            attack_idx += 1
        else:
            plan.append((self_target, "自己"))

    # 每次固定坐标操作前都核对当前回合。失去按钮就停止，避免点到奖励页。
    actions = [(hand[i], *plan[i]) for i in reversed(range(len(hand)))]
    actions.extend([(hand[0], self_target, "左侧兜底")] * 3)
    attempts = 0
    for rel, target, label in actions:
        park_mouse()
        if not _turn_state(grab_game(sct))[0]:
            break
        play_card(rel, target, label=label)
        _wait(.35)
        attempts += 1

    # 仅记尝试，无法确认的出牌不计入成功数。
    return {
        "cards_played": 0,
        "attempts": attempts,
        "lost_turn": attempts < len(actions),
        "damage_dealt": 0,      # 盲打无法统计伤害
        "target_failures": 0,   # 盲打没有重试机制
        "ocr_failures": 0,
        "energy_used": 0,       # 盲打不读能量
        "mode": "blind",
    }


def play_card(card_rel, target_rel, label: str = "") -> None:
    """
    出牌。支持两种手势（PLAY_BY_DRAG 切换）：

    A) 拖拽（默认，实测更稳）：按住牌 → 拖到目标 → 松开。
       不依赖"第一下单击必须被判定为选中"——单击在卡牌抬起动画
       期间可能被游戏吞掉（表现为：悬停信息弹出了、但牌永远选不中），
       按住拖拽没有这个问题。

    B) 两段点击：单击牌进入选目标，再单击目标生效。
       两段点击都是瞬移落点（见 click）：
         - 点牌：避免滑行扫过相邻手牌，把它们抬起/弹出牌名框，
           导致目标牌位移后点空；
         - 点敌人：落点后立刻按下，攻击意图悬浮框（悬停 ~0.3s 才弹）
           来不及出现，不会遮挡/干扰目标点击。
    """
    sx, sy = rel_to_abs(card_rel)
    tx, ty = rel_to_abs(target_rel)

    if PLAY_BY_DRAG:
        log.info(f"拖拽出牌 ({sx},{sy}) → ({tx},{ty})  ::  {label}")
        _require_input(sx, sy)
        _require_input(tx, ty)
        pyautogui.moveTo(sx, sy, duration=0)
        _wait(.12)
        _require_input(sx, sy)
        pyautogui.mouseDown(sx, sy, button="left")
        try:
            _wait(.15)
            _require_input(tx, ty)
            pyautogui.moveTo(tx, ty, duration=.25)
            _wait(.12)
            _require_input(tx, ty)
        finally:
            # 即使触发角落急停，也必须释放已按下的鼠标键。
            ctypes.windll.user32.mouse_event(4, 0, 0, 0, 0)
        # 游戏可能在下一帧才处理松手。先停在目标上，不能马上移回背景墙。
        _wait(.20)
    else:
        # 第 1 步：单击卡牌（卡牌进入高亮的目标选择模式）
        click(sx, sy, label=f"{label} :: 选牌")
        # 0.45s：等游戏把卡牌抬进目标选择模式。实测 0.2s 在游戏偶发
        # 掉帧时不够——目标点击会落空，攻击牌就"用不出去"
        _wait(0.45)
        # 第 2 步：单击目标
        click(tx, ty, label=f"{label} :: 用牌→目标")


def restore_game_if_minimized() -> bool:
    """
    游戏窗口被最小化时把它还原（_find_game_hwnd 会跳过最小化窗口，
    所以这里按标题找含最小化的）。返回是否执行了还原。
    """
    if not _WIN_OK:
        return False
    user32 = ctypes.windll.user32
    found = []

    @ctypes.WINFUNCTYPE(ctypes.c_bool, wintypes.HWND, wintypes.LPARAM)
    def _on(h, _):
        n = user32.GetWindowTextLengthW(h)
        if n <= 0:
            return True
        buf = ctypes.create_unicode_buffer(n + 1)
        user32.GetWindowTextW(h, buf, n + 1)
        if _is_game_title(buf.value):
            found.append(h)
        return True

    user32.EnumWindows(_on, 0)
    for h in found:
        if user32.IsIconic(h):
            user32.ShowWindow(h, 9)          # SW_RESTORE
            log.info("游戏窗口处于最小化状态，已还原")
            return True
    return False


# 暂停菜单关键词（StS 失焦自动暂停，菜单会盖住全部战斗 UI——
# 实测这个状态下【结束回合】模板只能匹配到 ~0.87，永远过不了阈值）
_PAUSE_KEYWORDS = ("回到游戏", "返回游戏", "继续游戏", "已暂停",
                   "退出到主菜单", "放弃本局")
_last_pause_check = 0.0
_last_focus_time = 0.0


def _click_end_turn(sct, xy) -> bool:
    """
    点【结束回合】，并【验证回合真的推进了】；没生效就换个高度重试。
    为什么要"点了再验证"：按钮的可点中心和它的文字位置并不重合（实测
    文字在 y=618，点 618/630 毫无反应，点上方的 600 才生效），而且外观
    /位置还会随状态微动 → 与其死记一个坐标，不如看"点了有没有效果"。
    判据：按钮消失（敌人回合开始 / 战斗结束都算生效）。
    """
    for dy in (0, -18, 18, -36):
        ex, ey = xy[0], xy[1] + _scaled_dy(dy)
        _phase("turn_wait")
        click(ex, ey, label=f"【结束回合】偏移{dy:+d}")
        _wait(0.85)
        park_mouse()
        screen = grab_game(sct)
        button, _, _ = _turn_state(screen)
        if not button:
            return True                    # 按钮没了 = 回合真的结束了
        if _targeting_arrow(screen):
            return False
        xy = button
        log.warning(f"  【结束回合】偏移{dy:+d} 没生效，换高度重试")
    return False


def _enemy_turn_text(text):
    # 攻击特效遮住按钮时，实测两种 OCR 都可能把“合”读成“台”。
    text = "".join(text.split())
    return "敌方回合" in text or "敌人回合" in text or text in ("敌方回台", "敌人回台")


def _turn_state(screen):
    """返回玩家按钮绝对坐标、是否明确为敌方回合、模板分数。"""
    h, w = screen.shape[:2]
    x0, y0 = round(.70 * w), round(.70 * h)
    found, x, y, score = find_template(
        screen[y0:, x0:], TEMPLATE_END_TURN, threshold=END_TURN_THRESHOLD)
    if found:
        return (x + x0, y + y0), False, score

    if card_vision is not None and card_vision.OCR_OK:
        try:
            labels = card_vision._ocr_crop(screen, x0, int(.74 * h), w, int(.96 * h))
            if any(_enemy_turn_text(it["text"]) for it in labels):
                return None, True, score
            for it in labels:
                text = "".join(it["text"].split())
                if "结束回合" in text:
                    # 可点击中心在文字上方约 18px（720p）。
                    left, top = _frame_origin()
                    button = (left + int(it["cx"]), top + int(it["cy"]) - _scaled_dy(18))
                    return button, False, score
        except Exception as exc:
            log.warning("回合按钮 OCR 失败: %s", exc)
    return None, False, score


def _maybe_unpause(screen_bgr) -> bool:
    """
    检测游戏是否处于失焦暂停菜单；是则把游戏窗口调到前台并
    点击【回到游戏】按钮恢复。
    注意不能按 ESC——ESC 是本程序自己的退出热键，会把自己杀掉。
    每 4 秒最多检查一次（整屏 OCR 有开销）。
    """
    global _last_pause_check
    now = time.time()
    if now - _last_pause_check < 4.0:
        return False
    _last_pause_check = now

    if card_vision is None or not card_vision.OCR_OK:
        return False
    try:
        items = _screen_text(screen_bgr)
        # 找【回到游戏】按钮的文字框（找不到按钮就点屏幕中心兜底）
        hit = None
        for it in items:
            t = it["text"]
            if any(k in t for k in ("回到游戏", "返回游戏", "继续游戏")):
                hit = it
                break
        if hit is not None:
            gx, gy = _frame_origin()
            click(gx + int(hit["cx"]), gy + int(hit["cy"]), label="回到游戏")
            _wait(1.5)
            return True
    except (InputPaused, pyautogui.FailSafeException):
        raise
    except Exception as e:
        log.warning(f"暂停检测异常: {e}")
    return False


# =============================================================
# 战斗奖励领取（战斗胜利后："太好了！"奖励面板 → 卡牌选择 → 回地图）
#   真实界面（实测截图）：奖励是【列表项】，如"14金币"、"将一张卡牌
#   加入你的牌组中"、药水/遗物项；逐项点击领取；右下角"跳过奖励"
#   红色箭头会放弃全部奖励。仅对已确认的单项使用专属跳过按钮。
# =============================================================
_loot_until = 0.0            # 战斗结束后允许处理奖励面板的时间窗终点
LOOT_WINDOW = 25.0           # 奖励处理总时间窗（秒，从出牌循环返回算起）
_card_pick_until = 0.0       # 点了"将一张卡牌…"后，选卡界面的预期时间窗
_loot_debug_done = False     # 本场战斗是否已存过诊断截图（每场只存一次）
_loot_empty_rows = 0         # 奖励行连续读空的帧数（防单帧抖动误点跳过）
_map_tried = set()           # 同一地图只跟踪一个已点节点
_map_retry_after = None      # 仅在节点仍然可见时补点一次
_pending_upgrade = None      # 本次选择的牌名及确认期限
_chest_last_click = None     # 已尝试开箱，短时间内只等动画
_camp_attempt = None         # 营火休息的落点、最早重试时间和已点击次数
_card_pick_failures = 0      # 选卡界面横幅未识别的连续失败次数（达到阈值自动截图）
_card_skip_stage = None      # 只在当前奖励页有效。picker 为已退回列表，panel 为已点跳过卡牌
_last_event_click = (None, 0)  # (选项文本, 点击时间戳)，防止事件界面反复点击同一选项
_event_click_count = 0       # 同一选项连续点击次数，超过阈值后放弃


def _potion_reward(text):
    # 名称不带“药水”的品种按全名认，避免把“小血瓶”等遗物误归为药水。
    name = "".join(text.split())
    return name.endswith("药水") or name in {
        "精炼混沌", "熔炉的祝福", "钢之精华", "水果汁", "烟雾弹", "瓶中精灵", "幽灵罐",
    }


# 选卡界面里三张候选牌的类型横幅文字（点它就等于点那张卡）
_PICK_BANNERS = ("攻击", "技能", "能力")
_reward_attempts = {}
_REWARD_PRIORITY = {
    "火焰屏障": 5, "耸肩无视": 5, "剑柄打击": 5, "顺劈斩": 4, "顺劈": 4,
    "铁斩波": 4, "上勾拳": 4, "愤怒": 3, "幽灵铠甲": 3,
    "双重打击": 3, "完美打击": 2, "燃烧": 3, "飞剑回旋镖": 2,
    "连续拳": 1, "全身撞击": 1,
    # 需要额外选牌的牌暂时优先级较低。
    "燃烧契约": -1, "双持": -1, "武装": -1, "头槌": -1, "战吼": -1,
}


def _reward_frames(frame):
    """在铁甲战士的选牌页找成排的红色牌框，不预设某个点击坐标。"""
    h, w = frame.shape[:2]
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    red = cv2.inRange(hsv, (0, 75, 80), (12, 255, 255)) | cv2.inRange(
        hsv, (168, 70, 80), (179, 255, 255))
    boxes = sorted((x+bw//2, y+bh) for x, y, bw, bh, area in
                   cv2.connectedComponentsWithStats(red)[2][1:].tolist()
                   if .095*w < bw < .14*w and .20*h < bh < .32*h
                   and .62*h < y+bh < .79*h and .08 < area/(bw*bh) < .50)
    if not 2 <= len(boxes) <= 4:
        return []
    if (abs((boxes[0][0]+boxes[-1][0])/2 - .5*w) > .04*w
            or max(y for _, y in boxes) - min(y for _, y in boxes) > .025*h
            or any(not .14*w < b[0]-a[0] < .21*w for a, b in zip(boxes, boxes[1:]))):
        return []
    return boxes


def _pick_reward_card(items, banners, w, h, allow_titles=False, frame=None):
    """优先按同列标题评分。标准奖励页漏读小字时，可用同一行的已知牌名定位。"""
    def priority(title):
        name = card_vision._card_name(title["text"])
        score = _REWARD_PRIORITY.get(name.rstrip("+"), 0) + int(name.endswith("+"))
        return score, -title["cx"]

    def known(it):
        name = card_vision._card_name(it["text"]).rstrip("+")
        return card_vision.NAME_TO_TYPE.get(name) in _PICK_BANNERS

    titles = [it for it in items if .18*w < it["cx"] < .82*w and known(it)]
    if allow_titles:
        boxes = _reward_frames(frame) if frame is not None else []
        if boxes:
            # 牌框底沿与牌名的距离固定，兼容截屏是否包含标题栏。
            def by_column(labels):
                found = {}
                for cx, bottom in boxes:
                    title = next((it for it in labels if abs(it["cx"]-cx) < .045*w
                                  and .235*h < bottom-it["cy"] < .30*h and known(it)), None)
                    if title:
                        found[cx] = dict(title, cx=cx, cy=bottom-round(.145*h))
                return found

            matches = by_column(titles)
            if len(matches) < 2:
                # 全屏 OCR 常漏掉正中间的短牌名，单独放大候选区复查一次。
                try:
                    extra = card_vision._ocr_crop(frame, int(.15*w), int(.32*h),
                                                  int(.83*w), int(.68*h), scale=2.5)
                except Exception as exc:
                    log.warning("奖励牌局部识别失败 %s", exc)
                    extra = []
                matches = {**by_column(extra), **matches}
            if matches:
                return max(matches.values(), key=priority)
            # 没读到牌名时，也只使用牌框内的类型小字。
            banners = [it for it in banners if any(abs(it["cx"]-cx) < .04*w
                       and .095*h < bottom-it["cy"] < .16*h for cx, bottom in boxes)]
            return min(banners, key=lambda it: it["cx"], default=None)
        row = [it for it in titles if .41*h < it["cy"] < .53*h]
        # 只有一个熟悉的牌名时，用三列等距标题确认版面，只选有明确优先级的牌。
        if len(row) == 1 and priority(row[0])[0] > 0:
            centers = [it["cx"] / w for it in items
                       if abs(it["cy"] - row[0]["cy"]) < .018*h
                       and re.fullmatch(r"[\u4e00-\u9fff]{2,5}[+＋]?", it["text"].strip())]
            if len(centers) == 3 and all(abs(x-ref) < .025 for x, ref in
                                         zip(sorted(centers), (.325, .50, .68))):
                return dict(row[0], cy=row[0]["cy"] + .12*h)
        if (len(row) >= 2 and max(t["cy"] for t in row) - min(t["cy"] for t in row) < .04*h
                and max(t["cx"] for t in row) - min(t["cx"] for t in row) > .12*w):
            best = max(row, key=priority)
            return dict(best, cy=best["cy"] + .12*h)

    def banner_score(banner):
        scores = [priority(it)[0] for it in titles if abs(it["cx"] - banner["cx"]) < .065*w
                  and .08*h < banner["cy"] - it["cy"] < .38*h]
        return max(scores, default=0), -banner["cx"]

    return max(banners, key=banner_score, default=None)


def _is_proceed_button(item, w, h):
    return ("".join(item["text"].split()) == "前进"
            and item["cx"] > .70*w and item["cy"] > .55*h)


def _claim_rewards(sct: "mss.mss", screen_bgr: np.ndarray) -> bool:
    """
    战斗结束后的奖励领取。每帧只做一个动作；返回 True 表示本帧已处理。

    ⚠ 实测教训（2026-12-04 真机截图 debug_current.png）：
      奖励面板的所有文字 OCR score 全是 0.000（"好东西！"、"16金币"、
      "精炼混沌"、"将一张卡牌加入你的牌组中"、"跳过奖励"全都是 0）。
      旧版每处都用 score>=0.6 过滤 → 奖励项被 100% 滤掉、静默失败，
      表现就是"战后拾取永远不工作"。现在【不以 score 过滤奖励面板】，
      改用"面板横幅/跳过箭头识别 + 行位置约束"来防误触。

    处理顺序：
      0) 战斗胜利过渡画面等待
      0.5) 面板识别（窗口外也能认）：认出面板就自动重开拾取窗
           ——解决"启动/窗口过期时正卡在奖励界面"导致的永久卡死
      1) 选卡界面：按牌框和牌名定位，必要时复查局部或使用类型横幅
      2) 奖励行：先领金币、遗物和卡牌，核对药水栏再处理药水
      3) 满栏且只剩药水时点"跳过药水"。领完后由"前进"推进
    """
    global _card_pick_until, _loot_until, _loot_empty_rows, _card_pick_failures, _loot_debug_done
    global _card_skip_stage
    if card_vision is None or not card_vision.OCR_OK:
        return False
    h, w = screen_bgr.shape[:2]
    gx, gy = _frame_origin()   # ⚠ 不是 GAME_REGION：含标题栏偏移
    try:
        items = _screen_text(screen_bgr)
    except Exception as e:
        log.warning(f"奖励面板 OCR 异常: {e}")
        return False
    pairs = [(it, it["text"].strip()) for it in items]
    texts = [t for _, t in pairs]

    # --- 0) "战斗胜利！"过渡画面：奖励面板还没渲染出来，先等一帧 ---
    if any("胜利" in t for t in texts):
        log.info("战斗胜利过渡画面，等待奖励面板…")
        _wait(1.5)
        return True

    selection = any("".join(t.split()).rstrip("。！!") in ("选择一张牌", "选一张牌")
                    and .3*w < it["cx"] < .7*w and .1*h < it["cy"] < .38*h
                    for it, t in pairs)
    skip = next((it for it, t in pairs if "".join(t.split()) == "跳过"
                 and .32*w < it["cx"] < .95*w and .73*h < it["cy"] < .96*h), None)
    banners = [it for it, t in pairs if t in _PICK_BANNERS
               and 0.2*w < it["cx"] < 0.8*w and 0.27*h < it["cy"] < 0.75*h]
    if selection or (time.time() < _card_pick_until and skip and banners):
        if _card_skip_stage:
            raise InputPaused("已跳过本次选卡，界面未退出，停止重复操作")
        _card_pick_failures += 1
        if _card_pick_failures >= 3 and not _loot_debug_done:
            path = time.strftime("debug_card_failure_%Y%m%d_%H%M%S.png")
            _loot_debug_done = cv2.imwrite(path, screen_bgr)
            log.warning("选卡未完成，诊断图 %s", path)
        if _card_pick_failures > 5:
            raise InputPaused("选卡无进展，已停止")
        card = _pick_reward_card(items, banners, w, h, selection and skip is not None,
                                 frame=screen_bgr)
        if card:
            log.info("奖励选牌 %s，落点 (%d, %d)", card["text"], card["cx"], card["cy"])
            click(gx + int(card["cx"]), gy + int(card["cy"]), "选卡")
        elif _card_pick_failures == 5:
            if not skip:
                raise InputPaused("选卡无进展，已停止")
            click(gx + int(skip["cx"]), gy + int(skip["cy"]), "跳过选卡")
            _card_skip_stage = "picker"
            _card_pick_until = 0
        else:
            log.info("看到选卡标题，等待确认奖励牌位置")
        _wait(1.2)
        return True
    _card_pick_failures = 0

    # 宝箱领完金币后，“跳过奖励”会变成“跳过遗物”。
    chest_panel = any(
        ("里面有什么" in t and .3*w < it["cx"] < .7*w and .16*h < it["cy"] < .36*h)
        or (t in ("跳过遗物", "跳过金币") and it["cx"] > .7*w and it["cy"] > .55*h)
        for it, t in pairs)
    # --- 0.4) 通用结算/事件结果页：右下角【前进】箭头文字 ---
    # 事件结果页（如"被打劫了……"）没有"好东西"横幅，on_panel=False，
    # 模板匹配也可能失手（score 全 0 的文字 OCR 反而更稳）。
    # 按"文字 + 右下位置"直接推进，不受拾取时间窗限制。
    for it in items:
        if _is_proceed_button(it, w, h):
            _card_skip_stage = None
            _reward_attempts.clear()
            log.info("结算/事件结果页：点右下【前进】推进")
            click(gx + int(it["cx"]), gy + int(it["cy"]), label="前进·文字")
            _wait(1.2)
            return True

    # --- 0.5) 面板识别：用【面板专属文字】判定，不依赖时间窗 ---
    panel_marks = ("好东西", "太好了", "好好搜刮", "跳过奖励", "将一张卡牌加入", "跳过卡牌")
    potion_exit = next((it for it, t in pairs if "".join(t.split()) == "跳过药水"
                        and it["cx"] > .70*w and .55*h < it["cy"] < .9*h), None)
    on_panel = chest_panel or potion_exit is not None or any(
        any(k in t for k in panel_marks) for t in texts)
    if on_panel and time.time() >= _loot_until:
        _loot_until = time.time() + LOOT_WINDOW
        log.info("检测到奖励面板（拾取窗未开/已过期）→ 自动重开拾取窗")
    if time.time() >= _loot_until:
        return False                      # 不在窗内也不在面板上：不处理

    def _click_item(it, label):
        click(int(it["cx"]) + gx, int(it["cy"]) + gy, label=label)
        _wait(1.2)

    if not on_panel:
        return False                      # 窗内但不是面板（地图/事件）

    # --- 2) 奖励行：面板中央的行区域，按 y 从上到下逐行领取 ---
    # 实测（1280x720）：横幅 y≈208、奖励行 y≈318/385/451、
    # 跳过箭头 x≈1116 y≈544、小提示 y≈704、顶栏 y≈60 → 全部排除在外
    rows = [it for it, t in pairs
            if (h * 0.32 <= it["cy"] <= h * 0.72
                and w * 0.28 <= it["cx"] <= w * 0.78
                and "跳过" not in t and "好东西" not in t and "里面有什么" not in t
                and "太好了" not in t and "好好搜刮" not in t)]
    slots = _potion_slots(screen_bgr)
    full = bool(slots) and all(s.filled for s in slots)
    rows.sort(key=lambda it: (bool(slots) and _potion_reward(it["text"]), it["cy"]))
    if _card_skip_stage:
        # 选卡页的“跳过”仅返回奖励列表。优先领取其他行，绝不再次打开卡牌。
        rows = [row for row in rows if "卡牌" not in "".join(row["text"].split())]
        if not rows:
            leave = next((it for it, t in pairs if "".join(t.split()) == "跳过卡牌"
                          and it["cx"] > .70*w and it["cy"] > .55*h), None)
            if not leave or _card_skip_stage == "panel":
                raise InputPaused("已跳过选卡，未能确认离开奖励页，已停止重复操作")
            _click_item(leave, "跳过剩余卡牌")
            _card_skip_stage = "panel"
            return True
    if full:
        remaining = [it for it in rows if not _potion_reward(it["text"])]
        # 专属箭头能确认最后一行的类型，即使药名没有“药水”后缀。
        if potion_exit and len(rows) <= 1 and not any(
                "卡牌" in it["text"] or "金币" in it["text"] for it in rows):
            if "跳过药水" in _reward_attempts:
                raise InputPaused("跳过药水后页面没有变化，停止重复点击")
            log.info("药水栏 %d/%d 已满，仅跳过地上的药水", len(slots), len(slots))
            _reward_attempts["跳过药水"] = 1
            _click_item(potion_exit, "跳过药水")
            return True
        if rows and not remaining:
            _loot_empty_rows += 1
            if _loot_empty_rows >= 3:
                raise InputPaused("药水栏已满，未确认只剩药水，保留奖励页")
            return True
        rows = remaining
    if rows:
        _loot_empty_rows = 0
        # 道具栏已满等情况会让首行一直留在原位，先领其余项目。
        keys = ["".join(row["text"].split()) for row in rows]
        for key in list(_reward_attempts):
            if key not in keys:
                del _reward_attempts[key]
        for it, key in zip(rows, keys):
            if _reward_attempts.get(key, 0) < 2:
                _reward_attempts[key] = _reward_attempts.get(key, 0) + 1
                break
        else:
            raise InputPaused("剩余奖励连续领取无效，已保留奖励页供手动处理")
        t = it["text"].strip()
        if "卡牌" in t:
            _card_pick_until = time.time() + 10.0
            _card_pick_failures = 0  # 重置选卡失败计数（新的一轮选卡开始）
            log.info(f"奖励面板：{t!r} → 打开选卡界面 (y={it['cy']})")
            _click_item(it, "奖励项·卡牌")
        else:
            log.info(f"奖励面板：领取 {t!r} (y={it['cy']}, score={it.get('score', 0):.2f})")
            _click_item(it, "奖励项")
        return True

    # 未读到奖励行不能证明领完。特别是“跳过奖励”会同时放弃漏读的卡牌和遗物。
    _loot_empty_rows += 1
    if _loot_empty_rows >= 3:
        raise InputPaused("奖励未读清，已保留奖励，未点击跳过")
    return True                            # 空行但先不点，下一帧再看


# =============================================================
# 事件 / 商店真实决策（替换报告三的"盲点最左选项"假实现）
# =============================================================

# 事件选项关键词打分表：决策原则——正面优先；全是负面且无离开项时不动。
# 分值相对量级：遗物/升级（永久收益）> 金币/药水/治疗 > 卡牌类微调。
_EVENT_POSITIVE = {
    "遗物": 3, "升级": 3, "获得": 2, "金币": 2, "药水": 2,
    "治疗": 2, "恢复": 2, "移除": 2, "变换": 1, "休息": 1,
    "最大生命": 1, "卡牌": 1,
}
_EVENT_NEGATIVE = {
    "诅咒": -5, "腐蚀": -5, "失去最大生命": -4, "摧毁": -4,
    "失去": -3, "痛苦": -3, "损坏": -3, "受伤": -2, "黑暗": -2,
}


def _decide_event(screen_bgr: np.ndarray) -> bool:
    """
    事件界面真实决策：OCR 找出带方括号的选项行（事件的选项都是
    [xxx] 格式），按关键词打分选最高分的一项点击。返回 True 表示
    本帧已处理；识别不到选项则返回 False，由外层走【前进】/盲点兜底。
    """
    global _last_event_click, _event_click_count
    if card_vision is None or not card_vision.OCR_OK:
        return False
    try:
        items = _screen_text(screen_bgr)
    except Exception as e:
        log.warning(f"事件界面 OCR 异常: {e}")
        return False
    h = screen_bgr.shape[0]
    gx, gy = _frame_origin()   # ⚠ 截图含标题栏，原点见 _frame_origin
    candidates = []
    for it in items:
        t = it["text"].strip()
        if ("[" not in t and "]" not in t and "【" not in t):
            continue                      # 只认方括号格式，避免把描述文本当选项
        if not (h * 0.40 <= it["cy"] <= h * 0.98):
            continue
        s = 0
        for k, v in _EVENT_POSITIVE.items():
            if k in t:
                s += v
        for k, v in _EVENT_NEGATIVE.items():
            if k in t:
                s += v
        if "离开" in t or "skip" in t.lower() or "leave" in t.lower():
            s = max(s, 0)                 # 离开是安全基线，永远不会是负分
        candidates.append((s, t, it))
    if not candidates:
        return False
    candidates.sort(key=lambda c: -c[0])
    s, t, it = candidates[0]
    if s < 0:
        log.info(f"事件决策：候选全部为负面（最高分 {s}: {t!r}），不动，走兜底")
        return False
    # 全部 0 分（没有任何正面/负面线索）→ 保守选"离开"，不错选有风险的
    if s == 0 and len(candidates) > 1:
        leave = next((c for c in candidates if "离开" in c[1]), None)
        if leave is not None:
            s, t, it = leave
            log.info(f"事件决策：选项无打分线索，保守选 {t!r}")
    # 防重复点击：规范化文本（去除方括号字符）后比较
    import re
    normalized = re.sub(r'[\[\]【】]', '', t).strip()
    last_text, last_time = _last_event_click
    # 冷却检查：放弃后10秒内不再尝试事件决策
    if _event_click_count >= 3 and time.time() - last_time < 10:
        return False
    if _event_click_count >= 3 and time.time() - last_time >= 10:
        _event_click_count = 0  # 冷却过后重置
        log.info("事件决策：冷却时间已过，重置点击计数")
    if normalized == last_text:
        _event_click_count += 1
        if _event_click_count >= 3:
            log.warning(f"事件决策：已连续点击 {normalized!r} {_event_click_count} 次无效果，放弃事件决策走兜底（10秒冷却）")
            _last_event_click = (normalized, time.time())
            return False
    else:
        _event_click_count = 0
    _last_event_click = (normalized, time.time())
    log.info(f"事件决策：选 {t!r}（得分 {s}，共 {len(candidates)} 个候选，第 {_event_click_count+1} 次点击）")
    click(int(it["cx"]) + gx, int(it["cy"]) + gy,
          label=f"事件·{t[:12]}")
    _wait(BETWEEN_ACTION_DELAY)
    return True


def _decide_shop(screen_bgr: np.ndarray) -> bool:
    """房间入口直接跳过商人。已打开商品页时，只点左下角的离开。"""
    if card_vision is None or not card_vision.OCR_OK:
        return False
    try:
        items = _screen_text(screen_bgr)
    except Exception as e:
        log.warning(f"商店界面 OCR 异常: {e}")
        return False
    h, w = screen_bgr.shape[:2]
    words = [(it["cx"], it["cy"], "".join(it["text"].split()).lower()) for it in items]
    right = sorted((x, y, t) for x, y, t in words if .78*w < x < .96*w and .63*h < y < .86*h)
    exits = [(x, y, "跳过商人") for x, y, t in right
             if t in ("跳过商人", "跳过商店", "skipmerchant", "skipshop")]
    # OCR 可能把同一箭头分为两段。孤立的“跳过”也会出现在选卡等页面。
    for (x, y, t), (x2, y2, t2) in zip(right, right[1:]):
        if (t == "跳过" and t2 in ("商人", "商店")
                and 0 < x2 - x < .06*w and abs(y2 - y) < .02*h):
            exits.append(((x+x2)/2, (y+y2)/2, "跳过商人"))
    if not exits:
        exits = [(x, y, "商店·离开") for x, y, t in words
                 if t in ("离开", "leave") and 0 < x < .17*w and .72*h < y < .96*h]
    if len(exits) != 1:
        return False
    x, y, label = exits[0]
    gx, gy = _frame_origin()
    click(gx + round(x), gy + round(y), label=label, hover=True)
    _wait(1.2)
    return True


def _map_frames(sct, screen_bgr):
    """先离开纸面，等悬停效果消退，再用同一窗口的连续画面判断闪烁。"""
    left, top, width, height = GAME_REGION
    ax, ay = left + round(.12 * width), top + round(.35 * height)
    origin = _frame_origin()
    _require_input(ax, ay)
    pyautogui.moveTo(ax, ay, duration=0)
    _wait(.18)
    frames = []
    for i in range(8):
        if i:
            _wait(.11)
        _require_input(ax, ay)
        frame = grab_game(sct)
        if frame.shape != screen_bgr.shape or _frame_origin() != origin:
            return []
        frames.append(frame)
    # OCR 确认的是采样前的地图。若图例已消失或变成别的界面，等待重新识别。
    h, w = screen_bgr.shape[:2]
    legend = np.s_[round(.31*h):round(.70*h), round(.81*w):round(.94*w)]
    if cv2.absdiff(screen_bgr[legend], frames[-1][legend]).mean() > 8:
        return []
    return frames


def _advance_map(sct, screen_bgr):
    global _map_retry_after, _card_skip_stage
    _card_skip_stage = None
    _reward_attempts.clear()
    retry = bool(_map_tried)
    if retry and (_map_retry_after is None or time.monotonic() < _map_retry_after):
        return False
    frames = _map_frames(sct, screen_bgr)
    if not frames:
        return False
    targets = map_targets(frames[-1], earlier=frames[:-1])
    if not targets:
        log.info("地图未确认闪烁节点或首领入口，等待画面稳定")
        return False
    if retry:
        a, b = next(iter(_map_tried))
        targets = [(x, y) for x, y in targets if abs(x-a) < 20 and abs(y-b) < 20]
        if len(targets) != 1:
            return False
    x, y = targets[0]
    gx, gy = _frame_origin()
    click(gx + x, gy + y, "地图原节点重试" if retry else "地图可选节点", hover=True)
    if not retry:
        _map_tried.add((x, y))
    _map_retry_after = None if retry else time.monotonic() + 3
    _wait(1.2)
    return True


_UPGRADE_ORDER = ("痛击", "耸肩无视", "火焰屏障", "顺劈斩", "双重打击", "防御", "打击")


def _handle_upgrade(items, frame):
    """事件升级需先选牌，再核对左右两张预览。不能替玩家确认已有的选择。"""
    global _pending_upgrade
    h, w = frame.shape[:2]
    prompts = {"".join(it["text"].split()).rstrip("。！!") for it in items
               if .34*w < it["cx"] < .66*w and it["cy"] > .90*h}
    # 牌组网格底部经常遮住“选择一”几个字。
    grid = any(t.endswith("张牌升级") for t in prompts)
    preview = "确认你的选择" in prompts
    if not grid and not preview:
        _pending_upgrade = None
        return False

    gx, gy = _frame_origin()
    if preview:
        cancel = any(it["text"].strip() == "取消" and it["cx"] < .2*w
                     and .78*h < it["cy"] < .95*h for it in items)
        confirm = next((it for it in items if it["text"].strip() == "确认"
                        and it["cx"] > .8*w and .78*h < it["cy"] < .95*h), None)
        name, expires = _pending_upgrade or (None, 0)
        _pending_upgrade = None
        left = {card_vision._card_name(it["text"]) for it in items
                if .30*w < it["cx"] < .43*w and .32*h < it["cy"] < .46*h}
        right = {card_vision._card_name(it["text"]) for it in items
                 if .57*w < it["cx"] < .70*w and .32*h < it["cy"] < .46*h}
        if (not name or time.monotonic() >= expires or not cancel or not confirm
                or name not in left or name + "+" not in right):
            raise InputPaused("无法核对本次升级，请手动检查预览并确认或取消")
        click(gx + int(confirm["cx"]), gy + int(confirm["cy"]), f"确认升级·{name}")
    elif _pending_upgrade:
        if time.monotonic() >= _pending_upgrade[1]:
            raise InputPaused("升级选牌后未出现预览，已停止重复操作")
    else:
        # 只点完整显示的已知牌，避开最后一行露出的牌头和已经升级的牌。
        choices = [(card_vision._card_name(it["text"]), it) for it in items
                   if .16*w < it["cx"] < .84*w and .18*h < it["cy"] < .69*h]
        choices = [(name, it) for name, it in choices if name in _UPGRADE_ORDER]
        if not choices:
            raise InputPaused("未读到可升级的常用牌，请手动选择")
        name, card = min(choices, key=lambda pair: _UPGRADE_ORDER.index(pair[0]))
        click(gx + int(card["cx"]), gy + int(card["cy"] + .10*h), f"选择升级·{name}")
        _pending_upgrade = (name, time.monotonic() + 10)
    _wait(1.2)
    return True


def _gold_chests(hsv, kernel, w, h):
    """首领宝箱有金边、深灰箱身、横贯箱盖的金线和偏左的菱形锁扣。"""
    rim = cv2.inRange(hsv, (15, 70, 160), (38, 255, 255))
    rim = cv2.morphologyEx(rim, cv2.MORPH_CLOSE, kernel)
    grey = cv2.inRange(hsv, (0, 0, 45), (179, 65, 164))
    for x, y, bw, bh, area in cv2.connectedComponentsWithStats(rim)[2][1:].tolist():
        if not (.12*w < bw < .17*w and .15*h < bh < .23*h
                and 1.12 < bw/bh < 1.56 and .10 < area/(bw*bh) < .34):
            continue
        if cv2.countNonZero(grey[y:y+bh, x:x+bw]) < .45*bw*bh:
            continue
        face = rim[y:y+bh, x:x+bw]
        seam = face[round(.40*bh):round(.62*bh)]
        lock = face[round(.44*bh):round(.63*bh), round(.24*bw):round(.46*bw)]
        if np.count_nonzero(seam, axis=1).max() > .70*bw and np.mean(lock > 0) > .48:
            yield x + bw//2, y + bh//2


def _open_chest(frame):
    """仅在“跳过宝箱”页定位发光箱体。没有唯一轮廓时不点右下箭头。"""
    global _chest_last_click, _loot_empty_rows, _card_pick_until
    global _card_skip_stage
    if _chest_last_click is not None and time.monotonic() - _chest_last_click < 6:
        return False
    h, w = frame.shape[:2]
    box = frame[int(.48*h):int(.82*h), int(.51*w):int(.77*w)]
    if not box.size:
        return False
    hsv = cv2.cvtColor(box, cv2.COLOR_BGR2HSV)
    # 高箱的银白边框没有稳定色相，直接按蓝色分割会把箱盖和箱身拆开。
    # 先连接亮边上的小缺口，再单独确认轮廓所在区域有蓝色箱体或饰边。
    rim = cv2.inRange(hsv, (0, 0, 168), (179, 75, 255))
    size = 2 * max(1, round(.003*h)) + 1
    kernel = np.ones((size, size), np.uint8)
    rim = cv2.morphologyEx(rim, cv2.MORPH_CLOSE, kernel)
    blue = cv2.inRange(hsv, (70, 15, 105), (129, 145, 255))
    candidates = list(_gold_chests(hsv, kernel, w, h))
    for x, y, bw, bh, area in cv2.connectedComponentsWithStats(rim)[2][1:].tolist():
        if (.07*w < bw < .17*w and .08*h < bh < .25*h
                and .08 < area / (bw*bh) < .55 and .78 < bw/bh < 2.0
                and cv2.countNonZero(blue[y:y+bh, x:x+bw]) > .05*bw*bh):
            candidates.append((x + bw//2, y + bh//2))
    if len(candidates) != 1:
        return False
    cx, cy = candidates[0]
    gx, gy = _frame_origin()
    click(gx + int(.51*w) + cx, gy + int(.48*h) + cy, "打开宝箱", hover=True)
    _chest_last_click = time.monotonic()
    _card_skip_stage = None
    _reward_attempts.clear()
    _loot_empty_rows = 0
    _card_pick_until = 0
    _wait(1.5)
    return True


def _rest_at_camp(items, frame):
    """同时确认营火双选项和绿色休息图标后才点击。"""
    global _camp_attempt
    h, w = frame.shape[:2]
    if any(_is_proceed_button(it, w, h) for it in items):
        _camp_attempt = None
        return False
    labels = {"".join(it["text"].split()): it for it in items
              if .2*w < it["cx"] < .8*w and .32*h < it["cy"] < .64*h}
    if not {"休息", "锻造"}.issubset(labels):
        return False
    rest, smith = labels["休息"], labels["锻造"]
    if abs(rest["cy"] - smith["cy"]) > .05*h or smith["cx"] - rest["cx"] < .08*w:
        return False
    x, y = int(rest["cx"]), int(rest["cy"] - .095*h)
    dx, dy = int(.04*w), int(.04*h)
    patch = frame[y-dy:y+dy, x-dx:x+dx]
    if not patch.size:
        return False
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    if np.mean(cv2.inRange(hsv, (35, 55, 65), (90, 255, 255)) > 0) < .25:
        return False
    attempts = 0
    if _camp_attempt is not None:
        last_x, last_y, retry_at, attempts = _camp_attempt
        if time.monotonic() < retry_at:
            return True
        if attempts >= 2 or abs(last_x-x) > .025*w or abs(last_y-y) > .035*h:
            raise InputPaused("营火休息未生效或选项已移动，停止重复点击")
    gx, gy = _frame_origin()
    click(gx + x, gy + y, "营火休息", hover=True)
    _camp_attempt = (x, y, time.monotonic()+3, attempts+1)
    _wait(1.5)
    return True


def _is_map_screen(items):
    texts = [it["text"] for it in items]
    marks = ("不明", "商人", "财宝", "休息", "精英", "敌人")
    return any("图例" in t for t in texts) or sum(
        any(mark in t for t in texts) for mark in marks) >= 3


def _relic_picker(items, w, h):
    return next((it for it in items
                 if "".join(it["text"].split()) in ("选择一样遗物", "选择一件遗物", "选择一个遗物")
                 and .32*w < it["cx"] < .68*w and .16*h < it["cy"] < .38*h), None)


def _boss_relic_slots(frame, title):
    """以标题为锚点，在青绿色面板上找三件独立的遗物。返回原图上、左下、右下三点。"""
    if not title:
        return ()
    h, w = frame.shape[:2]
    cx, cy = round(title["cx"]*1280/w), round(title["cy"]*720/h)
    x0, y0 = cx-140, cy+48
    panel = cv2.resize(frame, (1280, 720))[y0:cy+214, x0:cx+144]
    green = cv2.inRange(cv2.cvtColor(panel, cv2.COLOR_BGR2HSV), (65, 60, 22), (99, 255, 139))
    if cv2.countNonZero(green) < .60*green.size:
        return ()
    mask = cv2.morphologyEx(cv2.bitwise_not(green), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    stats = cv2.connectedComponentsWithStats(mask)[2]
    icons = [(x0+x+iw/2, y0+y+ih/2) for x, y, iw, ih, area in stats[1:]
             if 16 <= iw <= 58 and 16 <= ih <= 58 and area >= 140
             and x > 0 and y > 0 and x+iw < mask.shape[1] and y+ih < mask.shape[0]]
    slots = []
    for dx, dy in ((4, 77), (-77, 165), (84, 165)):
        matches = [(round(x*w/1280), round(y*h/720)) for x, y in icons
                   if abs(x-cx-dx) <= 24 and abs(y-cy-dy) <= 24]
        if len(matches) != 1:
            return ()
        slots.append(matches[0])
    return tuple(slots)


def _pick_boss_relic(sct, frame, slots):
    """复核三件遗物的位置后等概率抽取一件，不依赖悬停名称。"""
    origin = _frame_origin()
    park_mouse()
    _wait(.3)
    latest = grab_game(sct)
    if latest.shape != frame.shape or _frame_origin() != origin:
        raise InputPaused("选择遗物前截图区域改变")
    h, w = latest.shape[:2]
    fresh = _boss_relic_slots(latest, _relic_picker(_screen_text(latest), w, h))
    if not fresh or any(abs(x-u) > .01*w or abs(y-v) > .015*h
                        for (x, y), (u, v) in zip(slots, fresh)):
        log.info("首领遗物面板已变化，取消本次点击")
        return False
    index = random.randrange(len(fresh))
    label = ("上方", "左下", "右下")[index]
    x, y = fresh[index]
    click(origin[0]+x, origin[1]+y, label="首领遗物·随机选择"+label, hover=True)
    return True


def _wait_for_relic_choice(sct):
    """等开箱动画结束再选一次。只凭标题消失不能判断已离开选择页。"""
    log.info("检测到首领遗物，等待三件遗物显示完整后自动选择。按 ESC 停止。")
    deadline = time.monotonic() + 90
    clicked = False
    while time.monotonic() < deadline:
        _wait(1.)
        if not _game_is_foreground() or find_game_window() != tuple(GAME_REGION):
            raise InputPaused("选择遗物时窗口失焦或移动")
        frame = grab_game(sct)
        items = _screen_text(frame)
        h, w = frame.shape[:2]
        title = _relic_picker(items, w, h)
        if title:
            if not clicked:
                slots = _boss_relic_slots(frame, title)
                if slots:
                    clicked = _pick_boss_relic(sct, frame, slots)
                    if clicked:
                        log.info("遗物已点击，等待前进按钮或地图。如需额外选牌，请手动完成。")
            continue
        if _is_map_screen(items) or any(_is_proceed_button(it, w, h) for it in items):
            log.info("已离开遗物选择页，恢复自动操作")
            return True  # 主循环重新截图后才操作，不使用等待期间的坐标。
    raise InputPaused("仍未确认离开遗物选择页，请选好遗物后再启动 Bot")


def run_out_of_combat(sct, screen_bgr):
    """一次 OCR 供整帧共用，地图失败与其他场景分开处理。"""
    global _camp_attempt
    items = _screen_text(screen_bgr)
    if _handle_upgrade(items, screen_bgr):
        _map_tried.clear()
        return True
    h, w = screen_bgr.shape[:2]
    if _relic_picker(items, w, h):
        _map_tried.clear()
        return _wait_for_relic_choice(sct)
    if _is_map_screen(items):
        _camp_attempt = None
        return _advance_map(sct, screen_bgr)
    if any("".join(it["text"].split()) == "跳过宝箱"
           and it["cx"] > .74*w and it["cy"] > .60*h for it in items):
        _map_tried.clear()
        return _open_chest(screen_bgr)
    if (_rest_at_camp(items, screen_bgr) or _claim_rewards(sct, screen_bgr)
            or _decide_event(screen_bgr)
            or _decide_shop(screen_bgr)):
        _map_tried.clear()
        return True
    found, x, y, _ = find_template(screen_bgr, TEMPLATE_PROCEED)
    if found:
        _map_tried.clear()
        click(x, y, "前进")
        _wait(BETWEEN_ACTION_DELAY)
        return True
    return False


_last_image = None
_last_items = []


def _screen_text(screen):
    global _last_image, _last_items
    if screen is not _last_image:
        items = card_vision.ocr_all(screen) if card_vision and card_vision.OCR_OK else []
        _last_image, _last_items = screen, items
    return _last_items


def _battle_ended(items):
    """只认战后专属文字。战斗中选牌或敌人死亡不代表整场战斗结束。"""
    texts = {"".join(it["text"].split()).rstrip("!！。") for it in items}
    if texts & {"战斗胜利", "胜利", "太好了", "好东西", "好好搜刮",
                "跳过奖励", "跳过金币", "跳过遗物", "跳过卡牌", "跳过药水", "游戏结束"}:
        return True
    return any("将一张卡牌加入" in t for t in texts) or (
        "选择一张牌" in texts and "跳过" in texts)


def _is_defeat(items):
    """结算标题和结算页专属文字同时出现，避免误判普通事件的描述。"""
    texts = {"".join(it["text"].split()).rstrip("!！。…") for it in items}
    # 部分战败页写的是“坏灭”，不含“失败”或楼层统计。再核对零血量和继续按钮。
    if {"坏灭", "继续"} <= texts and any(re.fullmatch(r"\D{0,2}0/[1-9]\d+", t) for t in texts):
        return True
    if "失败" not in texts:
        return False
    return ("主菜单" in texts or any("攀爬的楼层" in t for t in texts)
            or ("继续" in texts and any("高塔又吞噬了一条生命" in t for t in texts)))


def main() -> None:
    global _battle_start, _pending_upgrade, _camp_attempt
    _pending_upgrade = None
    _camp_attempt = None
    _map_tried.clear()
    # ---------- 前置检查 ----------
    if not Path(TEMPLATE_END_TURN).exists():
        log.error(f"模板文件不存在: {TEMPLATE_END_TURN}")
        log.error("请先按 templates/README.md 截一张【结束回合】按钮的图片。")
        sys.exit(1)

    restore_game_if_minimized()
    if not _find_game_hwnd():
        log.error("未找到游戏，请先打开杀戮尖塔")
        sys.exit(1)
    pin_game_window()
    refresh_game_region()
    raise_game_window()

    log.info("=" * 60)
    log.info("杀戮尖塔自动游玩 AI 原型  启动")
    log.info(f"  游戏窗口区域 : {tuple(GAME_REGION)}")
    log.info(f"  模板图片     : {TEMPLATE_END_TURN}")
    log.info(f"  匹配阈值     : {MATCH_THRESHOLD}")
    log.info(f"  退出方式     : Ctrl+C / 鼠标左上角 / ESC")
    log.info("=" * 60)

    # 启动倒计时（给你时间把焦点切到游戏窗口）
    log.info(f"{STARTUP_COUNTDOWN} 秒后启动，请把焦点切到游戏窗口…")
    for i in range(STARTUP_COUNTDOWN, 0, -1):
        print(f"   {i}…", end="\r", flush=True)
        _wait(1)
    print()

    # pyautogui 安全保护：鼠标移到屏幕左上角会触发 FailSafeException
    pyautogui.FAILSAFE = True
    pyautogui.PAUSE = 0   # 关闭 pyautogui 自带的延迟，自己 sleep

    last_scene, same_scene = None, 0
    empty_turns = 0
    fail_streak = 0  # 连续无法识别场景的帧数，不包含正常的敌方回合
    wait_frames = 0  # 交替出现敌方回合和漏读也不能无限等待

    with mss.mss() as sct:
        try:
            while True:
                # ---- 退出检查 ----
                if user_wants_quit():
                    log.info("收到 ESC 信号，正常停止")
                    break

                if not _game_is_foreground():
                    raise InputPaused("游戏已失焦，请切回游戏后重新启动")
                refresh_game_region()
                park_mouse()
                screen = grab_game(sct)

                # ---- 2. 识别【结束回合】按钮 ----
                button, enemy_turn, score = _turn_state(screen)
                if button:
                    log.info("回合按钮=%s  score=%.3f", button, score)
                    last_scene, same_scene = None, 0
                    _map_tried.clear()
                    _pending_upgrade = None
                    fail_streak = wait_frames = 0
                    if _battle_start is None:
                        _battle_start = time.monotonic()
                    _phase("read")
                    stats = run_combat(sct, button, screen)
                    empty_turns = empty_turns + 1 if stats["attempts"] == 0 else 0
                    if empty_turns >= 4:
                        raise InputPaused("连续四次未能出牌")
                    # 出牌循环返回 = 本回合已结束（下一回合/战斗胜利都会
                    # 再进战斗界面）。开启地面奖励拾取时间窗：战斗胜利后
                    # 金币堆/卡牌奖励会陆续出现，超窗后不再捡金币（防止
                    # 在地图界面误点黄色节点图标）。
                    global _loot_until, _loot_debug_done, _loot_empty_rows, _card_skip_stage
                    _card_skip_stage = None
                    _loot_until = time.time() + LOOT_WINDOW
                    _loot_debug_done = False   # 新一场战斗，允许再存诊断截图
                    _loot_empty_rows = 0
                    _reward_attempts.clear()

                    # 统计【合并】而非立即落盘：run_combat 是单回合粒度，
                    # 同一场战斗的下一回合还会进来；真正离开战斗时才写
                    # （见 _pending_stats 注释）。
                    if STATS_ENABLED:
                        _accumulate_stats(stats)
                else:
                    wait_frames += 1
                    if not enemy_turn and _maybe_unpause(screen):
                        fail_streak = wait_frames = 0
                        continue
                    items = []
                    if not enemy_turn and score < .55:
                        items = _screen_text(screen)
                        h, w = screen.shape[:2]
                        enemy_turn = any(_enemy_turn_text(it["text"])
                                         and it["cx"] > .70*w and it["cy"] > .70*h
                                         for it in items)
                    if enemy_turn:
                        last_scene, same_scene = None, 0
                        fail_streak = 0
                        if wait_frames >= MAX_TURN_WAIT:
                            raise InputPaused("长时间停留在敌方回合")
                        _wait(.35)
                        continue
                    if _is_defeat(items):
                        _flush_stats()
                        log.info("已到战败结算页，停止自动操作")
                        break
                    ended = _battle_ended(items)
                    if ended and _battle_start is not None:
                        _flush_stats()
                        fail_streak = wait_frames = 0
                    if wait_frames >= MAX_TURN_WAIT:
                        raise InputPaused("长时间无法确认回合状态")
                    if score >= 0.55:
                        _wait(0.65)
                        continue
                    fail_streak += 1
                    # 若从敌方回合启动，尚未记录战斗起点，也要给转场留出复查时间。
                    during_turn = _battle_start is not None or wait_frames > fail_streak
                    if not ended and during_turn and fail_streak < NON_COMBAT_GRACE:
                        _wait(.35)
                        continue
                    empty_turns = 0
                    signature = tuple(it["text"] for it in items
                                      if it["cy"] > screen.shape[0] * .15)
                    if signature and signature == last_scene:
                        same_scene += 1
                    else:
                        same_scene = 0
                    last_scene = signature
                    if same_scene >= 7:
                        path = time.strftime("debug_stuck_%Y%m%d_%H%M%S.png")
                        cv2.imwrite(path, screen)
                        raise InputPaused(f"同一画面反复出现，停止重复操作，请检查 {path}")
                    if run_out_of_combat(sct, screen):
                        fail_streak = wait_frames = 0
                    else:
                        limit = 16 if _battle_start is not None else MAX_FAIL_STREAK
                        log.info("未找到可执行操作 %d/%d，回合按钮分数 %.3f", fail_streak, limit, score)
                        if fail_streak >= limit:
                            path = time.strftime("debug_stuck_%Y%m%d_%H%M%S.png")
                            cv2.imwrite(path, screen)
                            raise InputPaused(f"未找到可执行操作，请检查 {path}")
                    _wait(0.65)

        except InputPaused as exc:
            log.warning("停止自动操作：%s", exc)
            sys.exit(2)
        except KeyboardInterrupt:
            log.info("收到停止请求，正常停止")
        except pyautogui.FailSafeException:
            log.info("鼠标进入屏幕角落，安全停止")
        except Exception as e:
            log.exception(f"未捕获异常: {e}")
            raise
        finally:
            log.info("程序结束")


def start():
    # Windows 命名互斥量随进程退出自动释放。
    configure_logging()
    kernel = ctypes.windll.kernel32
    kernel.CreateMutexW.restype = wintypes.HANDLE
    mutex = kernel.CreateMutexW(None, False, "Local\\SlayVisionBot")
    if not mutex or kernel.GetLastError() == 183:
        log.error("启动失败，可能已有一个 Bot 在运行")
        sys.exit(1)
    if _KEYBOARD_OK:
        keyboard.add_hotkey("esc", _on_esc)
    else:
        log.warning("未安装 keyboard，使用控制台停止按钮或 Ctrl+C")
    if "--stdin-stop" in sys.argv:
        def listen():
            try:
                os.read(0, 1)
            except OSError:
                pass
            _on_esc()
        threading.Thread(target=listen, daemon=True).start()
    main()


if __name__ == "__main__":
    try:
        start()
    except KeyboardInterrupt:
        log.info("停止运行")
