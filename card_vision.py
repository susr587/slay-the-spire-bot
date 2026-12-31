"""
手牌 OCR 识别模块
============================================================
用 RapidOCR（本地 ONNX 模型，完全离线）读取战斗截屏里的：

  1) 每张手牌的【类型】—— 攻击 / 技能 / 能力 / 状态 / 诅咒
     （卡牌图鉴上那条 banner 写的就是这两个字，字大、样式统一，最容易读）
  2) 每张手牌的【名字】—— 打击 / 防御 / 痛击 …（写日志用）
  3) 每张手牌的【费用】—— 左上角红宝石里的数字
  4) 【能量宝珠】—— "3/3" 里的当前能量

核心设计：一次读取画面下方的手牌、能量和敌人血条，
    对缺失的字段和不足两张的手牌再局部放大复查。
    手牌定位靠 OCR 返回的文本坐标，天然适应手牌张数变化 /
    出牌后卡牌滑动的布局变化。

用法（主程序调用）：
    cards, energy, enemies = card_vision.analyze(screen_bgr)
    # cards:   [{"name","type","cost","cx","cy"}...]，cost 可能为 None
    # energy:  当前能量（int）或 None
    # enemies: [{"cx","cy","hp"}...] 敌人可点击位置（血条正上方）

自测（不开游戏，用合成图跑完整流程）：
    python card_vision.py --test

依赖：pip install rapidocr_onnxruntime
没装 / 识别失败 → 主程序自动退回"盲打"模式，不会崩。
============================================================
"""

import logging
import re
import time
import weakref
from pathlib import Path

import numpy as np

try:
    import cv2
    _CV_OK = True
except ImportError:
    _CV_OK = False

log = logging.getLogger("CardVision")

# ------------------------------------------------------------
# OCR 引擎（懒加载，导入失败不炸）
# ------------------------------------------------------------
try:
    from rapidocr_onnxruntime import RapidOCR

    OCR_OK = True
    _engine = None

    def get_engine():
        """懒加载 OCR 引擎（第一次调用要加载模型，约 1~2 秒）"""
        global _engine
        if _engine is None:
            t0 = time.time()
            # 性能关键参数：
            #   det_limit_type='max' + det_limit_side_len=1600
            #     → 限制检测模型输入的"长边"≤1600。
            #       默认是 min/736（短边不足 736 就放大），宽条带会被
            #       放大成 ~3800px 宽的巨图，一次 OCR 要好几秒，
            #       CPU 拉满直接把游戏拖卡。
            #   use_angle_cls=False → 文字都是水平的，跳过方向分类器
            _engine = RapidOCR(
                det_model_path=None,
                det_limit_type="max",
                det_limit_side_len=1600,
                use_angle_cls=False,
            )
            log.info(f"OCR 引擎加载完成，耗时 {time.time() - t0:.1f}s")
        return _engine

except ImportError:
    OCR_OK = False

    def get_engine():
        return None


# ------------------------------------------------------------
# 常量
# ------------------------------------------------------------
# 类型 banner 上的关键词（中文 / 英文客户端都认）
# 值统一归一化成中文
TYPE_KEYWORDS = {
    "攻击": "攻击", "技能": "技能", "能力": "能力",
    "状态": "状态", "诅咒": "诅咒",
    "Attack": "攻击", "Skill": "技能", "Power": "能力",
    "Status": "状态", "Curse": "诅咒",
}

# 能量宝珠文本，如 "3/3"
_ENERGY_RE = re.compile(r"^\s*(\d+)\s*/\s*(\d+)\s*$")

# 牌名 → 类型 字典（中文客户端）。
# 实测：牌名的 OCR 命中率远高于类型横幅（"攻击/技能"小字几乎读不出），
# 所以主路线是"读牌名 → 查表得类型"；查不到再找同 x 的类型横幅，
# 两者都读不到时保留到下一帧复查，避免把状态牌或界面文字当攻击。
NAME_TO_TYPE = {
    # 初始牌组
    "打击": "攻击", "痛击": "攻击", "防御": "技能",
    # 常见铁甲战士牌（攻击）
    "双持": "技能", "幸存者": "技能", "愤怒": "攻击", "中和": "攻击", "横扫": "攻击", "铁斩波": "攻击", "重刃": "攻击",
    "完美打击": "攻击", "剑柄打击": "攻击", "剑刃回旋": "攻击",
    "狂野打击": "攻击", "闪电霹雳": "攻击",
    "全身撞击": "攻击", "连续拳": "攻击", "飞剑回旋镖": "攻击", "残杀": "攻击",
    "雷霆一击": "攻击", "上勾拳": "攻击", "狂暴打击": "攻击",
    "屠宰": "攻击", "飞踢": "攻击", "旋风": "攻击", "钝击": "攻击",
    "灼热攻击": "攻击", "重锤": "攻击", "双重打击": "攻击",
    "头槌": "攻击", "御血术": "攻击", "旋风斩": "攻击", "飞身踢": "攻击",
    "暴走": "攻击", "金刚臂": "攻击", "以血还血": "攻击",
    # 常见铁甲战士牌（技能）
    "武装": "技能", "屈伸": "技能", "耸肩无视": "技能", "坚韧": "技能",
    "恐吓": "技能", "缥缈护甲": "技能", "火焰屏障": "技能", "强行突破": "技能",
    "哨兵": "技能", "震荡波": "技能", "发现弱点": "技能", "缴械": "技能",
    "堑壕": "技能", "燃烧契约": "技能", "战斗咆哮": "技能",
    "重振旗鼓": "技能", "重振精神": "技能", "战吼": "技能",
    "威吓": "技能", "活动肌肉": "技能", "狂怒": "技能", "战斗专注": "技能",
    "发掘": "技能", "放血": "技能", "祭品": "技能", "疯狂": "技能",
    "电击": "技能", "双重释放": "技能", "光束射线": "攻击", "爪击": "攻击",
    # 常见铁甲战士牌（能力）
    "燃烧": "能力", "恶魔形态": "能力", "金属化": "能力",
    "进化": "能力", "顺劈斩": "攻击", "顺劈": "攻击", "幽灵铠甲": "技能",
    "蛮荒生长": "能力", "忍痛": "能力", "无惧疼痛": "能力", "黑暗之拥": "能力",
    # 状态 / 诅咒。能否打出由出牌策略判断，黏液可花 1 能量消耗。
    "伤口": "状态", "虚空": "状态", "晕眩": "状态",
    "损伤": "状态", "灼伤": "状态", "被黏液": "状态",
    "黏液": "状态", "头晕": "状态", "易碎": "状态", "缠身": "状态",
    "悔恨": "诅咒", "疑虑": "诅咒", "耻辱": "诅咒", "重伤": "诅咒",
}


def _norm(t: str) -> str:
    """去掉空格/全角空格再比对（OCR 偶尔会把字与字之间读出空格）。"""
    return t.replace(" ", "").replace("　", "").strip()


_CARD_ALIASES = {
    "顺劈新": "顺劈斩", "眩晕": "晕眩", "晕咳": "晕眩", "粘液": "黏液",
    "耸肩": "耸肩无视", "笃肩无礼": "耸肩无视", "无俱疼痛": "无惧疼痛",
    "头枪": "头槌",
    "铁新波": "铁斩波",
    "恶广形态": "恶魔形态",
    "闪电房": "闪电霹雳",
}


def _card_name(text):
    """手牌和奖励牌共用同一套纠错，保留升级标志。"""
    name = _norm(text).replace("＋", "+")
    base = name.rstrip("+")
    if re.fullmatch(r"[\u4e00-\u9fff]?肩无视", base):
        return "耸肩无视" + name[len(base):]
    return _CARD_ALIASES.get(base, base) + name[len(base):]


# ------------------------------------------------------------
# OCR 结果归一化
# ------------------------------------------------------------
def ocr_all(img_bgr: np.ndarray):
    """
    跑一遍 OCR，把结果归一化成统一的字典列表：
        [{"text", "score", "x0","y0","x1","y1", "cx","cy"}]
    兼容 rapidocr 不同版本返回的条目格式。
    """
    engine = get_engine()
    if engine is None:
        return []

    result, _ = engine(img_bgr)
    items = []
    if not result:
        return items

    for entry in result:
        text, box, score = _parse_entry(entry)
        if text is None or box is None:
            continue
        xs = [p[0] for p in box]
        ys = [p[1] for p in box]
        items.append({
            "text": text.strip(),
            "score": score if score is not None else 0.0,  # 无score视为0
            "x0": min(xs), "y0": min(ys),
            "x1": max(xs), "y1": max(ys),
            "cx": (min(xs) + max(xs)) / 2,
            "cy": (min(ys) + max(ys)) / 2,
        })
    return items


def _parse_entry(entry):
    """
    rapidocr 返回的条目是 [box, text, score]，
    其中 score 也是字符串（如 '0.6176…'）！
    所以不能"见字符串就当文字"——要排除能解析成数字的那个。
    返回 (text, box, score)：score 为 float 或 None。
    """
    text, box, score = None, None, None
    str_candidates = []
    for el in entry:
        if isinstance(el, str):
            str_candidates.append(el)
        elif isinstance(el, (list, tuple)):
            # 形如 [[x,y]*4] 的 4 点框
            try:
                if len(el) == 4 and all(
                        isinstance(p, (list, tuple)) and len(p) == 2
                        for p in el):
                    box = [[float(p[0]), float(p[1])] for p in el]
                # 形如 [x1,y1,x2,y2,...] 的扁平 8 数
                elif len(el) == 8 and all(
                        isinstance(v, (int, float)) for v in el):
                    box = [[el[0], el[1]], [el[2], el[3]],
                           [el[4], el[5]], [el[6], el[7]]]
            except Exception:
                pass
    # RapidOCR 的第二项是文字，单独的 0/1 也可能是费用。
    if len(entry) >= 3 and isinstance(entry[1], str):
        try:
            return entry[1], box, float(entry[2])
        except (ValueError, TypeError):
            return entry[1], box, None
    if str_candidates:
        text = str_candidates[0]
    return text, box, score


# ------------------------------------------------------------
# 从 OCR 文本框里提取手牌 / 能量
# ------------------------------------------------------------
_player_bar = (None, None)


def last_player_hp(frame):
    """只复用同一张截图的角色血条，不保留整张图片或跨帧沿用血量。"""
    ref, hp = _player_bar
    return hp if ref is not None and ref() is frame else None


def _extract_player_hp(items, w, h):
    for it in items:
        if .19*w < it["cx"] < .31*w and .63*h < it["cy"] < .82*h:
            match = _HP_RE.fullmatch(_norm(it["text"]))
            if match:
                current, maximum = map(int, match.groups())
                if 0 <= current <= maximum and maximum > 0:
                    return current, maximum
    return None


def analyze(img_bgr: np.ndarray):
    """
    主入口。返回 (cards, energy, enemies)：
      cards: 按从左到右排序的手牌列表，每项
             {"name", "type", "cost", "cx", "cy"}
             cost 读不出来时为 None；cx/cy 是"类型 banner"中心
             （点这里就等于点到卡牌本体）
      energy: 当前能量 int；读不出来为 None
      enemies: 按横坐标排序的敌人列表，含点击坐标和血量
    """
    global _player_bar
    if not OCR_OK:
        return [], None, []

    h, w = img_bgr.shape[:2]
    # 三块区域重叠较多，同帧只做一次检测，减少小字重复识别。
    items = _ocr_regions(img_bgr, w, h)
    _player_bar = (weakref.ref(img_bgr), _extract_player_hp(items, w, h))
    energy = _extract_energy(items, w, h)
    if energy is None:
        orb = _ocr_crop(img_bgr, 0, int(h * .74), int(w * .16), int(h * .92))
        energy = _extract_energy(orb, w, h)

    enemies = _extract_enemies(items, w, h)
    if not enemies:
        bars = _ocr_crop(img_bgr, int(w * .30), int(h * .55), w, int(h * .78))
        items.extend(bars)
        enemies = _extract_enemies(bars, w, h)

    cards = _best_cards(items, w, h, img_bgr)
    # 即便已读到多张付费牌，能量耗尽时也可能漏掉边缘的零费牌。
    if len(cards) < 2 or (energy == 0 and not any(
            c["cost"] == 0 and c["type"] in ("攻击", "技能", "能力") for c in cards)):
        hand = _ocr_crop(img_bgr, int(w * .04), int(h * .70),
                         int(w * .86), int(h * .98))
        if energy == 0:
            # 同一帧合并文字框再按位置去重，第二次读出的费用可以配回第一次的牌名。
            cards = _best_cards(items + hand, w, h, img_bgr)
        else:
            hand.extend(it for it in items if _HP_RE.match(_norm(it["text"])))
            retry = _best_cards(hand, w, h, img_bgr)
            if len(retry) > len(cards):
                cards = retry
    return cards, energy, enemies


def _ocr_crop(img_bgr, x0, y0, x1, y1, scale=2):
    """放大局部文字，返回原图坐标。"""
    crop = img_bgr[y0:y1, x0:x1]
    if not crop.size:
        return []
    if _CV_OK:
        crop = cv2.resize(crop, None, fx=scale, fy=scale,
                          interpolation=cv2.INTER_CUBIC)
    else:
        scale = 1
    items = ocr_all(crop)
    for it in items:
        for k in ("x0", "x1", "cx"):
            it[k] = it[k] / scale + x0
        for k in ("y0", "y1", "cy"):
            it[k] = it[k] / scale + y0
    return items


def _ocr_regions(img_bgr, w, h):
    return _ocr_crop(img_bgr, 0, int(h * .55), w, int(h * .98), scale=1.5)


def _extract_cards(items, w, h):
    """
    找出所有"类型 banner"（文字恰好是 攻击/技能/能力/状态/诅咒 的文本框），
    再从它附近的文本框里推断出牌名和费用。
    """
    # 手牌区大致在窗口下方 35%（宽松阈值，宁滥勿缺，后面还有词过滤）
    hand_top = h * 0.62

    banners = [
        it for it in items
        if _norm(it["text"]) in TYPE_KEYWORDS and it["cy"] > hand_top
    ]
    if not banners:
        return []

    cards = []
    for b in banners:
        ctype = TYPE_KEYWORDS[_norm(b["text"])]
        name = _card_name(_guess_name(items, b))
        ctype = NAME_TO_TYPE.get(name.rstrip("+"), ctype)
        cost = _guess_cost(items, b)
        if cost is None:
            cost = _base_cost(name)
        cards.append({
            "name": name,
            "type": ctype,
            "cost": cost,
            "cx": int(b["cx"]),
            "cy": int(b["cy"]),
        })

    # 同一张牌可能被识别出多个 banner（重复识别），按 x 去重
    cards.sort(key=lambda c: c["cx"])
    dedup = []
    for c in cards:
        if dedup and abs(c["cx"] - dedup[-1]["cx"]) < 40:
            continue
        dedup.append(c)
    return dedup


def _best_cards(items, w, h, frame=None):
    """
    两种找牌方法都跑：
      1) 牌名法（牌面中部的牌名）——实测命中率高，未知牌名已合并
         类型横幅的信息（见 _extract_cards_by_name），优先用它
      2) 类型横幅法（牌面下方"攻击/技能"小字）——兜底
    """
    by_banner = _extract_cards(items, w, h)
    by_name = _extract_cards_by_name(items, w, h, frame)
    return by_name or by_banner


# 牌名行不允许出现的东西：纯数字/斜杠（血量、能量等）
_NAME_JUNK_RE = re.compile(r"^[\d\s./:：()+]+$")
# 牌名里不会有标点；带标点的一定是卡牌说明文字（悬停 tooltip）
_NAME_PUNCT_RE = re.compile(r"[。，、；：！？…·,.:;!?]")

# 血条文本，如 "14/14"（敌人血条 / 玩家血条 / 能量宝珠都长这样）
_HP_RE = re.compile(r"^(\d+)\s*/\s*(\d+)$")


def _extract_enemies(items, w, h):
    """
    从 OCR 文本里找【敌人血条】（"14/14" 这类），用来：
      1) 数有几只敌人、各自身在哪个 x（区分多敌人目标）
      2) 读当前血量（集火血量最低的活敌）
    返回的 (cx, cy) 是【敌人身体的点击点】= 血条上方 60px（720p）
    （血条本身不可点，见下方注释里的实测校准）。
    排除项：
      - 顶部状态栏的玩家血量（cy 太小）
      - 最左侧的能量宝珠和玩家自己的血条（StS 布局里玩家固定在
        左侧 x≈0.25w，敌人不会跑到那里，cx < 0.35w 一律排除）
    """
    out = []
    for it in items:
        t = _norm(it["text"])
        if not _HP_RE.match(t):
            continue
        cx, cy = it["cx"], it["cy"]
        # 敌人站屏幕中下部（1280x720 实测血条 y≈0.68h）
        if not (h * 0.45 < cy < h * 0.82):
            continue
        if cx < w * 0.35:
            continue
        # ⚠ 点击点不在血条上！敌人身体在血条【上方】——点血条等于点空地，
        #   攻击牌选完目标后点下去会被判定"没点中敌人"，牌退回手牌。
        #   实测（1280x720，多种敌人校准）：
        #     小型漂浮怪    身体 y 409~487（血条 537）→ 有效偏移 50~128px
        #     酸液史莱姆(中) 身体 y ~462~527（血条 536）→ 有效偏移 9~74px
        #   取交集中部 60px，两类身体都留 ~10px 余量（怪物待机浮动 ±5px）。
        #   ⚠ 别用 -75：正好压在史莱姆类命中框顶边上，中时不中（实测踩坑）。
        #   ⚠ -60 是按 720p 校准的【固定像素】，窗口不是 720p 时必须按
        #     h/720 等比缩放——小窗口下不缩放会等效偏移 -75px 以上，
        #     正好错过矮壮怪的命中框（实测 1080x575 窗口全部点空的元凶）。
        out.append({"cx": int(cx), "cy": int(cy - 60 * h / 720), "hp": t})

    out.sort(key=lambda e: e["cx"])
    dedup = []
    for e in out:
        if dedup and abs(e["cx"] - dedup[-1]["cx"]) < 50:
            continue
        dedup.append(e)
    return dedup


_BASE_COST = {
    "打击": 1, "防御": 1, "痛击": 2, "顺劈": 1, "铁斩波": 1,
    "重刃": 2, "剑柄打击": 1, "耸肩无视": 1, "上勾拳": 2,
    "无惧疼痛": 1, "完美打击": 2, "双重打击": 1, "黏液": 1,
    "重锤": 3, "头槌": 1, "御血术": 1, "黑暗之拥": 2, "黑暗之拥+": 1,
    "重振旗鼓": 1, "重振精神": 1, "恶魔形态": 3,
    "狂野打击": 1, "闪电霹雳": 1,
    "全身撞击": 1, "全身撞击+": 0, "战吼": 0, "连续拳": 1, "飞剑回旋镖": 1, "残杀": 2,
    "顺劈斩": 1, "燃烧契约": 1, "火焰屏障": 2, "幽灵铠甲": 1, "进化": 1,
    "愤怒": 0, "飞身踢": 1, "闪电球": 1, "中和": 0, "幸存者": 1,
    "威吓": 0, "活动肌肉": 0, "狂怒": 0, "战斗专注": 0, "放血": 0, "祭品": 0,
    "发掘": 1, "发掘+": 0, "疯狂": 1, "疯狂+": 0,
    "电击": 1, "电击+": 0, "双重释放": 1, "双重释放+": 0, "光束射线": 0, "爪击": 0,
    "暴走": 1, "金刚臂": 2, "以血还血": 4, "以血还血+": 3,
}


def _base_cost(title):
    return _BASE_COST.get(title, _BASE_COST.get(title.rstrip("+")))


def _zero_gem(frame, name):
    """小字 OCR 漏读时，只认费用宝珠内的白色或绿色空心 0。"""
    h, w = frame.shape[:2]
    x, y = name["cx"], name["cy"]
    # 720p 下，牌扇左右两侧宝珠分别比标题低约 4px、高约 21px。
    patch = frame[max(0, round(y-34*h/720)):round(y+24*h/720),
                  max(0, round(x-91*w/1280)):round(x-41*w/1280)]
    if not patch.size:
        return False
    patch = cv2.resize(patch, (50, 58), interpolation=cv2.INTER_CUBIC)
    white = cv2.inRange(patch, (145, 162, 170), (255, 255, 255))
    green = cv2.inRange(patch, (0, 155, 0), (142, 255, 144))
    glyphs = white | green
    # 费用数字有深色描边。用内部孔洞的高度排除 4、6 等数字。
    for left, top, bw, bh, area in cv2.connectedComponentsWithStats(glyphs)[2][1:]:
        if not (7 <= bw <= 14 and 10 <= bh <= 17 and 36 <= area <= 125):
            continue
        cx, cy = left+bw//2, top+bh//2
        if not (15 <= cx <= 35 and 13 <= cy <= 45):
            continue
        digit = glyphs[top:top+bh, left:left+bw]
        holes = cv2.connectedComponentsWithStats(cv2.bitwise_not(digit))[2][1:]
        if not any(a > 0 and b > 0 and a+dx < bw and b+dy < bh
                   and dy >= .45*bh and size >= 10 for a, b, dx, dy, size in holes):
            continue
        rim = patch[cy-13:cy+14, cx-13:cx+14]
        gold = cv2.inRange(cv2.cvtColor(rim, cv2.COLOR_BGR2HSV),
                           (8, 95, 150), (35, 255, 255))
        if cv2.countNonZero(gold) >= 45:
            return True
    return False


def _name_cost(items, name, w, h, frame=None):
    """优先使用牌面数字，其次复核零费宝珠，最后估算基础费用。"""
    digits = [it for it in items if re.fullmatch(r"[0-5０-５]", it["text"].strip())
              and 0.024*w < name["cx"] - it["cx"] < 0.086*w
              and -0.022*h < name["cy"] - it["cy"] < 0.070*h]
    if digits:
        gem = min(digits, key=lambda d: abs(name["cx"] - d["cx"] - 0.052*w))
        # 同一宝珠两次读数不同时，不能凭其中一次的 0 把付费牌当作免费。
        return max(int(d["text"]) for d in digits if abs(d["cx"] - gem["cx"]) <= .01*w)
    cost = _base_cost(_card_name(name["text"]))
    if frame is not None and _CV_OK and cost != 0 and _zero_gem(frame, name):
        return 0
    return cost


def _extract_cards_by_name(items, w, h, frame=None):
    """
    用【牌名】定位手牌（实测牌名 OCR 命中率远高于类型横幅）。
    坐标按 1280x720 实测校准：
      牌名行 y ≈ 0.74h ~ 0.95h，牌区 x ≈ 0.12w ~ 0.80w
      （能量宝珠在最左、结束回合按钮在 0.85w 右侧，都被排除）
    类型查 NAME_TO_TYPE，未知牌需有同列的类型横幅。
    """
    y_lo, y_hi = h * 0.74, h * 0.95
    x_lo, x_hi = w * 0.12, w * 0.80

    # 敌人血条文本（"44/44"）——敌人名字（如"颚虫"）就贴在血条下方，
    # 位置恰好在手牌名字带里，必须排除；否则会被当成手牌反复
    # "出牌"点不出去（实测"大颚虫"就是这么混进来的）
    hp_bars = [it for it in items
               if _HP_RE.match(_norm(it["text"])) and it["cy"] > h * 0.40]

    def _near_hp_bar(it) -> bool:
        """文本框贴着某个血条（水平±100px、血条下方 60px 内）→ 敌人/玩家名"""
        for hb in hp_bars:
            if abs(hb["cx"] - it["cx"]) < 100 \
                    and -40 < it["cy"] - hb["cy"] < 60:
                return True
        return False

    names = [
        it for it in items
        if y_lo < it["cy"] < y_hi
        and x_lo < it["cx"] < x_hi
        and 2 <= len(_norm(it["text"])) <= 5
        and any("\u4e00" <= ch <= "\u9fff" for ch in it["text"])
        and not _NAME_JUNK_RE.match(_norm(it["text"]))
        and _norm(it["text"]) not in {"结束回合", "死亡", "玩家回合", "敌人回合",
                                        "敌方回合", "回合结束", "地精大块头"}
        and _norm(it["text"]) not in TYPE_KEYWORDS   # 排除类型横幅文字
        and not _NAME_PUNCT_RE.search(_norm(it["text"]))  # 排除卡牌说明（tooltip）
        and not _near_hp_bar(it)                     # 排除敌人/玩家名字
    ]
    if not names:
        return []

    names.sort(key=lambda it: it["cx"])
    # 类型横幅文本框（"攻击/技能"两个字）——牌名查不到类型时用它兜底。
    # 判定"属于这张牌"：x 基本对齐、横幅在牌名下方 140px 以内
    # （卡牌布局：牌名在上半部，类型横幅贴近牌底）。
    banners = [it for it in items if _norm(it["text"]) in TYPE_KEYWORDS]

    cards = []
    for it in names:
        nm = _card_name(it["text"])
        ctype = NAME_TO_TYPE.get(nm.rstrip("+"))
        if ctype is None:
            for b in banners:
                if abs(b["cx"] - it["cx"]) < 55 \
                        and 0 < b["cy"] - it["cy"] < 140:
                    ctype = TYPE_KEYWORDS[_norm(b["text"])]
                    log.info(f"牌名 {nm!r} 未知，已按类型横幅判为【{ctype}】")
                    break
        if ctype is None:
            log.info("未知牌名 %r，未识别牌型，本帧略过", nm)
            continue
        cards.append({
            "name": nm,
            "type": ctype,
            "cost": _name_cost(items, dict(it, text=nm), w, h, frame),
            "cx": int(it["cx"]),
            "cy": int(it["cy"]),
        })

    # 同一张牌的名字可能被识别成两个框（拆行/重影），按 x 去重
    dedup = []
    for c in cards:
        if dedup and abs(c["cx"] - dedup[-1]["cx"]) < 40:
            continue
        dedup.append(c)
    return dedup


def _guess_name(items, banner):
    """牌名在类型 banner 正上方（同 x、更小的 y）。找最近的一个。"""
    best, best_dy = None, 1e9
    for it in items:
        if it is banner:
            continue
        if it["text"] in TYPE_KEYWORDS:
            continue
        dy = banner["y0"] - it["y1"]      # it 在 banner 上方时 dy > 0
        dx = abs(it["cx"] - banner["cx"])
        if 0 < dy < 90 and dx < 80 and dy < best_dy:
            best, best_dy = it["text"], dy
    return best or "?"


def _guess_cost(items, banner):
    """费用是卡牌左上角红宝石里的单个数字（在牌名更上方、靠左）。"""
    best, best_dy = None, 1e9
    for it in items:
        t = it["text"].strip()
        if not (t.isdigit() and len(t) == 1):
            continue
        dy = banner["y0"] - it["cy"]
        dx = it["cx"] - banner["cx"]
        # 费用宝石在卡牌左上：比 banner 高、偏左不超过 100px
        if -20 < dy < 160 and -100 < dx < 60 and abs(dy) < best_dy:
            best, best_dy = int(t), abs(dy)
    return best


def _extract_energy(items, w, h):
    """能量宝珠显示成 '3/3'，通常在窗口左下。找最左下那一个。"""
    cands = [
        it for it in items
        if _ENERGY_RE.match(_norm(it["text"]))
        and h * .70 < it["cy"] < h * .94 and it["cx"] < w * .16
    ]
    if not cands:
        return None
    cands.sort(key=lambda it: it["cx"])
    m = _ENERGY_RE.match(_norm(cands[0]["text"]))
    cur = int(m.group(1))
    # 第一幕能量最多 4~5 点；读到十几说明 OCR 把别的字符读进来了
    # （实测出现过"能量13"），按读取失败处理，别拿去判断费用
    return cur if cur <= 10 else None


# ------------------------------------------------------------
# 自测：合成一张假战斗图，跑完整识别流程（不开游戏）
# ------------------------------------------------------------
def _self_test():
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s")
    if not OCR_OK:
        print("未安装 rapidocr_onnxruntime，先跑：")
        print("    pip install rapidocr_onnxruntime")
        return

    from PIL import Image, ImageDraw, ImageFont

    W, H = 1275, 666
    img = Image.new("RGB", (W, H), (24, 20, 16))
    d = ImageDraw.Draw(img)
    font_big = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 30)
    font_mid = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 26)

    # 模拟 3 张手牌：名字 + 类型 banner + 费用
    fake_cards = [
        ("打击", "攻击", "1", 300),
        ("防御", "技能", "1", 620),
        ("痛击", "攻击", "2", 940),
    ]
    for name, ctype, cost, cx in fake_cards:
        # 卡牌底板
        d.rectangle([cx - 90, 460, cx + 90, 660], fill=(60, 55, 50))
        d.text((cx - 80, 465), cost, font=font_mid, fill=(255, 255, 255))
        d.text((cx - 30, 495), name, font=font_mid, fill=(240, 220, 160))
        d.text((cx - 30, 560), ctype, font=font_big, fill=(255, 200, 80))

    # 能量宝珠
    d.text((50, 590), "3/3", font=font_big, fill=(255, 230, 150))

    arr = np.array(img)[:, :, ::-1].copy()   # RGB -> BGR

    print("开始识别合成图……")
    cards, energy, enemies = analyze(arr)

    print(f"\n能量 = {energy}")
    print(f"识别到 {len(cards)} 张手牌：")
    for c in cards:
        print(f"  {c['name']:<6s} 类型={c['type']} 费用={c['cost']} "
              f"banner=({c['cx']},{c['cy']})")
    if enemies:
        print(f"识别到 {len(enemies)} 只敌人: {enemies}")

    # 期望值核对
    ok_ener = (energy == 3)
    ok_cnt = (len(cards) == 3)
    types = {c["name"]: c["type"] for c in cards}
    ok_type = (types.get("打击") == "攻击" and types.get("防御") == "技能")
    print("\n自测结论：",
          "[OK] 全部通过" if (ok_ener and ok_cnt and ok_type) else
          f"[WARN] 能量={ok_ener} 张数={ok_cnt} 类型={ok_type}，"
          f"需要按真实截图调参数")


if __name__ == "__main__":
    import sys
    if "--test" in sys.argv:
        _self_test()
    else:
        print("用法：python card_vision.py --test")
